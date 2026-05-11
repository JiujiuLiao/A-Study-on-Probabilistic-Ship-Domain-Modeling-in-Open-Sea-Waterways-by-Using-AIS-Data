"""
Step 05: Cross-group analysis — domain area scaling, asymmetry, classical comparison.

Reads all domain_params/*.csv files produced by Step 04 and generates:
  1. Domain area vs ship length (with power-law regression)
  2. Bow/Stern and Port/Starboard asymmetry ratios
  3. Comparison with classical models (Fujii, Goodwin, Coldwell)

Input:  output/domain_params/domain_*.csv, output/cssd_open_sea.parquet
Output: output/figures/05_*.png
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit
from pathlib import Path

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Liberation Sans", "Arial", "DejaVu Sans"]

# ============================================================================
# Config
# ============================================================================

OUTPUT_DIR = Path("output")
PARAMS_DIR = OUTPUT_DIR / "domain_params"
FIGURE_DIR = OUTPUT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

NUM_SECTORS = 24
SECTOR_ANGLE = 360.0 / NUM_SECTORS

# Groups to analyze (must match Step 04 output filenames)
GROUPS = {
    # Only groups with >= 9,500 CSSD records (stable modeling)
    "CARGO 50-100m":     {"file": "domain_CARGO_50-100m.csv",     "type": "CARGO",     "L_mid": 75,   "marker": "o"},
    "CARGO 100-150m":    {"file": "domain_CARGO_100-150m.csv",    "type": "CARGO",     "L_mid": 125,  "marker": "o"},
    "CARGO 150-200m":    {"file": "domain_CARGO_150-200m.csv",    "type": "CARGO",     "L_mid": 175,  "marker": "o"},
    "CARGO >200m":       {"file": "domain_CARGO_gt200m.csv",      "type": "CARGO",     "L_mid": 250,  "marker": "o"},
    "TANKER 100-150m":   {"file": "domain_TANKER_100-150m.csv",   "type": "TANKER",    "L_mid": 125,  "marker": "s"},
    "TANKER 150-200m":   {"file": "domain_TANKER_150-200m.csv",   "type": "TANKER",    "L_mid": 175,  "marker": "s"},
}

TYPE_COLORS = {
    "CARGO":     "#1565C0",
    "TANKER":    "#C62828",
}

NM_TO_M = 1852.0

# ============================================================================
# Helpers
# ============================================================================

def load_group_data(groups: dict) -> dict:
    """Load all domain CSV files and compute derived quantities."""
    results = {}
    for name, info in groups.items():
        path = PARAMS_DIR / info["file"]
        if not path.exists():
            print(f"  WARNING: {path} not found, skipping {name}")
            continue
        df = pd.read_csv(path)
        # Compute area (trapezoidal on polar sectors)
        forbidden_area = _polar_area(df["r_min"].values)
        desired_area = _polar_area(df["desired"].values)
        # Cardinal direction distances (sectors 0=bow, 6=stbd, 12=stern, 18=port)
        bow_forb = df.loc[df["sector"] == 0, "r_min"].values[0]
        stbd_forb = df.loc[df["sector"] == 6, "r_min"].values[0]
        stern_forb = df.loc[df["sector"] == 12, "r_min"].values[0]
        port_forb = df.loc[df["sector"] == 18, "r_min"].values[0]
        bow_des = df.loc[df["sector"] == 0, "desired"].values[0]
        stbd_des = df.loc[df["sector"] == 6, "desired"].values[0]
        stern_des = df.loc[df["sector"] == 12, "desired"].values[0]
        port_des = df.loc[df["sector"] == 18, "desired"].values[0]

        results[name] = {
            **info,
            "df": df,
            "forbidden_area": forbidden_area,
            "desired_area": desired_area,
            "bow_forb": bow_forb, "stbd_forb": stbd_forb,
            "stern_forb": stern_forb, "port_forb": port_forb,
            "bow_des": bow_des, "stbd_des": stbd_des,
            "stern_des": stern_des, "port_des": port_des,
        }
    return results


def _polar_area(radii: np.ndarray) -> float:
    """Compute area of a polar shape given radii at equally-spaced sectors."""
    dtheta = 2 * np.pi / len(radii)
    area = 0.0
    for i in range(len(radii)):
        j = (i + 1) % len(radii)
        area += 0.5 * (radii[i] ** 2 + radii[j] ** 2) * dtheta / 2
    return area


def get_actual_mean_lengths(groups: dict) -> dict:
    """Get actual mean ship lengths and speeds from CSSD data."""
    data_path = OUTPUT_DIR / "cssd_open_sea.parquet"
    if not data_path.exists():
        return {}
    cssd = pd.read_parquet(data_path, columns=["own_ship_type", "own_ship_length", "own_speed"])
    LENGTH_RANGES = {
        "CARGO 50-100m": ("CARGO", 50, 100),
        "CARGO 100-150m": ("CARGO", 100, 150),
        "CARGO 150-200m": ("CARGO", 150, 200),
        "CARGO >200m": ("CARGO", 200, 9999),
        "TANKER 100-150m": ("TANKER", 100, 150),
        "TANKER 150-200m": ("TANKER", 150, 200),
    }
    mean_lengths = {}
    for name, (stype, lmin, lmax) in LENGTH_RANGES.items():
        mask = ((cssd["own_ship_type"] == stype) &
                (cssd["own_ship_length"] >= lmin) &
                (cssd["own_ship_length"] < lmax))
        sub = cssd[mask]
        if len(sub) > 0:
            mean_lengths[name] = {
                "length": sub["own_ship_length"].mean(),
                "speed": sub["own_speed"].mean(),
            }
    return mean_lengths


# ============================================================================
# Analysis 1: Domain Area vs Ship Length
# ============================================================================

def plot_area_vs_length(data: dict, save_path: Path):
    """Plot forbidden/desired domain area against ship length, with regression."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax_idx, (btype, bkey, ylabel) in enumerate([
        ("Forbidden", "forbidden_area", "Forbidden Domain Area (NM²)"),
        ("Desired", "desired_area", "Desired Domain Area (NM²)"),
    ]):
        ax = axes[ax_idx]

        # Collect data by type
        all_L, all_A = [], []
        for name, d in data.items():
            L = d["L_mid"]
            A = d[bkey]
            color = TYPE_COLORS[d["type"]]
            marker = d["marker"]
            ax.scatter(L, A, s=120, c=color, marker=marker, zorder=5,
                       edgecolor="black", linewidth=1)
            ax.annotate(name.split(" ")[-1], (L, A), fontsize=8,
                        textcoords="offset points", xytext=(8, 5), color=color)
            all_L.append(L)
            all_A.append(A)

        # Power-law regression: A = a * L^b
        all_L = np.array(all_L)
        all_A = np.array(all_A)
        try:
            def power_law(x, a, b):
                return a * x ** b
            popt, _ = curve_fit(power_law, all_L, all_A, p0=[0.001, 0.5], maxfev=5000)
            L_fit = np.linspace(all_L.min() * 0.8, all_L.max() * 1.1, 100)
            A_fit = power_law(L_fit, *popt)
            ax.plot(L_fit, A_fit, "--", color="#757575", linewidth=2, alpha=0.7,
                    label=f"Fit: A = {popt[0]:.4f} × L^{popt[1]:.2f}")
            # R²
            ss_res = np.sum((all_A - power_law(all_L, *popt)) ** 2)
            ss_tot = np.sum((all_A - all_A.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            ax.text(0.05, 0.95, f"R² = {r2:.3f}", transform=ax.transAxes,
                    fontsize=11, va="top", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#9E9E9E"))
        except Exception as e:
            print(f"  Regression failed for {btype}: {e}")

        ax.set_xlabel("Ship Length (m)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(f"{btype} Domain Area vs Ship Length", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10, loc="lower right")
        ax.grid(alpha=0.3)

    # Type legend
    type_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=TYPE_COLORS["CARGO"],
               markersize=10, markeredgecolor="black", label="CARGO"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=TYPE_COLORS["TANKER"],
               markersize=10, markeredgecolor="black", label="TANKER"),
    ]
    fig.legend(handles=type_handles, loc="upper center", ncol=2, fontsize=11,
               bbox_to_anchor=(0.5, 1.02), frameon=True, edgecolor="black")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {save_path}")
    plt.close(fig)


# ============================================================================
# Analysis 2: Asymmetry Ratios
# ============================================================================

def plot_asymmetry(data: dict, save_path: Path):
    """Asymmetry ratios grouped by ship type for clarity."""
    # Group data by type
    type_groups = {}
    for name, d in data.items():
        stype = d["type"]
        if stype not in type_groups:
            type_groups[stype] = []
        length_label = name.split(" ", 1)[1]  # e.g. "50-100m"
        type_groups[stype].append({
            "label": length_label,
            "bs_forb": d["bow_forb"] / d["stern_forb"],
            "ps_forb": d["port_forb"] / d["stbd_forb"],
            "bs_des": d["bow_des"] / d["stern_des"],
            "ps_des": d["port_des"] / d["stbd_des"],
        })

    n_types = len(type_groups)
    fig, axes = plt.subplots(n_types, 2, figsize=(14, 4.5 * n_types),
                              sharex=False, sharey=True)
    if n_types == 1:
        axes = axes.reshape(1, -1)

    for row, (stype, items) in enumerate(type_groups.items()):
        labels = [it["label"] for it in items]
        n = len(labels)
        x = np.arange(n)
        w = 0.3
        color = TYPE_COLORS[stype]

        for col, (btype, bs_key, ps_key) in enumerate([
            ("Forbidden (r_min)", "bs_forb", "ps_forb"),
            ("Desired (r*)", "bs_des", "ps_des"),
        ]):
            ax = axes[row, col]
            bs_vals = [it[bs_key] for it in items]
            ps_vals = [it[ps_key] for it in items]

            bars1 = ax.bar(x - w/2, bs_vals, w, label="Bow / Stern",
                           color="#1565C0", alpha=0.85, edgecolor="white")
            bars2 = ax.bar(x + w/2, ps_vals, w, label="Port / Starboard",
                           color="#C62828", alpha=0.85, edgecolor="white")
            ax.axhline(1.0, color="black", linewidth=1, linestyle=":", alpha=0.5)

            for bars in [bars1, bars2]:
                for bar in bars:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2, h + 0.02,
                            f"{h:.2f}", ha="center", fontsize=9, fontweight="bold")

            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=10)
            ax.set_title(f"{stype} — {btype}", fontsize=13, fontweight="bold",
                         color=color)
            ax.set_ylabel("Ratio", fontsize=11)
            ax.grid(axis="y", alpha=0.3)
            if row == 0 and col == 0:
                ax.legend(fontsize=10, loc="upper right")

    # Annotation box
    fig.text(0.5, -0.01,
             "Bow/Stern > 1 → domain extends further ahead (ships keep more space in front)\n"
             "Port/Stbd > 1 → domain extends further to port (COLREGS give-way to starboard)",
             fontsize=10, ha="center", va="top",
             bbox=dict(boxstyle="round,pad=0.5", fc="#FFF9C4", ec="#FF8F00", alpha=0.95))

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {save_path}")
    plt.close(fig)


# ============================================================================
# Analysis 3: Comparison with Classical Models
# ============================================================================

def _smooth_empirical(thetas, radii, gauss_sigma=0.8, n_smooth=200):
    """Smooth empirical boundary values (same logic as 04 script)."""
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import gaussian_filter1d
    radii_s = gaussian_filter1d(radii, sigma=gauss_sigma, mode='wrap')
    thetas_ext = np.concatenate([thetas - 2 * np.pi, thetas, thetas + 2 * np.pi])
    radii_ext = np.concatenate([radii_s, radii_s, radii_s])
    cs = CubicSpline(thetas_ext, radii_ext)
    theta_fine = np.linspace(0, 2 * np.pi, n_smooth, endpoint=False)
    radii_fine = np.clip(cs(theta_fine), 0, None)
    theta_fine = np.append(theta_fine, theta_fine[0] + 2 * np.pi)
    radii_fine = np.append(radii_fine, radii_fine[0])
    return theta_fine, radii_fine


def _plot_one_classical(name, d, save_path):
    """Single polar plot comparing one empirical domain with classical models."""
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    L_m = d["L_mid"]
    L_nm = L_m / NM_TO_M
    V_kts = d.get("V_mean", 12)  # fallback 12 kts

    df = d["df"]
    thetas = df["theta_rad"].values
    r_forb = df["r_min"].values
    r_des = df["desired"].values

    # Smoothed empirical curves
    th_forb, r_forb_s = _smooth_empirical(thetas, r_forb)
    th_des, r_des_s = _smooth_empirical(thetas, r_des)

    ax.plot(th_forb, r_forb_s, "-", color="#C62828", linewidth=3,
            label="Empirical Forbidden", zorder=5)
    ax.fill(th_forb, r_forb_s, color="#C62828", alpha=0.12)
    ax.plot(th_des, r_des_s, "-", color="#1565C0", linewidth=3,
            label="Empirical Desired", zorder=5)

    theta_fine = np.linspace(0, 2 * np.pi, 360)

    # --- Fujii & Tanaka (1971) ---
    fujii_fore = 6 * L_nm
    fujii_aft = 2 * L_nm
    fujii_beam = 1.6 * L_nm

    fujii_r = np.zeros_like(theta_fine)
    for i, t in enumerate(theta_fine):
        cos_t, sin_t = np.cos(t), np.sin(t)
        a, b = (fujii_beam, fujii_fore) if cos_t >= 0 else (fujii_beam, fujii_aft)
        denom = np.sqrt((a * sin_t) ** 2 + (b * cos_t) ** 2)
        fujii_r[i] = (a * b) / denom if denom > 0 else 0

    ax.plot(theta_fine, fujii_r, "--", color="#FF6F00", linewidth=2.5, alpha=0.85,
            label="Fujii & Tanaka (1971)")

    # --- Goodwin (1975) ---
    goodwin_r = np.zeros_like(theta_fine)
    for i, t in enumerate(theta_fine):
        t_deg = np.degrees(t) % 360
        if t_deg <= 112.5:
            goodwin_r[i] = 0.85
        elif t_deg <= 247.5:
            goodwin_r[i] = 0.45
        else:
            goodwin_r[i] = 0.70

    ax.plot(theta_fine, goodwin_r, "-.", color="#6A1B9A", linewidth=2.5, alpha=0.85,
            label="Goodwin (1975)")

    # --- Coldwell (1983) ---
    cold_fore, cold_aft = 6 * L_nm, 1.75 * L_nm
    cold_stbd, cold_port = 2 * L_nm, 2 * L_nm

    coldwell_r = np.zeros_like(theta_fine)
    for i, t in enumerate(theta_fine):
        cos_t, sin_t = np.cos(t), np.sin(t)
        if cos_t >= 0 and sin_t >= 0:
            a, b = cold_stbd, cold_fore
        elif cos_t < 0 and sin_t >= 0:
            a, b = cold_stbd, cold_aft
        elif cos_t < 0 and sin_t < 0:
            a, b = cold_port, cold_aft
        else:
            a, b = cold_port, cold_fore
        denom = np.sqrt((a * sin_t) ** 2 + (b * cos_t) ** 2)
        coldwell_r[i] = (a * b) / denom if denom > 0 else 0

    ax.plot(theta_fine, coldwell_r, ":", color="#00695C", linewidth=2.5, alpha=0.85,
            label="Coldwell (1983)")

    # Formatting
    all_max = max(r_des_s.max(), fujii_r.max(),
                  goodwin_r.max(), coldwell_r.max())
    max_r = all_max * 1.15
    ax.set_ylim(0, max_r)
    ax.set_rticks(np.arange(0.5, max_r, 0.5))
    ax.set_rlabel_position(35)
    ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.4)

    ax.set_title(f"Empirical Domain vs Classical Models\n"
                 f"{name} (L ≈ {L_m:.0f} m, V ≈ {V_kts:.0f} kts)",
                 fontsize=15, fontweight="bold", pad=25, y=1.08)

    for deg, lbl in [(0, "BOW\n0°"), (90, "STBD\n90°"),
                      (180, "STERN\n180°"), (270, "PORT\n270°")]:
        ax.text(np.deg2rad(deg), max_r * 1.10, lbl,
                fontsize=12, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1))

    legend = ax.legend(loc="upper left", bbox_to_anchor=(1.12, 1.0), fontsize=11,
                       frameon=True, fancybox=False, edgecolor="black",
                       framealpha=0.95, borderpad=1.0)
    legend.get_frame().set_linewidth(1.2)

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_classical_comparison(data: dict, save_dir: Path):
    """Save one classical comparison plot per representative group."""
    representatives = {
        "CARGO 100-150m": data.get("CARGO 100-150m"),
        "CARGO >200m": data.get("CARGO >200m"),
        "TANKER 150-200m": data.get("TANKER 150-200m"),
    }
    for name, d in representatives.items():
        if d is None:
            continue
        safe = name.replace(" ", "_").replace(">", "gt")
        _plot_one_classical(name, d, save_dir / f"05_classical_{safe}.png")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Step 05: Cross-Group Analysis")
    print("=" * 70)

    # Get actual mean lengths from data
    mean_lengths = get_actual_mean_lengths(GROUPS)
    for name in GROUPS:
        if name in mean_lengths:
            GROUPS[name]["L_mid"] = round(mean_lengths[name]["length"], 1)
            GROUPS[name]["V_mean"] = round(mean_lengths[name]["speed"], 1)
            print(f"  {name}: L = {GROUPS[name]['L_mid']:.0f} m, "
                  f"V = {GROUPS[name]['V_mean']:.1f} kts")

    # Load all groups
    data = load_group_data(GROUPS)
    print(f"\n  Loaded {len(data)} groups")

    # Analysis 1: Area vs Length
    print("\n--- Analysis 1: Domain Area vs Ship Length ---")
    plot_area_vs_length(data, FIGURE_DIR / "05_area_vs_length.png")

    # Print summary table
    print(f"\n  {'Group':<25s} {'L(m)':>6s} {'Forb Area':>10s} {'Des Area':>10s}")
    print("  " + "-" * 55)
    for name, d in data.items():
        print(f"  {name:<25s} {d['L_mid']:>6.0f} {d['forbidden_area']:>10.4f} {d['desired_area']:>10.4f}")

    # Analysis 2: Asymmetry
    print("\n--- Analysis 2: Asymmetry Ratios ---")
    plot_asymmetry(data, FIGURE_DIR / "05_asymmetry.png")

    print(f"\n  {'Group':<25s} {'B/S forb':>9s} {'P/St forb':>10s} {'B/S des':>9s} {'P/St des':>10s}")
    print("  " + "-" * 65)
    for name, d in data.items():
        bs_f = d["bow_forb"] / d["stern_forb"]
        ps_f = d["port_forb"] / d["stbd_forb"]
        bs_d = d["bow_des"] / d["stern_des"]
        ps_d = d["port_des"] / d["stbd_des"]
        print(f"  {name:<25s} {bs_f:>9.2f} {ps_f:>10.2f} {bs_d:>9.2f} {ps_d:>10.2f}")

    # Analysis 3: Classical comparison (one plot per group)
    print("\n--- Analysis 3: Classical Model Comparison ---")
    plot_classical_comparison(data, FIGURE_DIR)

    print("\nDone.")
