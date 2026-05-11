"""
Step 04: Alpha-domain modeling (notebook approach).

Reads cssd_open_sea.parquet, groups by (ship_type, length_range),
applies per-sector 95% CI filtering, KDE, boundary computation,
speed-layer analysis, and visualization.

This script mirrors the notebook's ShipDomainBatchAnalyzer logic.

Input:  output/cssd_open_sea.parquet
Output: output/domain_params/*.csv, output/figures/04_*.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.stats import gaussian_kde
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# Config
# ============================================================================

OUTPUT_DIR = Path("output")
FIGURE_DIR = OUTPUT_DIR / "figures"
PARAMS_DIR = OUTPUT_DIR / "domain_params"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
PARAMS_DIR.mkdir(parents=True, exist_ok=True)

NUM_SECTORS = 24
SECTOR_ANGLE = 360.0 / NUM_SECTORS
L_THETA_LIMIT = 2.0
ALPHA_LEVELS = [0.1, 0.5, 0.7, 0.9]
BOTTOM_PERCENTILE = 0.05  # remove bottom 5% per sector
MIN_RECORDS = 1200        # min records to analyze a group (≈50/sector)
MIN_SECTOR_POINTS = 15    # min points per sector for KDE

SPEED_BINS = [
    (0, 10, "Low (<10 kts)"),
    (10, 50, "High (>10 kts)"),
]
MIN_SPEED_LAYER_COUNT = 1500  # skip speed layer if fewer (≈63 pts/sector)

LENGTH_BINS = [
    (0, 100, "0-100m"),
    (100, 200, "100-200m"),
    (200, float("inf"), ">200m"),
]

LENGTH_CATEGORIES = {
    stype: [(lo, hi, f"{stype} {label}") for lo, hi, label in LENGTH_BINS]
    for stype in ["CARGO", "TANKER", "PASSENGER", "FISHING", "TUGTOW", "OTHER"]
}


# ============================================================================
# Core: Per-sector 95% CI filter
# ============================================================================

def filter_by_sector_percentile(
    df: pd.DataFrame,
    ship_type: str,
    length_min: float,
    length_max: float,
    percentile: float = BOTTOM_PERCENTILE,
) -> Tuple[pd.DataFrame, dict]:
    """
    Select records for (ship_type, length_range), then remove the
    bottom `percentile` of distances in each sector.
    """
    # Select by type + length
    mask = df["own_ship_type"] == ship_type
    if length_max == float("inf"):
        mask &= df["own_ship_length"] >= length_min
    else:
        mask &= (df["own_ship_length"] >= length_min) & (df["own_ship_length"] < length_max)

    subset = df[mask].copy()
    n_raw = len(subset)

    if n_raw == 0:
        return pd.DataFrame(), {"n_raw": 0, "n_filtered": 0, "retention_rate": 0}

    # Per-sector percentile filter
    subset["relative_bearing"] = subset["relative_bearing"] % 360
    subset["_sector"] = (subset["relative_bearing"] // SECTOR_ANGLE).astype(int)

    keep_mask = pd.Series(True, index=subset.index)
    for sec_id in range(NUM_SECTORS):
        sec_mask = subset["_sector"] == sec_id
        sec_data = subset.loc[sec_mask, "distance"]
        if len(sec_data) > 0:
            threshold = sec_data.quantile(percentile)
            keep_mask &= ~(sec_mask & (subset["distance"] < threshold))

    filtered = subset[keep_mask].drop(columns=["_sector"]).reset_index(drop=True)
    stats = {
        "n_raw": n_raw,
        "n_filtered": len(filtered),
        "retention_rate": len(filtered) / n_raw * 100 if n_raw > 0 else 0,
    }
    return filtered, stats


# ============================================================================
# Core: KDE per sector
# ============================================================================

def calculate_sector_kdes(df: pd.DataFrame) -> dict:
    """
    For each sector, compute r_min and KDE of delta = distance - r_min.
    """
    df = df.copy()
    df["relative_bearing"] = df["relative_bearing"] % 360

    kde_results = {}
    for i in range(NUM_SECTORS):
        theta_start = i * SECTOR_ANGLE
        theta_end = (i + 1) * SECTOR_ANGLE

        sector_data = df[
            (df["relative_bearing"] >= theta_start)
            & (df["relative_bearing"] < theta_end)
            & (df["distance"] <= L_THETA_LIMIT)
        ]["distance"].values

        if len(sector_data) < MIN_SECTOR_POINTS:
            continue

        r_min = np.min(sector_data)
        delta_samples = sector_data - r_min

        kde = None
        if np.std(delta_samples) > 1e-5:
            kde = gaussian_kde(delta_samples)

        kde_results[i] = {
            "sector_bounds": (theta_start, theta_end),
            "r_min": r_min,
            "delta_samples": delta_samples,
            "kde": kde,
            "point_count": len(sector_data),
        }
    return kde_results


# ============================================================================
# Core: Compute boundaries (forbidden, alpha, desired)
# ============================================================================

def calculate_all_boundaries(kde_results: dict) -> dict:
    """
    From KDE results, compute:
      - forbidden_boundary: r_min per sector
      - alpha_boundaries: r_min + delta_alpha per sector for each alpha
      - desired_boundary: r* = argmax[kde(r-r_min)/r]
    """
    boundaries = {
        "forbidden_boundary": {},
        "alpha_boundaries": {a: {} for a in ALPHA_LEVELS},
        "desired_boundary": {},
    }

    for sec_idx, res in kde_results.items():
        theta_start, theta_end = res["sector_bounds"]
        theta_center = np.deg2rad(theta_start + SECTOR_ANGLE / 2)

        r_min = res["r_min"]
        kde = res["kde"]

        # Forbidden
        boundaries["forbidden_boundary"][theta_center] = r_min

        if kde is None:
            for a in ALPHA_LEVELS:
                boundaries["alpha_boundaries"][a][theta_center] = r_min
            boundaries["desired_boundary"][theta_center] = r_min
            continue

        # Alpha boundaries
        delta_max = res["delta_samples"].max()
        delta_space = np.linspace(0, delta_max, 500)
        for a in ALPHA_LEVELS:
            try:
                cdf = [kde.integrate_box_1d(0, d) for d in delta_space]
                delta_a = np.interp(a, cdf, delta_space)
                boundaries["alpha_boundaries"][a][theta_center] = r_min + delta_a
            except Exception:
                boundaries["alpha_boundaries"][a][theta_center] = r_min

        # Desired boundary: r* = argmax[kde(r - r_min) / r]
        r_space = np.linspace(r_min + 1e-6, L_THETA_LIMIT, 500)
        density_proxy = kde(r_space - r_min) / r_space
        r_star = r_space[np.argmax(density_proxy)]
        boundaries["desired_boundary"][theta_center] = r_star

    return boundaries


# ============================================================================
# Area calculation
# ============================================================================

def domain_area(boundary_dict: dict) -> float:
    """Polar area: A = 0.5 * sum(r_i^2 * dtheta)."""
    if not boundary_dict:
        return 0.0
    items = sorted(boundary_dict.items())
    thetas = np.array([t for t, _ in items])
    radii = np.array([r for _, r in items])
    n = len(thetas)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        dtheta = thetas[j] - thetas[i]
        if dtheta < 0:
            dtheta += 2 * np.pi
        area += 0.5 * (radii[i] ** 2 + radii[j] ** 2) * dtheta / 2
    return abs(area)


# ============================================================================
# Speed layer analysis
# ============================================================================

def create_speed_layers(df: pd.DataFrame) -> dict:
    """Split data into speed bins, skipping layers with insufficient data."""
    layers = {}
    for i, (lo, hi, label) in enumerate(SPEED_BINS):
        mask = (df["own_speed"] >= lo) & (df["own_speed"] < hi)
        layer_df = df[mask]
        if len(layer_df) < MIN_SPEED_LAYER_COUNT:
            if len(layer_df) > 0:
                print(f"  Speed layer '{label}': {len(layer_df):,} records "
                      f"< {MIN_SPEED_LAYER_COUNT:,} threshold, SKIPPED")
            continue
        layers[f"Layer_{i+1}"] = {
            "data": layer_df,
            "speed_range": (lo, hi),
            "label": label,
            "count": len(layer_df),
            "mean_speed": layer_df["own_speed"].mean(),
        }
    return layers


def compute_layered_domains(speed_layers: dict) -> dict:
    """Compute domain boundaries for each speed layer."""
    results = {}
    for name, info in speed_layers.items():
        kde_res = calculate_sector_kdes(info["data"])
        if not kde_res:
            print(f"  WARNING: {name} has no valid sectors, skipping")
            continue
        boundaries = calculate_all_boundaries(kde_res)
        results[name] = {
            "label": info["label"],
            "speed_range": info["speed_range"],
            "mean_speed": info["mean_speed"],
            "data_count": info["count"],
            "kde_results": kde_res,
            "boundaries": boundaries,
        }
    return results


# ============================================================================
# Visualization: Polar domain plot
# ============================================================================

def _smooth_boundary(bdict, n_smooth=200, gauss_sigma=0):
    """Smooth a boundary dict using cubic interpolation for publication-quality curves.

    gauss_sigma: circular Gaussian smoothing (in sector units) applied to the 24 raw
                 boundary values BEFORE cubic interpolation.  0 = no pre-smoothing,
                 1.5 ≈ smoothing over ±3 sectors (45°) — good for noisy speed layers.
    """
    if not bdict or len(bdict) < 4:
        return [], []
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import gaussian_filter1d
    items = sorted(bdict.items())
    thetas = np.array([t for t, _ in items])
    radii = np.array([r for _, r in items])
    # Stage 1: circular Gaussian pre-smoothing on the 24 discrete sector values
    if gauss_sigma > 0:
        radii = gaussian_filter1d(radii, sigma=gauss_sigma, mode='wrap')
    # Stage 2: CubicSpline interpolation for visual smoothness
    # Wrap: repeat data on both sides for smooth periodic interpolation
    thetas_ext = np.concatenate([thetas - 2 * np.pi, thetas, thetas + 2 * np.pi])
    radii_ext = np.concatenate([radii, radii, radii])
    cs = CubicSpline(thetas_ext, radii_ext)
    theta_fine = np.linspace(0, 2 * np.pi, n_smooth, endpoint=False)
    radii_fine = cs(theta_fine)
    radii_fine = np.clip(radii_fine, 0, None)
    # Close the curve
    theta_fine = np.append(theta_fine, theta_fine[0] + 2 * np.pi)
    radii_fine = np.append(radii_fine, radii_fine[0])
    return theta_fine, radii_fine


def plot_domain_polar(
    df: pd.DataFrame,
    boundaries: dict,
    title: str = "Ship Domain",
    save_path: Path = None,
):
    """Polar scatter + smoothed boundary overlay."""
    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    # Scatter (subsample for performance, lighter color)
    n_total = len(df)
    sample_size = min(10000, n_total)
    sampled = df.sample(sample_size, random_state=42) if n_total > sample_size else df
    rb_rad = np.deg2rad(sampled["relative_bearing"] % 360)
    ax.scatter(rb_rad, sampled["distance"], s=2, alpha=0.08, c="#CCCCCC",
               zorder=1, rasterized=True,
               label=f"CSSD Points (N={n_total:,})")

    # Smoothed boundaries
    def _plot_boundary(bdict, color, ls, lw, label, fill=False, zorder=4):
        if not bdict:
            return
        thetas, radii = _smooth_boundary(bdict, gauss_sigma=0.8)
        if len(thetas) == 0:
            return
        ax.plot(thetas, radii, color=color, linestyle=ls, linewidth=lw,
                label=label, zorder=zorder, alpha=0.95)
        if fill:
            ax.fill(thetas, radii, color=color, alpha=0.15, zorder=zorder - 1)

    _plot_boundary(boundaries["forbidden_boundary"], "#DC0000", "-", 3,
                   r"Forbidden ($r_{min}$)", fill=True, zorder=7)
    _plot_boundary(boundaries["desired_boundary"], "#0073C2", "-", 3,
                   r"Desired ($r^*$)", zorder=6)
    # Notebook color scheme for alpha boundaries
    alpha_colors = {0.1: "#FDB462", 0.5: "#80B1D3", 0.7: "#BC80BD", 0.9: "#BEBADA"}
    for a in ALPHA_LEVELS:
        _plot_boundary(boundaries["alpha_boundaries"][a],
                       alpha_colors.get(a, "#999999"), "--", 2.0,
                       f"$\\alpha$={a}", zorder=5)

    # Own ship marker
    ax.plot(0, 0, marker="*", color="#E64B35", markersize=18, linestyle="None",
            label="Own Ship", zorder=10, markeredgecolor="black", markeredgewidth=1.5)

    # Direction labels
    for deg, lbl in [(0, "BOW\n0°"), (90, "STBD\n90°"),
                      (180, "STERN\n180°"), (270, "PORT\n270°")]:
        ax.text(np.deg2rad(deg), L_THETA_LIMIT * 1.12, lbl,
                fontsize=13, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="black", lw=1.2))

    ax.set_ylim(0, L_THETA_LIMIT + 0.1)
    ax.set_rticks([0.5, 1.0, 1.5, 2.0])
    ax.set_rlabel_position(35)
    ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.4)
    ax.set_title(title, fontsize=16, fontweight="bold", pad=25, y=1.08)
    legend = ax.legend(loc="upper left", bbox_to_anchor=(1.12, 1.0), fontsize=10,
                       frameon=True, fancybox=False, edgecolor="black",
                       framealpha=0.95, borderpad=1.0)
    legend.get_frame().set_linewidth(1.2)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
        print(f"  Saved: {save_path}")
    plt.close(fig)


# ============================================================================
# Visualization: Sector PDF diagnostic
# ============================================================================

def plot_sector_pdfs(
    kde_results: dict,
    sectors: List[int] = [0, 6, 12, 18],
    title: str = "PDF of delta(theta)",
    save_path: Path = None,
):
    """Plot KDE curves for selected sectors."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#50D8A4", "#A79FEE", "#568CE4", "#F39B7F"]
    sector_names = {0: "Bow (0)", 6: "Stbd (6)", 12: "Stern (12)", 18: "Port (18)"}

    for idx, sec in enumerate(sectors):
        if sec not in kde_results:
            continue
        res = kde_results[sec]
        if res["kde"] is None:
            continue
        delta_max = res["delta_samples"].max()
        x = np.linspace(0, delta_max, 300)
        y = res["kde"](x)
        label = f"{sector_names.get(sec, f'Sec {sec}')}: r_min={res['r_min']:.3f}, n={res['point_count']}"
        ax.plot(x, y, linewidth=2, color=colors[idx % len(colors)], label=label)
        ax.fill_between(x, y, alpha=0.15, color=colors[idx % len(colors)])

    ax.set_xlabel("delta = distance - r_min (NM)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
        print(f"  Saved: {save_path}")
    plt.close(fig)


# ============================================================================
# Visualization: Speed layer comparison
# ============================================================================

def plot_speed_comparison(
    layered_results: dict,
    boundary_type: str = "forbidden_boundary",
    title: str = "Domain Comparison by Speed",
    save_path: Path = None,
):
    """Overlay smoothed domains from different speed layers on one polar plot."""
    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    n_layers = len(layered_results)
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, max(n_layers, 1)))

    for idx, (name, res) in enumerate(layered_results.items()):
        bdict = res["boundaries"][boundary_type]
        if not bdict:
            continue
        # Adaptive smoothing: more smoothing when fewer data points per sector
        n_pts = res["data_count"]
        if n_pts < 3000:
            sigma = 1.5
        elif n_pts < 8000:
            sigma = 1.0
        else:
            sigma = 0.8
        thetas, radii = _smooth_boundary(bdict, gauss_sigma=sigma)
        if len(thetas) == 0:
            continue
        ax.plot(thetas, radii, linewidth=2.5, color=colors[idx], alpha=0.85,
                label=f"{res['label']} (n={res['data_count']:,})")
        ax.fill(thetas, radii, color=colors[idx], alpha=0.12)

    # Own ship marker
    ax.plot(0, 0, marker="*", color="#E64B35", markersize=18, linestyle="None",
            label="Own Ship", zorder=10, markeredgecolor="black", markeredgewidth=1.5)

    # Direction labels
    for deg, lbl in [(0, "BOW\n0°"), (90, "STBD\n90°"),
                      (180, "STERN\n180°"), (270, "PORT\n270°")]:
        ax.text(np.deg2rad(deg), L_THETA_LIMIT * 1.12, lbl,
                fontsize=12, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1))

    ax.set_ylim(0, L_THETA_LIMIT + 0.1)
    ax.set_rticks([0.5, 1.0, 1.5, 2.0])
    ax.set_rlabel_position(35)
    ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.4)

    boundary_label = boundary_type.replace("_boundary", "").replace("_", " ").title()
    ax.set_title(f"{title}\n({boundary_label} Boundary)",
                 fontsize=15, fontweight="bold", pad=25, y=1.08)
    legend = ax.legend(loc="upper left", bbox_to_anchor=(1.12, 1.0), fontsize=10,
                       frameon=True, fancybox=False, edgecolor="black",
                       framealpha=0.95, borderpad=1.0)
    legend.get_frame().set_linewidth(1.2)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
        print(f"  Saved: {save_path}")
    plt.close(fig)


# ============================================================================
# Visualization: Area comparison bar chart
# ============================================================================

def plot_area_bars(
    layered_results: dict,
    ship_length_m: float,
    title_prefix: str = "",
    save_path: Path = None,
):
    """Bar chart comparing forbidden/desired/alpha areas across speed layers."""
    layers = list(layered_results.keys())
    labels = [layered_results[k]["label"] for k in layers]

    forbidden_areas = []
    desired_areas = []
    for k in layers:
        b = layered_results[k]["boundaries"]
        forbidden_areas.append(domain_area(b["forbidden_boundary"]))
        desired_areas.append(domain_area(b["desired_boundary"]))

    nm_to_m = 1852
    L2 = ship_length_m ** 2

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: NM^2
    ax = axes[0]
    x = np.arange(len(layers))
    w = 0.35
    ax.bar(x - w / 2, forbidden_areas, w, label="Forbidden", color="#C62828", alpha=0.8)
    ax.bar(x + w / 2, desired_areas, w, label="Desired", color="#1565C0", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel("Area (NM^2)")
    ax.set_title(f"{title_prefix}Domain Area by Speed", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Right: normalized by L^2
    ax = axes[1]
    forb_norm = [a * (nm_to_m ** 2) / L2 for a in forbidden_areas]
    des_norm = [a * (nm_to_m ** 2) / L2 for a in desired_areas]
    ax.bar(x - w / 2, forb_norm, w, label="Forbidden", color="#C62828", alpha=0.8)
    ax.bar(x + w / 2, des_norm, w, label="Desired", color="#1565C0", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel(f"Normalized Area (L^2, L={ship_length_m:.0f}m)")
    ax.set_title(f"{title_prefix}Normalized Domain Area", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
        print(f"  Saved: {save_path}")
    plt.close(fig)


# ============================================================================
# Save domain parameters to CSV
# ============================================================================

def save_domain_params(boundaries: dict, kde_results: dict, label: str):
    """Save boundary values per sector to CSV."""
    rows = []
    for sec_idx in sorted(kde_results.keys()):
        theta_start, theta_end = kde_results[sec_idx]["sector_bounds"]
        theta_center = np.deg2rad(theta_start + SECTOR_ANGLE / 2)
        row = {
            "sector": sec_idx,
            "theta_deg": theta_start + SECTOR_ANGLE / 2,
            "theta_rad": theta_center,
            "r_min": boundaries["forbidden_boundary"].get(theta_center, np.nan),
            "desired": boundaries["desired_boundary"].get(theta_center, np.nan),
            "n_points": kde_results[sec_idx]["point_count"],
        }
        for a in ALPHA_LEVELS:
            row[f"alpha_{a}"] = boundaries["alpha_boundaries"][a].get(theta_center, np.nan)
        rows.append(row)

    df = pd.DataFrame(rows)
    safe_label = label.replace(" ", "_").replace(">", "gt").replace("/", "_")
    path = PARAMS_DIR / f"domain_{safe_label}.csv"
    df.to_csv(path, index=False)
    print(f"  Params saved: {path}")


# ============================================================================
# Print boundary summary
# ============================================================================

def print_boundary_summary(boundaries: dict, kde_results: dict, label: str):
    """Print a concise summary of domain boundaries."""
    directions = {
        "Bow": 0, "Stbd": NUM_SECTORS // 4,
        "Stern": NUM_SECTORS // 2, "Port": 3 * NUM_SECTORS // 4,
    }
    print(f"\n  --- {label} ---")
    for dname, sec in directions.items():
        if sec not in kde_results:
            continue
        theta_center = np.deg2rad(sec * SECTOR_ANGLE + SECTOR_ANGLE / 2)
        r_min = boundaries["forbidden_boundary"].get(theta_center, float("nan"))
        desired = boundaries["desired_boundary"].get(theta_center, float("nan"))
        alpha_90 = boundaries["alpha_boundaries"].get(0.9, {}).get(theta_center, float("nan"))
        print(f"  {dname:>5s}: r_min={r_min:.3f}  desired={desired:.3f}  "
              f"alpha_0.9={alpha_90:.3f}  n={kde_results[sec]['point_count']}")


# ============================================================================
# Analyze one (ship_type, length_range) group
# ============================================================================

def analyze_group(
    cssd_open_sea: pd.DataFrame,
    ship_type: str,
    length_min: float,
    length_max: float,
    label: str,
) -> Optional[dict]:
    """Full analysis pipeline for one ship type + length group."""
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")

    # 1. Filter
    filtered, stats = filter_by_sector_percentile(
        cssd_open_sea, ship_type, length_min, length_max
    )
    print(f"  Raw: {stats['n_raw']:,}  Filtered: {stats['n_filtered']:,}  "
          f"({stats['retention_rate']:.1f}%)")

    if stats["n_raw"] < MIN_RECORDS:
        print(f"  SKIPPED: only {stats['n_raw']} raw records (< {MIN_RECORDS})")
        return None

    # 2. KDE
    kde_results = calculate_sector_kdes(filtered)
    print(f"  Valid sectors: {len(kde_results)}/{NUM_SECTORS}")
    if not kde_results:
        print("  SKIPPED: no valid sectors")
        return None

    # 3. Boundaries
    boundaries = calculate_all_boundaries(kde_results)
    print_boundary_summary(boundaries, kde_results, label)

    # 4. Save params
    save_domain_params(boundaries, kde_results, label)

    # 5. Visualize: polar domain
    safe = label.replace(" ", "_").replace(">", "gt").replace("/", "_")
    plot_domain_polar(filtered, boundaries, title=f"Ship Domain - {label}",
                      save_path=FIGURE_DIR / f"04_domain_{safe}.png")

    # 6. Visualize: sector PDFs
    plot_sector_pdfs(kde_results, title=f"Sector PDFs - {label}",
                     save_path=FIGURE_DIR / f"04_pdf_{safe}.png")

    # 7. Speed layer analysis
    speed_layers = create_speed_layers(filtered)
    layered_results = compute_layered_domains(speed_layers)

    if len(layered_results) >= 2:
        plot_speed_comparison(
            layered_results, "forbidden_boundary",
            title=f"Forbidden Boundary by Speed - {label}",
            save_path=FIGURE_DIR / f"04_speed_forbidden_{safe}.png",
        )
        plot_speed_comparison(
            layered_results, "desired_boundary",
            title=f"Desired Boundary by Speed - {label}",
            save_path=FIGURE_DIR / f"04_speed_desired_{safe}.png",
        )
        # Area comparison
        mean_len = filtered["own_ship_length"].mean()
        if mean_len > 0:
            plot_area_bars(
                layered_results, mean_len, title_prefix=f"{label} - ",
                save_path=FIGURE_DIR / f"04_area_{safe}.png",
            )

    return {
        "label": label,
        "filtered": filtered,
        "kde_results": kde_results,
        "boundaries": boundaries,
        "speed_layers": speed_layers,
        "layered_results": layered_results,
    }


# ============================================================================
# Main: batch analyze all groups
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Step 04: Alpha-Domain Modeling (Notebook Approach)")
    print("=" * 70)

    # Load
    data_path = OUTPUT_DIR / "cssd_open_sea.parquet"
    if not data_path.exists():
        print(f"ERROR: {data_path} not found. Run 03_load_and_filter.py first.")
        exit(1)

    cssd = pd.read_parquet(data_path)
    print(f"Loaded {len(cssd):,} records from {data_path}")

    # Analyze each group
    all_results = {}
    skipped = []

    for ship_type, categories in LENGTH_CATEGORIES.items():
        for length_min, length_max, cat_label in categories:
            result = analyze_group(cssd, ship_type, length_min, length_max, cat_label)
            if result:
                all_results[cat_label] = result
            else:
                skipped.append(cat_label)

    # NOTE: OVERALL (all types mixed) is skipped because mixing different
    # ship types without per-sector filtering produces meaningless r_min ≈ 0.
    # Use the per-group results instead.

    # Final summary
    print(f"\n{'='*70}")
    print("FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"  Analyzed: {len(all_results)} groups")
    print(f"  Skipped:  {len(skipped)} groups")
    if skipped:
        for s in skipped:
            print(f"    - {s}")
    print(f"\n  Figures: {FIGURE_DIR}/")
    print(f"  Params:  {PARAMS_DIR}/")
