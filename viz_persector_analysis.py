#!/usr/bin/env python3
"""
Per-sector CSSD: data distribution + stratified domain modeling.

Stratification (same as paper):
  1. Ship type + length groups:
     - CARGO:  50-100m, 100-150m, 150-200m, >200m
     - TANKER: 100-150m, 150-200m
  2. Within each group, further stratify by speed:
     - slow (0-10 kn), medium (10-15 kn), fast (15+ kn)

Outputs: output/cssd_persector_analysis/
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.interpolate import CubicSpline
from pathlib import Path

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "dejavuserif"

# ======================================================================
# Config
# ======================================================================
CSSD_PATH = Path("output/cssd_ps_open_sea.parquet")
OUT_DIR   = Path("output/cssd_persector_analysis")

NUM_SECTORS      = 24
SECTOR_ANGLE_DEG = 15.0
ALPHA_LEVELS     = [0.50, 0.75, 0.90, 0.95]
ALPHA_COLORS     = {0.50: "#2196F3", 0.75: "#4CAF50", 0.90: "#FF9800", 0.95: "#F44336"}
BOTTOM_PERCENTILE = 0.05
MIN_SECTOR_SAMPLES = 15
SECTOR_SMOOTH_WINDOW = 3
MIN_GROUP_RECORDS = 200

SPEED_BINS = {"slow": (0, 10), "medium": (10, 15), "fast": (15, 50)}

# Ship type + length groups (same as paper)
TYPE_LENGTH_GROUPS = [
    {"label": "CARGO_50-100m",  "ship_type": "CARGO",  "length_min": 50,  "length_max": 100},
    {"label": "CARGO_100-150m", "ship_type": "CARGO",  "length_min": 100, "length_max": 150},
    {"label": "CARGO_150-200m", "ship_type": "CARGO",  "length_min": 150, "length_max": 200},
    {"label": "CARGO_>200m",    "ship_type": "CARGO",  "length_min": 200, "length_max": 9999},
    {"label": "TANKER_100-150m","ship_type": "TANKER", "length_min": 100, "length_max": 150},
    {"label": "TANKER_150-200m","ship_type": "TANKER", "length_min": 150, "length_max": 200},
]

SECTOR_CENTERS_DEG = np.array(
    [s * SECTOR_ANGLE_DEG + SECTOR_ANGLE_DEG / 2 for s in range(NUM_SECTORS)]
)


# ======================================================================
# Domain modeling
# ======================================================================

def circular_smooth(values, window=SECTOR_SMOOTH_WINDOW):
    n = len(values)
    half = window // 2
    result = np.full(n, np.nan)
    for i in range(n):
        indices = [(i + j) % n for j in range(-half, half + 1)]
        neighbors = values[indices]
        valid = neighbors[~np.isnan(neighbors)]
        if len(valid) > 0:
            result[i] = np.mean(valid)
    return result


def smooth_boundary(values, num_points=360):
    valid = ~np.isnan(values)
    if valid.sum() < 4:
        return None, None
    angles = SECTOR_CENTERS_DEG[valid]
    vals = values[valid]
    wrapped_a = np.concatenate([angles - 360, angles, angles + 360])
    wrapped_v = np.concatenate([vals, vals, vals])
    cs = CubicSpline(wrapped_a, wrapped_v)
    fine_a = np.linspace(0, 360, num_points, endpoint=False)
    fine_v = np.maximum(cs(fine_a), 0)
    return np.radians(fine_a), fine_v


def compute_alpha_domain(cssd_df):
    r_min = np.full(NUM_SECTORS, np.nan)
    n_samples = np.zeros(NUM_SECTORS, dtype=int)
    domain = {a: np.full(NUM_SECTORS, np.nan) for a in ALPHA_LEVELS}
    desired = np.full(NUM_SECTORS, np.nan)

    for s in range(NUM_SECTORS):
        dists = cssd_df.loc[cssd_df["sector_id"] == s, "distance"].values
        n_samples[s] = len(dists)
        if len(dists) < MIN_SECTOR_SAMPLES:
            continue
        dists_sorted = np.sort(dists)
        crit_idx = min(int(np.ceil(len(dists) * BOTTOM_PERCENTILE)), len(dists) - 1)
        dists_f = dists[dists >= dists_sorted[crit_idx]]
        if len(dists_f) < MIN_SECTOR_SAMPLES:
            continue
        rm = np.min(dists_f)
        r_min[s] = rm
        delta = dists_f - rm
        delta = delta[delta >= 0]
        if len(delta) < MIN_SECTOR_SAMPLES or np.std(delta) < 1e-5:
            continue
        try:
            kde = gaussian_kde(delta, bw_method="scott")
        except Exception:
            continue
        x_max = max(np.percentile(delta, 99.5) * 1.5, 0.1)
        x_grid = np.linspace(0, x_max, 2000)
        pdf = kde(x_grid)
        dx = x_grid[1] - x_grid[0]
        cdf = np.cumsum(pdf) * dx
        if cdf[-1] > 0:
            cdf /= cdf[-1]
        for alpha in ALPHA_LEVELS:
            idx = np.searchsorted(cdf, alpha)
            domain[alpha][s] = rm + x_grid[min(idx, len(x_grid) - 1)]
        r_space = np.linspace(rm + 1e-6, 2.0, 500)
        density_proxy = kde(r_space - rm) / r_space
        desired[s] = r_space[np.argmax(density_proxy)]

    # No circular smoothing — keep per-sector values independent;
    # CubicSpline interpolation handles visualization smoothing.
    stats = {"r_min": r_min, "n_samples": n_samples, "desired_boundary": desired}
    return domain, stats


# ======================================================================
# Filter helper
# ======================================================================

def filter_group(df, ship_type, length_min, length_max):
    mask = (df["own_ship_type"] == ship_type)
    mask &= (df["own_ship_length"] >= length_min) & (df["own_ship_length"] < length_max)
    return df[mask].copy()


def filter_speed(df, speed_cat):
    lo, hi = SPEED_BINS[speed_cat]
    return df[(df["own_speed"] >= lo) & (df["own_speed"] < hi)].copy()


# ======================================================================
# Plotting: multi-panel domain comparison
# ======================================================================

def plot_domain_comparison(domains_dict, suptitle, filename, out_dir, max_r=None):
    n = len(domains_dict)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, subplot_kw={"projection": "polar"},
                              figsize=(7 * n, 7))
    if n == 1:
        axes = [axes]
    if max_r is None:
        max_r = 0
        for domain, _ in domains_dict.values():
            for vals in domain.values():
                v = vals[~np.isnan(vals)]
                if len(v) > 0:
                    max_r = max(max_r, np.nanmax(v))
        max_r = min(max_r * 1.1, 2.5)

    for ax, (label, (domain, stats)) in zip(axes, domains_dict.items()):
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        for alpha in sorted(domain.keys()):
            color = ALPHA_COLORS.get(alpha, "gray")
            theta, r = smooth_boundary(domain[alpha])
            if theta is None:
                continue
            tc = np.append(theta, theta[0]); rc = np.append(r, r[0])
            ax.plot(tc, rc, color=color, linewidth=2, label=f"$\\alpha$ = {alpha:.2f}")
            ax.fill(tc, rc, color=color, alpha=0.05)
        theta_d, r_d = smooth_boundary(stats["desired_boundary"])
        if theta_d is not None:
            tc = np.append(theta_d, theta_d[0]); rc = np.append(r_d, r_d[0])
            ax.plot(tc, rc, color="black", lw=2, label="Desired boundary")
        theta_rm, r_rm = smooth_boundary(stats["r_min"])
        if theta_rm is not None:
            tc = np.append(theta_rm, theta_rm[0]); rc = np.append(r_rm, r_rm[0])
            ax.plot(tc, rc, color="black", lw=1.5, ls="--", label="Forbidden", alpha=0.6)
        ax.plot(0, 0, "r*", markersize=10, zorder=10)
        ax.set_rlim(0, max_r)
        ax.set_title(label, fontsize=11, pad=15)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(handles), 7),
               fontsize=10, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(suptitle, fontsize=14, y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {filename}")


# ======================================================================
# Plotting: single domain polar plot
# ======================================================================

def plot_single_domain(df_group, domain, stats, title, filename, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8),
                                     subplot_kw={"projection": "polar"})

    # Left: scatter
    ax1.set_theta_zero_location("N"); ax1.set_theta_direction(-1)
    theta = np.radians(df_group["relative_bearing"].values)
    r = df_group["distance"].values
    ax1.scatter(theta, r, s=3, alpha=0.2, c="#90CAF9", edgecolors="none", rasterized=True)
    for s in range(NUM_SECTORS):
        angle = np.radians(s * SECTOR_ANGLE_DEG)
        ax1.plot([angle, angle], [0, 2.1], color="#BDBDBD", lw=0.4, ls="--", zorder=0)
    ax1.set_rlim(0, 2.15); ax1.set_rticks([0.5, 1.0, 1.5, 2.0])
    ax1.set_title(f"CSSD Scatter\n(n = {len(df_group):,})", fontsize=11, pad=15)

    # Right: domain
    ax2.set_theta_zero_location("N"); ax2.set_theta_direction(-1)
    for alpha in sorted(domain.keys()):
        color = ALPHA_COLORS.get(alpha, "gray")
        th, rv = smooth_boundary(domain[alpha])
        if th is None:
            continue
        tc = np.append(th, th[0]); rc = np.append(rv, rv[0])
        ax2.plot(tc, rc, color=color, lw=2.5, label=f"$\\alpha$ = {alpha:.2f}")
        ax2.fill(tc, rc, color=color, alpha=0.05)
    th_rm, r_rm = smooth_boundary(stats["r_min"])
    if th_rm is not None:
        tc = np.append(th_rm, th_rm[0]); rc = np.append(r_rm, r_rm[0])
        ax2.plot(tc, rc, color="black", lw=1.5, ls="--", label="Forbidden", alpha=0.7)
    th_d, r_d = smooth_boundary(stats["desired_boundary"])
    if th_d is not None:
        tc = np.append(th_d, th_d[0]); rc = np.append(r_d, r_d[0])
        ax2.plot(tc, rc, color="black", lw=2.5, label="Desired boundary")
    ax2.plot(0, 0, "r*", markersize=12, zorder=10)
    ax2.set_rlim(0, 2.2); ax2.set_rticks([0.5, 1.0, 1.5, 2.0])
    ax2.set_title("Domain Boundaries", fontsize=11, pad=15)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=10)

    fig.suptitle(title, fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {filename}")


# ======================================================================
# Plotting: KDE at Goodwin 3 sectors (COLREGs)
# ======================================================================

# Goodwin (1975) three-sector definition based on COLREGs navigation lights
GOODWIN_SECTORS = {
    "Starboard (0°–112.5°)": (0.0, 112.5),
    "Stern (112.5°–247.5°)": (112.5, 247.5),
    "Port (247.5°–360°)":    (247.5, 360.0),
}


def _select_goodwin(df, bearing_lo, bearing_hi):
    """Select CSSD records whose relative_bearing falls in [lo, hi)."""
    return df[(df["relative_bearing"] >= bearing_lo) &
              (df["relative_bearing"] < bearing_hi)]["distance"].values


def plot_kde_3sectors(df_group, title, filename, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, (name, (blo, bhi)) in zip(axes, GOODWIN_SECTORS.items()):
        dists = _select_goodwin(df_group, blo, bhi)
        if len(dists) < MIN_SECTOR_SAMPLES:
            ax.set_title(f"{name}\n(n={len(dists)}, too few)"); continue
        ds = np.sort(dists)
        ci = min(int(np.ceil(len(dists) * BOTTOM_PERCENTILE)), len(dists) - 1)
        df2 = dists[dists >= ds[ci]]
        rm = np.min(df2); delta = df2 - rm; delta = delta[delta >= 0]
        if len(delta) < MIN_SECTOR_SAMPLES or np.std(delta) < 1e-5:
            ax.set_title(f"{name}\n(insufficient)"); continue
        kde = gaussian_kde(delta, bw_method="scott")
        x_delta = np.linspace(0, np.percentile(delta, 99) * 1.3, 500)
        r = rm + x_delta  # absolute distance axis

        # f(δ) curve — plotted against r
        pdf_vals = kde(x_delta)
        ax.plot(r, pdf_vals, color="#1565C0", lw=2, label="$f(\\delta)$")
        ax.fill_between(r, pdf_vals, alpha=0.12, color="#1565C0")
        ax.hist(df2, bins=40, density=True, alpha=0.25, color="gray", edgecolor="white")

        # f(δ)/r curve on twin axis — plotted against r
        r_safe = np.where(r > 0, r, 1e-6)
        areal = pdf_vals / r_safe
        ax2 = ax.twinx()
        ax2.plot(r, areal, color="#D32F2F", lw=1.8, ls="-", label="$f(\\delta)/r$")
        desired_idx = np.argmax(areal)
        desired_r = r[desired_idx]
        ax.axvline(desired_r, color="#D32F2F", ls=":", lw=2, alpha=0.8,
                   label=f"Desired: {desired_r:.3f}")
        ax2.set_ylabel("$f(\\delta)/r$", color="#D32F2F", fontsize=9)
        ax2.tick_params(axis="y", labelcolor="#D32F2F")

        # r_min vertical line
        ax.axvline(rm, color="black", ls="--", lw=1.5, alpha=0.6,
                   label=f"$r_{{min}}$: {rm:.3f}")

        # α-contours from CDF
        cdf = np.cumsum(pdf_vals) * (x_delta[1] - x_delta[0])
        if cdf[-1] > 0:
            cdf /= cdf[-1]
        for al, col in ALPHA_COLORS.items():
            idx = np.searchsorted(cdf, al)
            if idx < len(r):
                ax.axvline(r[idx], color=col, ls="--", lw=1.5,
                           label=f"$\\alpha$={al:.2f}: {r[idx]:.3f}")

        ax.set_xlabel("$r$ = CSSD (NM)")
        ax.set_ylabel("Density $f(\\delta)$")
        ax.set_title(f"{name}\nn={len(dists):,}", fontsize=10)

        # Combined legend
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="upper right")
        ax.grid(alpha=0.3)

    fig.suptitle(title, fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {filename}")


# ======================================================================
# Save domain CSV
# ======================================================================

def save_domain_csv(domain, stats, label, out_dir):
    rows = []
    for s in range(NUM_SECTORS):
        row = {"sector_id": s, "bearing_center": SECTOR_CENTERS_DEG[s],
               "n_samples": stats["n_samples"][s],
               "r_min": stats["r_min"][s],
               "desired": stats["desired_boundary"][s]}
        for a in ALPHA_LEVELS:
            row[f"R_alpha_{a:.2f}"] = domain[a][s]
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / f"domain_{label}.csv",
                               index=False, float_format="%.4f")


def print_summary_line(label, n, domain, stats):
    rm = np.nanmean(stats["r_min"])
    db = np.nanmean(stats["desired_boundary"])
    vals = {a: np.nanmean(domain[a][~np.isnan(domain[a])]) for a in ALPHA_LEVELS}
    print(f"  {label:>25s}  {n:>7,}  {rm:>6.3f}  {db:>7.3f}"
          f"  {vals[0.5]:>7.3f}  {vals[0.75]:>7.3f}  {vals[0.9]:>7.3f}  {vals[0.95]:>7.3f}")


# ======================================================================
# Main
# ======================================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {CSSD_PATH}...")
    df = pd.read_parquet(CSSD_PATH)
    print(f"  Records: {len(df):,}, Own ships: {df['own_mmsi'].nunique():,}")

    all_models = []  # for summary table

    # ==================================================================
    # 1. Overall domain
    # ==================================================================
    print(f"\n{'='*70}")
    print("1. OVERALL domain")
    print("=" * 70)
    domain_all, stats_all = compute_alpha_domain(df)
    save_domain_csv(domain_all, stats_all, "overall", OUT_DIR)
    all_models.append(("Overall", len(df), domain_all, stats_all))

    plot_single_domain(df, domain_all, stats_all,
                       f"Overall (n = {len(df):,})",
                       "01_overall.png", OUT_DIR)
    plot_kde_3sectors(df, "Overall: KDE at Goodwin Sectors (COLREGs)",
                      "01_overall_kde.png", OUT_DIR)

    # ==================================================================
    # 2. Per type+length group: domain + speed sub-groups
    # ==================================================================
    group_domains = {}  # for cross-group comparison

    for gi, gcfg in enumerate(TYPE_LENGTH_GROUPS, start=1):
        label = gcfg["label"]
        stype = gcfg["ship_type"]
        sub = filter_group(df, stype, gcfg["length_min"], gcfg["length_max"])

        print(f"\n{'='*70}")
        print(f"2.{gi}. {label}  (n = {len(sub):,}, ships = {sub['own_mmsi'].nunique():,})")
        print("=" * 70)

        if len(sub) < MIN_GROUP_RECORDS:
            print("  Too few records, skipping.")
            continue

        # --- Group domain ---
        domain_g, stats_g = compute_alpha_domain(sub)
        save_domain_csv(domain_g, stats_g, label, OUT_DIR)
        all_models.append((label, len(sub), domain_g, stats_g))
        group_domains[f"{label}\n(n={len(sub):,})"] = (domain_g, stats_g)

        for s, dname in [(0, "Bow"), (6, "Stbd"), (12, "Stern"), (18, "Port")]:
            rm = stats_g["r_min"][s]; db = stats_g["desired_boundary"][s]
            a95 = domain_g[0.95][s]
            print(f"  {dname:6s}: r_min={rm:.3f}, desired={db:.3f}, R(0.95)={a95:.3f}")

        prefix = f"{gi+1:02d}_{label}"
        plot_single_domain(sub, domain_g, stats_g,
                           f"{label} (n = {len(sub):,})",
                           f"{prefix}.png", OUT_DIR)
        plot_kde_3sectors(sub, f"{label}: KDE at Goodwin Sectors (COLREGs)",
                          f"{prefix}_kde.png", OUT_DIR)

        # --- Speed sub-groups ---
        speed_domains = {}
        for speed_cat in ["slow", "medium", "fast"]:
            sub_s = filter_speed(sub, speed_cat)
            if len(sub_s) < MIN_GROUP_RECORDS:
                print(f"  Speed {speed_cat}: too few ({len(sub_s)}), skipping")
                continue
            domain_s, stats_s = compute_alpha_domain(sub_s)
            save_domain_csv(domain_s, stats_s, f"{label}_{speed_cat}", OUT_DIR)
            all_models.append((f"{label} {speed_cat}", len(sub_s), domain_s, stats_s))

            lo, hi = SPEED_BINS[speed_cat]
            speed_domains[f"{speed_cat.title()} ({lo}-{hi} kn)\n(n={len(sub_s):,})"] = \
                (domain_s, stats_s)
            print(f"  Speed {speed_cat}: n={len(sub_s):,}, "
                  f"desired_mean={np.nanmean(stats_s['desired_boundary']):.3f}")

        if len(speed_domains) >= 2:
            plot_domain_comparison(speed_domains,
                                   f"{label}: Domain by Speed",
                                   f"{prefix}_by_speed.png", OUT_DIR)

    # ==================================================================
    # 3. Cross-group comparison: CARGO groups side by side
    # ==================================================================
    print(f"\n{'='*70}")
    print("3. Cross-group comparisons")
    print("=" * 70)

    cargo_groups = {k: v for k, v in group_domains.items() if "CARGO" in k}
    if len(cargo_groups) >= 2:
        plot_domain_comparison(cargo_groups, "CARGO Domain by Length",
                               "cross_cargo_by_length.png", OUT_DIR)

    tanker_groups = {k: v for k, v in group_domains.items() if "TANKER" in k}
    if len(tanker_groups) >= 2:
        plot_domain_comparison(tanker_groups, "TANKER Domain by Length",
                               "cross_tanker_by_length.png", OUT_DIR)

    if len(group_domains) >= 2:
        plot_domain_comparison(group_domains, "All Groups Comparison",
                               "cross_all_groups.png", OUT_DIR)

    # ==================================================================
    # 4. Summary table
    # ==================================================================
    print(f"\n{'='*70}")
    print("Summary Table")
    print("=" * 70)
    header = (f"  {'Group':>25s}  {'N':>7s}  {'r_min':>6s}  {'Desired':>7s}"
              f"  {'α=0.5':>7s}  {'α=0.75':>7s}  {'α=0.9':>7s}  {'α=0.95':>7s}")
    print(header)
    print("  " + "-" * (len(header) - 2))

    for label, n, domain, stats in all_models:
        print_summary_line(label, n, domain, stats)

    # ==================================================================
    print(f"\n{'='*70}")
    print(f"All outputs saved to: {OUT_DIR.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
