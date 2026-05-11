#!/usr/bin/env python3
"""
Step 04: Probabilistic Ship Domain (Alpha-Domain) Modeling.

Based on Zhang & Meng (2019):
  For each sector theta:
    1. Remove bottom 5% of distances (noise / abnormal data elimination)
    2. r_min(theta) = min of remaining distances (forbidden boundary)
    3. delta = CSSD - r_min  (shifted distances)
    4. KDE on delta values -> f(delta | theta)
    5. For confidence level alpha: find d_alpha where CDF(d_alpha) = alpha
    6. Domain boundary: R_alpha(theta) = r_min(theta) + d_alpha(theta)
    7. Desired boundary: r* = argmax[ f(r - r_min) / r ]

Data source: cssd_ps_open_sea.parquet (171,774 open-sea CSSD records,
             pre-filtered by >= 5 NM from land)

Stratification (groups with min sector count >= 350):
  - CARGO overall, x length (<100m, 100-200m), x speed (<10 kt, 10-15 kt)
  - TANKER overall, x length (100-200m), x speed (10-15 kt)

Outputs:
  - output/figures/04_*.png
  - output/domain_params/  (domain parameters as CSV)

Usage:
  python 04_alpha_domain.py
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.interpolate import CubicSpline
from pathlib import Path

from config import (
    FIGURES_DIR, OUTPUT_ROOT,
    NUM_SECTORS, SECTOR_ANGLE_DEG,
    STRICT_DISTANCE_NM,
)

# ── Global matplotlib style (journal-quality) ──
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Data source: open-sea CSSD records (pre-filtered by >= 5 NM from land)
CSSD_DATA_PATH = OUTPUT_ROOT / "cssd_ps_open_sea.parquet"

ALPHA_LEVELS = [0.50, 0.75, 0.90, 0.95]
# Muted, colorblind-friendly palette (ColorBrewer-inspired)
ALPHA_COLORS = {
    0.50: "#4575B4",  # steel blue
    0.75: "#74ADD1",  # light blue
    0.90: "#FDAE61",  # warm amber
    0.95: "#D73027",  # muted red
}
BOTTOM_PERCENTILE = 0.05  # Remove bottom 5% per sector (noise removal)
MIN_SECTOR_SAMPLES = 500  # Bootstrap-validated: r_min CV < 6% at n >= 500
DOMAIN_PARAMS_DIR = OUTPUT_ROOT / "domain_params"

# Sector center angles in degrees
SECTOR_CENTERS_DEG = np.array(
    [s * SECTOR_ANGLE_DEG + SECTOR_ANGLE_DEG / 2 for s in range(NUM_SECTORS)]
)


# ==============================================================================
# Core: Compute alpha-domain (notebook approach)
# ==============================================================================

def compute_alpha_domain(cssd_df, alpha_levels=ALPHA_LEVELS,
                         bottom_percentile=BOTTOM_PERCENTILE,
                         l_theta_limit=STRICT_DISTANCE_NM):
    """
    Compute alpha-domain model from CSSD data.

    Approach (matching notebook cell 31 + cell 38):
      1. Per sector: remove bottom `bottom_percentile` of distances (noise removal)
      2. r_min = min of remaining distances (forbidden boundary)
      3. delta = distance - r_min
      4. KDE on delta -> f(delta|theta)
      5. CDF inversion -> alpha boundaries
      6. Desired boundary: max of f(r - r_min) / r

    Returns:
        domain: {alpha: np.array of R values, shape (NUM_SECTORS,)}
        stats:  dict with r_min, n_samples, n_after_filter, desired_boundary
    """
    r_min = np.full(NUM_SECTORS, np.nan)
    n_samples = np.zeros(NUM_SECTORS, dtype=int)
    n_after_filter = np.zeros(NUM_SECTORS, dtype=int)
    domain = {a: np.full(NUM_SECTORS, np.nan) for a in alpha_levels}
    desired = np.full(NUM_SECTORS, np.nan)

    for s in range(NUM_SECTORS):
        dists = cssd_df[cssd_df["sector_id"] == s]["distance"].values
        n_samples[s] = len(dists)

        if len(dists) < MIN_SECTOR_SAMPLES:
            continue

        # ----------------------------------------------------------
        # Step 1: Remove bottom percentile (noise removal)
        #   Same as notebook cell 31: sort distances, find critical
        #   index at ceil(n * percentile), remove all below that value
        # ----------------------------------------------------------
        dists_sorted = np.sort(dists)
        critical_idx = int(np.ceil(len(dists) * bottom_percentile))
        if critical_idx >= len(dists):
            critical_idx = len(dists) - 1
        critical_distance = dists_sorted[critical_idx]
        dists_filtered = dists[dists >= critical_distance]
        n_after_filter[s] = len(dists_filtered)

        if len(dists_filtered) < MIN_SECTOR_SAMPLES:
            continue

        # ----------------------------------------------------------
        # Step 2: r_min = min of filtered data (forbidden boundary)
        #   Notebook uses np.min() after removing bottom 5%
        # ----------------------------------------------------------
        rm = np.min(dists_filtered)
        r_min[s] = rm

        # ----------------------------------------------------------
        # Step 3: delta = distance - r_min
        # ----------------------------------------------------------
        delta = dists_filtered - rm
        delta = delta[delta >= 0]
        if len(delta) < MIN_SECTOR_SAMPLES:
            continue

        # ----------------------------------------------------------
        # Step 4: KDE on delta
        # ----------------------------------------------------------
        if np.std(delta) < 1e-5:
            continue
        try:
            kde = gaussian_kde(delta, bw_method="scott")
        except Exception:
            continue

        # ----------------------------------------------------------
        # Step 5: CDF inversion for alpha boundaries
        # ----------------------------------------------------------
        x_max = max(np.percentile(delta, 99.5) * 1.5, 0.1)
        x_grid = np.linspace(0, x_max, 2000)
        pdf = kde(x_grid)
        dx = x_grid[1] - x_grid[0]
        cdf = np.cumsum(pdf) * dx
        if cdf[-1] > 0:
            cdf /= cdf[-1]

        for alpha in alpha_levels:
            idx = np.searchsorted(cdf, alpha)
            d_alpha = x_grid[min(idx, len(x_grid) - 1)]
            domain[alpha][s] = rm + d_alpha

        # ----------------------------------------------------------
        # Step 6: Desired boundary (r*)
        #   From Zhang & Meng (2019) eq. (5):
        #     rho(r) = f_delta(r - r_min) / r
        #   Desired boundary = r where rho(r) is maximized
        #   = distance where ship density (per unit arc length) peaks
        # ----------------------------------------------------------
        r_space = np.linspace(rm + 1e-6, l_theta_limit, 500)
        density_proxy = kde(r_space - rm) / r_space
        r_star = r_space[np.argmax(density_proxy)]
        desired[s] = r_star

    # ----------------------------------------------------------
    # Note: No circular smoothing applied here.
    # Per-sector values are kept independent; CubicSpline
    # interpolation in smooth_domain_boundary() provides
    # sufficient smoothing for visualization, while preserving
    # accurate per-sector values for area computation.
    # ----------------------------------------------------------

    stats = {
        "r_min": r_min,
        "n_samples": n_samples,
        "n_after_filter": n_after_filter,
        "desired_boundary": desired,
    }
    return domain, stats


# ==============================================================================
# Smoothing for visualization
# ==============================================================================

def smooth_domain_boundary(values, num_points=360):
    """Smooth domain boundary using cubic spline (wrapping around 360 degrees)."""
    valid = ~np.isnan(values)
    if valid.sum() < 4:
        return None, None

    angles = SECTOR_CENTERS_DEG[valid]
    vals = values[valid]

    # Wrap for periodic interpolation
    wrapped_a = np.concatenate([angles - 360, angles, angles + 360])
    wrapped_v = np.concatenate([vals, vals, vals])

    cs = CubicSpline(wrapped_a, wrapped_v)
    fine_a = np.linspace(0, 360, num_points, endpoint=False)
    fine_v = np.maximum(cs(fine_a), 0)

    return np.radians(fine_a), fine_v


# ==============================================================================
# Plotting functions
# ==============================================================================

from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch

# Ship-shaped marker vertices (pointing up = bow at 0°/North)
# Simple hull outline: pointed bow, parallel sides, rounded stern
_SHIP_VERTS = [
    (0.0,  0.50),   # bow tip
    (0.15, 0.20),   # starboard bow
    (0.15, -0.30),  # starboard quarter
    (0.10, -0.45),  # starboard stern
    (-0.10, -0.45), # port stern
    (-0.15, -0.30), # port quarter
    (-0.15, 0.20),  # port bow
    (0.0,  0.50),   # close
]
_SHIP_CODES = [MplPath.MOVETO] + [MplPath.LINETO] * 6 + [MplPath.CLOSEPOLY]
_SHIP_PATH = MplPath(_SHIP_VERTS, _SHIP_CODES)


def _draw_ship_marker(ax, color="#1A237E", size=0.06):
    """Draw a ship-shaped marker at the origin of a polar axis."""
    from matplotlib.transforms import Affine2D
    # In polar coordinates, (theta=0, r=0) is the center.
    # We draw a small patch near the center using axes fraction coordinates.
    # Convert to axes coordinates for placement at center
    ship_marker = MplPath(_SHIP_VERTS, _SHIP_CODES)
    patch = PathPatch(
        ship_marker.transformed(Affine2D().scale(size).translate(0.5, 0.5)),
        facecolor=color, edgecolor="black", linewidth=0.8,
        transform=ax.transAxes, zorder=10,
    )
    ax.add_patch(patch)


# Cardinal direction labels for polar plots
_CARDINAL_LABELS = {
    0: "Bow",
    np.pi / 2: "Starboard",
    np.pi: "Stern",
    3 * np.pi / 2: "Port",
}

# α-contour line styles (vary both color and dash for print / colorblind)
_ALPHA_LINESTYLES = {
    0.50: "-",
    0.75: (0, (5, 2)),        # dashed
    0.90: (0, (5, 1, 1, 1)),  # dash-dot
    0.95: (0, (1, 1)),        # dotted
}


def _style_polar_axis(ax, max_r):
    """Apply consistent journal styling to a polar axis."""
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    # Radial ticks at 0.5 NM intervals
    r_ticks = np.arange(0.5, max_r + 0.01, 0.5)
    ax.set_yticks(r_ticks)
    ax.set_yticklabels([f"{v:.1f}" for v in r_ticks], fontsize=8, color="#555")
    ax.set_ylim(0, max_r)
    ax.set_rlabel_position(45)

    # Subtle grid
    ax.grid(True, linewidth=0.4, alpha=0.4, color="#999")
    ax.spines["polar"].set_linewidth(0.5)

    # Degree labels
    ax.set_thetagrids(
        np.arange(0, 360, 45),
        labels=["0°", "45°", "90°", "135°", "180°", "225°", "270°", "315°"],
        fontsize=8, color="#777",
    )


def plot_alpha_domain(domain, stats, title, ax=None, show_r_min=True,
                      show_desired=True, max_r=None):
    """Plot alpha-domain as polar plot with journal-quality styling."""
    if ax is None:
        fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(5, 5))

    # ── α-contour boundaries ──
    for alpha in sorted(domain.keys()):
        values = domain[alpha]
        color = ALPHA_COLORS.get(alpha, "gray")
        ls = _ALPHA_LINESTYLES.get(alpha, "-")
        theta, r = smooth_domain_boundary(values)
        if theta is None:
            continue
        theta_c = np.append(theta, theta[0])
        r_c = np.append(r, r[0])
        ax.plot(theta_c, r_c, color=color, linewidth=1.8, linestyle=ls,
                label=f"α = {alpha:.2f}")
        ax.fill(theta_c, r_c, color=color, alpha=0.04)

    # ── Forbidden boundary (red solid) ──
    if show_r_min and stats is not None:
        theta_rm, r_rm = smooth_domain_boundary(stats["r_min"])
        if theta_rm is not None:
            theta_rm_c = np.append(theta_rm, theta_rm[0])
            r_rm_c = np.append(r_rm, r_rm[0])
            ax.plot(theta_rm_c, r_rm_c, color="#C62828", linewidth=2.0,
                    linestyle="-", label="Forbidden boundary")

    # ── Desired boundary (black dashed) ──
    if show_desired and stats is not None and "desired_boundary" in stats:
        theta_d, r_d = smooth_domain_boundary(stats["desired_boundary"])
        if theta_d is not None:
            theta_d_c = np.append(theta_d, theta_d[0])
            r_d_c = np.append(r_d, r_d[0])
            ax.plot(theta_d_c, r_d_c, color="#222", linewidth=1.6,
                    linestyle="--", label="Desired boundary")

    # ── Own ship marker ──
    _draw_ship_marker(ax)

    # ── Axis styling ──
    if max_r is None:
        max_r = 2.2
    _style_polar_axis(ax, max_r)
    ax.set_title(title, fontsize=11, pad=25, fontweight="bold")

    return ax


def plot_domain_comparison(domains_dict, suptitle, filename, max_r=None):
    """Plot multiple domains side by side (journal-quality)."""
    n = len(domains_dict)
    fig, axes = plt.subplots(1, n, subplot_kw={"projection": "polar"},
                             figsize=(4.5 * n, 5))
    if n == 1:
        axes = [axes]

    # Determine global max_r
    if max_r is None:
        max_r = 0
        for domain, _ in domains_dict.values():
            for alpha, vals in domain.items():
                v = vals[~np.isnan(vals)]
                if len(v) > 0:
                    max_r = max(max_r, np.nanmax(v))
        max_r = min(max_r * 1.1, 2.5)
        # Round up to nearest 0.5
        max_r = np.ceil(max_r * 2) / 2

    for ax, (label, (domain, stats)) in zip(axes, domains_dict.items()):
        plot_alpha_domain(domain, stats, label, ax=ax, max_r=max_r)

    # Shared legend below all subplots
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=min(len(handles), 4), fontsize=9,
               bbox_to_anchor=(0.5, -0.06),
               frameon=True, fancybox=False, edgecolor="#ccc")

    fig.suptitle(suptitle, fontsize=12, y=1.02, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.98])
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"  Saved: {filename}")


def plot_kde_examples(cssd_df, title_prefix, filename):
    """Plot KDE distributions for selected sectors (bow, starboard, stern, port)."""
    key_sectors = {
        "Bow (0°)": 0,
        "Starboard (90°)": 6,
        "Stern (180°)": 12,
        "Port (270°)": 18,
    }
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    for ax, (name, sector_id) in zip(axes, key_sectors.items()):
        dists = cssd_df[cssd_df["sector_id"] == sector_id]["distance"].values
        if len(dists) < MIN_SECTOR_SAMPLES:
            ax.set_title(f"{name}\n(n={len(dists)}, too few)")
            continue

        # Apply same bottom percentile filtering as compute_alpha_domain
        dists_sorted = np.sort(dists)
        critical_idx = int(np.ceil(len(dists) * BOTTOM_PERCENTILE))
        if critical_idx >= len(dists):
            critical_idx = len(dists) - 1
        critical_distance = dists_sorted[critical_idx]
        dists_filtered = dists[dists >= critical_distance]

        r_min = np.min(dists_filtered)
        delta = dists_filtered - r_min
        delta = delta[delta >= 0]

        if len(delta) < MIN_SECTOR_SAMPLES or np.std(delta) < 1e-5:
            ax.set_title(f"{name}\n(too few delta)")
            continue

        kde = gaussian_kde(delta, bw_method="scott")
        x = np.linspace(0, np.percentile(delta, 99) * 1.3, 500)
        ax.plot(x, kde(x), color="steelblue", linewidth=2)
        ax.fill_between(x, kde(x), alpha=0.2, color="steelblue")
        ax.hist(delta, bins=30, density=True, alpha=0.3, color="gray", edgecolor="white")

        # Mark alpha quantiles
        pdf = kde(x)
        dx = x[1] - x[0]
        cdf = np.cumsum(pdf) * dx
        if cdf[-1] > 0:
            cdf /= cdf[-1]
        for alpha, color in ALPHA_COLORS.items():
            idx = np.searchsorted(cdf, alpha)
            if idx < len(x):
                ax.axvline(x[idx], color=color, linestyle="--",
                           label=f"α={alpha:.2f}: {r_min + x[idx]:.3f}", linewidth=1.5)

        ax.set_xlabel("δ = CSSD - r_min (NM)")
        ax.set_ylabel("Density")
        ax.set_title(f"{name}\nn={len(dists)}, r_min={r_min:.3f} NM", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle(f"{title_prefix}: KDE of δ at key sectors", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {filename}")


def plot_scatter_with_domain(cssd_df, domain, stats, title, filename):
    """Overlay domain boundary on CSSD scatter plot."""
    fig, ax = plt.subplots(figsize=(9, 9))

    r = cssd_df["distance"].values
    theta = np.radians(cssd_df["relative_bearing"].values)
    x = r * np.sin(theta)
    y = r * np.cos(theta)
    ax.scatter(x, y, s=3, alpha=0.3, c="steelblue", rasterized=True)
    ax.scatter(0, 0, marker="*", s=200, c="red", zorder=5, label="Own ship")

    # Draw domain boundaries
    for alpha in sorted(domain.keys()):
        values = domain[alpha]
        color = ALPHA_COLORS.get(alpha, "gray")
        theta_s, r_s = smooth_domain_boundary(values)
        if theta_s is None:
            continue
        dx = r_s * np.sin(theta_s)
        dy = r_s * np.cos(theta_s)
        dx = np.append(dx, dx[0])
        dy = np.append(dy, dy[0])
        ax.plot(dx, dy, color=color, linewidth=2.5, label=f"α = {alpha:.2f}",
                zorder=4)

    # Draw desired boundary
    if "desired_boundary" in stats:
        theta_d, r_d = smooth_domain_boundary(stats["desired_boundary"])
        if theta_d is not None:
            dx_d = r_d * np.sin(theta_d)
            dy_d = r_d * np.cos(theta_d)
            dx_d = np.append(dx_d, dx_d[0])
            dy_d = np.append(dy_d, dy_d[0])
            ax.plot(dx_d, dy_d, color="black", linewidth=2, label="Desired boundary",
                    zorder=4)

    for radius in [0.5, 1.0, 1.5, 2.0]:
        circle = plt.Circle((0, 0), radius, fill=False, linestyle="--",
                             color="gray", alpha=0.2, linewidth=0.8)
        ax.add_patch(circle)
    ax.axhline(0, color="gray", alpha=0.2, linewidth=0.5)
    ax.axvline(0, color="gray", alpha=0.2, linewidth=0.5)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Starboard / Port (NM)")
    ax.set_ylabel("Bow / Stern (NM)")
    ax.set_title(title, fontsize=13)
    ax.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)
    print(f"  Saved: {filename}")


def save_domain_params(domain, stats, label):
    """Save domain parameters as CSV."""
    DOMAIN_PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in range(NUM_SECTORS):
        row = {
            "sector_id": s,
            "bearing_center": SECTOR_CENTERS_DEG[s],
            "n_samples": stats["n_samples"][s],
            "n_after_filter": stats["n_after_filter"][s],
            "r_min": stats["r_min"][s],
            "desired_boundary": stats["desired_boundary"][s],
        }
        for alpha in ALPHA_LEVELS:
            row[f"R_alpha_{alpha:.2f}"] = domain[alpha][s]
        rows.append(row)
    df = pd.DataFrame(rows)
    fname = f"domain_{label}.csv"
    df.to_csv(DOMAIN_PARAMS_DIR / fname, index=False, float_format="%.4f")
    return df


def print_domain_summary(domain, stats, label=""):
    """Print domain boundary summary for key directions."""
    if label:
        print(f"  [{label}]")

    # Print desired boundary
    db = stats["desired_boundary"]
    valid_db = db[~np.isnan(db)]
    if len(valid_db) > 0:
        print(f"  Desired boundary: mean={valid_db.mean():.3f}, "
              f"bow={db[0]:.3f}, stern={db[12]:.3f}, "
              f"starboard={db[6]:.3f}, port={db[18]:.3f} NM")

    # Print alpha boundaries
    for alpha in ALPHA_LEVELS:
        vals = domain[alpha]
        valid = vals[~np.isnan(vals)]
        if len(valid) > 0:
            print(f"  α={alpha:.2f}: mean R={valid.mean():.3f}, "
                  f"bow={vals[0]:.3f}, stern={vals[12]:.3f}, "
                  f"starboard={vals[6]:.3f}, port={vals[18]:.3f} NM")


# ==============================================================================
# Data filtering helpers
# ==============================================================================

def check_sector_threshold(df, threshold=MIN_SECTOR_SAMPLES):
    """
    Check if ALL 24 sectors have at least `threshold` records.
    Returns (passes: bool, min_count: int).
    """
    counts = df.groupby("sector_id").size()
    all_sectors = set(range(NUM_SECTORS))
    missing = all_sectors - set(counts.index)
    if missing:
        return False, 0
    min_count = counts.min()
    return min_count >= threshold, int(min_count)


def filter_by_type_and_length(df, ship_type, length_min, length_max):
    """Filter CSSD data by ship type and length range (upper bound exclusive)."""
    mask = (df["own_ship_type"] == ship_type) & \
           (df["own_ship_length"] >= length_min) & \
           (df["own_ship_length"] < length_max)
    return df[mask].copy()


def filter_by_type_and_speed(df, ship_type, speed_min, speed_max):
    """Filter CSSD data by ship type and speed range (upper bound exclusive)."""
    mask = (df["own_ship_type"] == ship_type) & \
           (df["own_speed"] >= speed_min) & \
           (df["own_speed"] < speed_max)
    return df[mask].copy()


# ==============================================================================
# Main
# ==============================================================================

def compute_and_check(df, label):
    """
    Check sector threshold, compute domain if passed.
    Returns (domain, stats) or None if threshold not met.
    """
    passes, min_count = check_sector_threshold(df)
    if not passes:
        print(f"  {label}: SKIP (min sector = {min_count} < {MIN_SECTOR_SAMPLES})")
        return None
    domain, stats = compute_alpha_domain(df)
    print(f"  {label}: {len(df):,} records, min sector = {min_count}")
    return domain, stats


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DOMAIN_PARAMS_DIR.mkdir(parents=True, exist_ok=True)

    # ==============================================================
    # Load open-sea CSSD data (pre-filtered by >= 5 NM from land)
    # ==============================================================
    if not CSSD_DATA_PATH.exists():
        print(f"ERROR: {CSSD_DATA_PATH} not found.")
        print("Run 03_load_and_filter.py first.")
        sys.exit(1)

    df = pd.read_parquet(CSSD_DATA_PATH)
    print(f"Loaded {len(df):,} open-sea CSSD records from {CSSD_DATA_PATH.name}")
    print(f"  Ship types: {df['own_ship_type'].value_counts().to_dict()}")

    # ==============================================================
    # 0. Domain for ALL vessels combined (method showcase)
    # ==============================================================
    print(f"\n{'='*60}")
    print("0. Computing domain for ALL vessels combined...")
    print(f"{'='*60}")

    result_all = compute_and_check(df, "ALL")
    if result_all:
        domain_all, stats_all = result_all
        save_domain_params(domain_all, stats_all, "type_ALL")
        print_domain_summary(domain_all, stats_all, "ALL")

    # ==============================================================
    # 1. Domain by ship type (CARGO vs TANKER)
    # ==============================================================
    print(f"\n{'='*60}")
    print("1. Computing domains by SHIP TYPE...")
    print(f"{'='*60}")

    type_domains = {}
    for ship_type in ["CARGO", "TANKER"]:
        sub = df[df["own_ship_type"] == ship_type]
        result = compute_and_check(sub, ship_type)
        if result:
            domain, stats = result
            type_domains[f"{ship_type}\n(n={len(sub):,})"] = (domain, stats)
            save_domain_params(domain, stats, f"type_{ship_type}")
            print_domain_summary(domain, stats, ship_type)

    if type_domains:
        plot_domain_comparison(type_domains,
                               "Ship Domain by Ship Type",
                               "04_domain_by_type.png")

    # Also generate individual polar + scatter + KDE for each type
    for ship_type in ["CARGO", "TANKER"]:
        label = f"{ship_type}\n(n={len(df[df['own_ship_type'] == ship_type]):,})"
        if label in type_domains:
            domain, stats = type_domains[label]
            sub = df[df["own_ship_type"] == ship_type]
            plot_kde_examples(sub, ship_type,
                              f"04_kde_{ship_type.lower()}.png")

    # ==============================================================
    # 2. CARGO x length
    # ==============================================================
    print(f"\n{'='*60}")
    print("2. Computing CARGO domains by LENGTH...")
    print(f"{'='*60}")

    LENGTH_BINS = [
        ("<100m",    0,   100),
        ("100\u2013200m", 100, 200),
        (">200m",    200, 500),
    ]

    cargo_len_domains = {}
    for label, lo, hi in LENGTH_BINS:
        sub = filter_by_type_and_length(df, "CARGO", lo, hi)
        result = compute_and_check(sub, f"CARGO {label}")
        if result:
            domain, stats = result
            display = f"CARGO {label}\n(n={len(sub):,})"
            cargo_len_domains[display] = (domain, stats)
            save_domain_params(domain, stats, f"cargo_len_{lo}_{hi}")

    if cargo_len_domains:
        plot_domain_comparison(cargo_len_domains,
                               "CARGO Ship Domain by Length",
                               "04_domain_cargo_by_length.png")

    # ==============================================================
    # 3. CARGO x speed
    # ==============================================================
    print(f"\n{'='*60}")
    print("3. Computing CARGO domains by SPEED...")
    print(f"{'='*60}")

    SPEED_BINS = [
        ("<10 kt",    0,  10),
        ("10\u201315 kt", 10, 15),
        ("\u226515 kt",   15, 50),
    ]

    cargo_spd_domains = {}
    for label, lo, hi in SPEED_BINS:
        sub = filter_by_type_and_speed(df, "CARGO", lo, hi)
        result = compute_and_check(sub, f"CARGO {label}")
        if result:
            domain, stats = result
            display = f"CARGO {label}\n(n={len(sub):,})"
            cargo_spd_domains[display] = (domain, stats)
            save_domain_params(domain, stats, f"cargo_spd_{lo}_{hi}")

    if cargo_spd_domains:
        plot_domain_comparison(cargo_spd_domains,
                               "CARGO Ship Domain by Speed",
                               "04_domain_cargo_by_speed.png")

    # ==============================================================
    # 4. TANKER x length
    # ==============================================================
    print(f"\n{'='*60}")
    print("4. Computing TANKER domains by LENGTH...")
    print(f"{'='*60}")

    tanker_len_domains = {}
    for label, lo, hi in LENGTH_BINS:
        sub = filter_by_type_and_length(df, "TANKER", lo, hi)
        result = compute_and_check(sub, f"TANKER {label}")
        if result:
            domain, stats = result
            display = f"TANKER {label}\n(n={len(sub):,})"
            tanker_len_domains[display] = (domain, stats)
            save_domain_params(domain, stats, f"tanker_len_{lo}_{hi}")

    if tanker_len_domains:
        plot_domain_comparison(tanker_len_domains,
                               "TANKER Ship Domain by Length",
                               "04_domain_tanker_by_length.png")

    # ==============================================================
    # 5. TANKER x speed
    # ==============================================================
    print(f"\n{'='*60}")
    print("5. Computing TANKER domains by SPEED...")
    print(f"{'='*60}")

    tanker_spd_domains = {}
    for label, lo, hi in SPEED_BINS:
        sub = filter_by_type_and_speed(df, "TANKER", lo, hi)
        result = compute_and_check(sub, f"TANKER {label}")
        if result:
            domain, stats = result
            display = f"TANKER {label}\n(n={len(sub):,})"
            tanker_spd_domains[display] = (domain, stats)
            save_domain_params(domain, stats, f"tanker_spd_{lo}_{hi}")

    if tanker_spd_domains:
        plot_domain_comparison(tanker_spd_domains,
                               "TANKER Ship Domain by Speed",
                               "04_domain_tanker_by_speed.png")

    # ==============================================================
    # 6. Controlled comparison: isolate length vs speed effects
    #    (exploratory, threshold lowered to 100 for cross-groups)
    # ==============================================================
    print(f"\n{'='*60}")
    print("6. Controlled comparisons (CARGO, n_min=100)")
    print(f"   Isolating length effect and speed effect separately")
    print(f"{'='*60}")

    CROSS_GROUPS = [
        ("<100m, <10 kt",            0, 100,  0, 10),
        ("<100m, 10\u201315 kt",          0, 100, 10, 15),
        ("100\u2013200m, <10 kt",        100, 200,  0, 10),
        ("100\u2013200m, 10\u201315 kt",  100, 200, 10, 15),
    ]

    cross_results = {}  # key -> (domain, stats, n)
    for label, l_lo, l_hi, s_lo, s_hi in CROSS_GROUPS:
        sub = df[
            (df["own_ship_type"] == "CARGO") &
            (df["own_ship_length"] >= l_lo) & (df["own_ship_length"] < l_hi) &
            (df["own_speed"] >= s_lo) & (df["own_speed"] < s_hi)
        ]
        passes, min_count = check_sector_threshold(sub, threshold=100)
        if not passes:
            print(f"  CARGO {label}: SKIP (min sector = {min_count} < 100)")
            continue
        domain, stats = compute_alpha_domain(sub)
        print(f"  CARGO {label}: {len(sub):,} records, min sector = {min_count}")
        cross_results[label] = (domain, stats, len(sub))
        save_domain_params(domain, stats,
                           f"cargo_ctrl_l{l_lo}_{l_hi}_s{s_lo}_{s_hi}")

    # ── Plot A: Isolate LENGTH effect (control speed) ──
    # Compare <100m vs 100-200m at fixed speed
    for spd_label, spd_suffix in [("<10 kt", "<10 kt"),
                                   ("10\u201315 kt", "10\u201315 kt")]:
        a_key = f"<100m, {spd_suffix}"
        b_key = f"100\u2013200m, {spd_suffix}"
        if a_key in cross_results and b_key in cross_results:
            d_a, s_a, n_a = cross_results[a_key]
            d_b, s_b, n_b = cross_results[b_key]
            domains_dict = {
                f"CARGO <100m\n({spd_label}, n={n_a:,})": (d_a, s_a),
                f"CARGO 100\u2013200m\n({spd_label}, n={n_b:,})": (d_b, s_b),
            }
            fname = f"04_domain_cargo_length_effect_at_{spd_label.replace(' ', '').replace('\u2013', '-')}.png"
            plot_domain_comparison(domains_dict,
                                   f"Length Effect (speed controlled at {spd_label})",
                                   fname)

    # ── Plot B: Isolate SPEED effect (control length) ──
    # Compare <10 kt vs 10-15 kt at fixed length
    for len_label, len_suffix in [("<100m", "<100m"),
                                   ("100\u2013200m", "100\u2013200m")]:
        a_key = f"{len_suffix}, <10 kt"
        b_key = f"{len_suffix}, 10\u201315 kt"
        if a_key in cross_results and b_key in cross_results:
            d_a, s_a, n_a = cross_results[a_key]
            d_b, s_b, n_b = cross_results[b_key]
            domains_dict = {
                f"CARGO <10 kt\n({len_label}, n={n_a:,})": (d_a, s_a),
                f"CARGO 10\u201315 kt\n({len_label}, n={n_b:,})": (d_b, s_b),
            }
            fname = f"04_domain_cargo_speed_effect_at_{len_label.replace(' ', '').replace('\u2013', '-')}.png"
            plot_domain_comparison(domains_dict,
                                   f"Speed Effect (length controlled at {len_label})",
                                   fname)

    # ==============================================================
    # 7. Summary statistics table
    # ==============================================================
    print(f"\n{'='*60}")
    print("7. Domain statistics summary")
    print(f"{'='*60}")

    all_results = []
    for label_dict in [type_domains, cargo_len_domains, cargo_spd_domains,
                       tanker_len_domains, tanker_spd_domains]:
        for label, (d, s) in label_dict.items():
            name = label.replace("\n", " ")
            all_results.append((name, d, s))
    # Add cross-group results
    for label, (d, s, n) in cross_results.items():
        all_results.append((f"CARGO {label} (n={n:,})", d, s))

    # Header
    print(f"\n{'Model':>30s}  {'r_min':>6s}  {'Desired':>7s}  ", end="")
    for a in ALPHA_LEVELS:
        print(f"{'α='+str(a):>8s}  ", end="")
    print()
    print("-" * 90)

    for name, domain, stats in all_results:
        rm = stats["r_min"]
        valid_rm = rm[~np.isnan(rm)]
        db = stats["desired_boundary"]
        valid_db = db[~np.isnan(db)]

        rm_str = f"{valid_rm.mean():.3f}" if len(valid_rm) > 0 else "N/A"
        db_str = f"{valid_db.mean():.3f}" if len(valid_db) > 0 else "N/A"

        print(f"{name:>30s}  {rm_str:>6s}  {db_str:>7s}  ", end="")
        for alpha in ALPHA_LEVELS:
            vals = domain[alpha]
            valid = vals[~np.isnan(vals)]
            if len(valid) > 0:
                print(f"{valid.mean():>7.3f}   ", end="")
            else:
                print(f"{'N/A':>7s}   ", end="")
        print()

    # ==============================================================
    # Done
    # ==============================================================
    print(f"\n{'='*60}")
    print("Step 04 complete!")
    print(f"  MIN_SECTOR_SAMPLES = {MIN_SECTOR_SAMPLES}")
    print(f"  Domain parameters: {DOMAIN_PARAMS_DIR}")
    print(f"  Figures: {FIGURES_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
