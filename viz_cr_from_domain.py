#!/usr/bin/env python3
"""
Visualize the connection from probabilistic ship domain to collision risk (CR).

Generates three figures:
  1. CDF curve for a selected sector with α levels and CR values annotated
  2. Polar heatmap showing CR values at different distances and directions
  3. Case study: a real encounter with CR value calculation

CR definition:  CR(θ, d) = 1 - F_θ(d)
  where F_θ(d) is the CDF of CSSD distances in sector θ.
  This means CR = probability that a random ship would be CLOSER than d.

Usage:
  python viz_cr_from_domain.py
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from scipy.stats import gaussian_kde
from scipy.interpolate import CubicSpline
from pathlib import Path

# ---------------------------------------------------------------------------
# Global font: Liberation Sans (metrically identical to Arial)
# If Arial is available, it will be used; otherwise Liberation Sans.
# ---------------------------------------------------------------------------
_FONT_FAMILY = "Liberation Sans"
try:
    import matplotlib.font_manager as _fm
    _available = {f.name for f in _fm.fontManager.ttflist}
    if "Arial" in _available:
        _FONT_FAMILY = "Arial"
except Exception:
    pass

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [_FONT_FAMILY, "Arial", "Helvetica", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

from config import (
    CSSD_OUTPUT_DIR, FIGURES_DIR, OUTPUT_ROOT,
    NUM_SECTORS, SECTOR_ANGLE_DEG, OPEN_SEA_REGIONS,
    STRICT_DISTANCE_NM,
)

ALPHA_LEVELS = [0.50, 0.75, 0.90, 0.95]
ALPHA_COLORS = {0.50: "#2196F3", 0.75: "#4CAF50", 0.90: "#FF9800", 0.95: "#F44336"}
BOTTOM_PERCENTILE = 0.05
MIN_SECTOR_SAMPLES = 15
SECTOR_SMOOTH_WINDOW = 3

SECTOR_CENTERS_DEG = np.array(
    [s * SECTOR_ANGLE_DEG + SECTOR_ANGLE_DEG / 2 for s in range(NUM_SECTORS)]
)

PYTHON = "/home/jiujiu/ship_domain/ship_domain_venv/bin/python3"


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


def load_open_sea_data():
    """Load CSSD data and filter to open sea regions."""
    df = pd.read_parquet(CSSD_OUTPUT_DIR / "cssd_categorized.parquet")
    mask = pd.Series(False, index=df.index)
    for name, bounds in OPEN_SEA_REGIONS.items():
        m = ((df["own_lon"] >= bounds["lon_min"]) & (df["own_lon"] <= bounds["lon_max"]) &
             (df["own_lat"] >= bounds["lat_min"]) & (df["own_lat"] <= bounds["lat_max"]))
        mask |= m
    df = df[mask].reset_index(drop=True)
    print(f"Open sea data: {len(df)} records")
    return df


def build_sector_kdes(df):
    """Build KDE and CDF for each sector. Returns dict of {sector_id: (kde, r_min, x_grid, cdf)}."""
    sector_models = {}
    for s in range(NUM_SECTORS):
        dists = df[df["sector_id"] == s]["distance"].values
        if len(dists) < MIN_SECTOR_SAMPLES:
            continue

        dists_sorted = np.sort(dists)
        critical_idx = int(np.ceil(len(dists) * BOTTOM_PERCENTILE))
        if critical_idx >= len(dists):
            critical_idx = len(dists) - 1
        critical_distance = dists_sorted[critical_idx]
        dists_filtered = dists[dists >= critical_distance]

        if len(dists_filtered) < MIN_SECTOR_SAMPLES:
            continue

        rm = np.min(dists_filtered)
        delta = dists_filtered - rm
        delta = delta[delta >= 0]

        if len(delta) < MIN_SECTOR_SAMPLES or np.std(delta) < 1e-5:
            continue

        kde = gaussian_kde(delta, bw_method="scott")
        x_max = max(np.percentile(delta, 99.5) * 1.5, 0.1)
        x_grid = np.linspace(0, x_max, 2000)
        pdf = kde(x_grid)
        dx = x_grid[1] - x_grid[0]
        cdf = np.cumsum(pdf) * dx
        if cdf[-1] > 0:
            cdf /= cdf[-1]

        sector_models[s] = {
            "kde": kde,
            "r_min": rm,
            "x_grid": x_grid,       # delta grid
            "cdf": cdf,
            "n_samples": len(dists),
            "dists_filtered": dists_filtered,
            "delta": delta,
        }

    return sector_models


def get_cr(sector_models, sector_id, distance):
    """
    Compute CR(θ, d) = 1 - F_θ(d).
    F_θ(d) is the CDF of distances in sector θ.
    """
    if sector_id not in sector_models:
        return np.nan
    model = sector_models[sector_id]
    rm = model["r_min"]
    if distance < rm:
        return 1.0  # Inside forbidden boundary
    delta = distance - rm
    # Interpolate CDF
    cdf_val = np.interp(delta, model["x_grid"], model["cdf"])
    return 1.0 - cdf_val


def get_cr_array(sector_models, sector_id, distances):
    """Vectorized CR computation for an array of distances."""
    if sector_id not in sector_models:
        return np.full(len(distances), np.nan)
    model = sector_models[sector_id]
    rm = model["r_min"]
    cr = np.ones(len(distances))
    mask = distances >= rm
    delta = distances[mask] - rm
    cdf_vals = np.interp(delta, model["x_grid"], model["cdf"])
    cr[mask] = 1.0 - cdf_vals
    return cr


# ==============================================================================
# Figure 1: CDF curve for a selected sector with α and CR annotations
# ==============================================================================

def plot_sector_cdf_with_cr(sector_models, df, sector_id=0, sector_name="Bow (0°)"):
    """
    Plot CDF curve for one sector, annotating α levels and corresponding CR values.
    Left panel: PDF with α quantiles; Right panel: CDF with CR = 1-F annotations.
    """
    model = sector_models[sector_id]
    rm = model["r_min"]
    x_grid = model["x_grid"]
    cdf = model["cdf"]
    kde = model["kde"]
    delta = model["delta"]

    # Convert delta grid to actual distance
    d_grid = x_grid + rm

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # ---- Left: PDF ----
    pdf = kde(x_grid)
    ax1.plot(d_grid, pdf, color="steelblue", linewidth=2.5, label="KDE density f(δ|θ)")
    ax1.fill_between(d_grid, pdf, alpha=0.15, color="steelblue")
    ax1.hist(delta + rm, bins=40, density=True, alpha=0.25, color="gray",
             edgecolor="white", label="Histogram")

    # Mark alpha quantiles
    for alpha in ALPHA_LEVELS:
        idx = np.searchsorted(cdf, alpha)
        if idx < len(x_grid):
            d_alpha = d_grid[idx]
            ax1.axvline(d_alpha, color=ALPHA_COLORS[alpha], linestyle="--", linewidth=2,
                        label=f"α={alpha:.2f} → r={d_alpha:.3f} NM")
            # Shade the area below alpha
            mask = d_grid <= d_alpha
            ax1.fill_between(d_grid[mask], pdf[mask], alpha=0.05,
                             color=ALPHA_COLORS[alpha])

    ax1.axvline(rm, color="black", linestyle=":", linewidth=1.5,
                label=f"r_min = {rm:.3f} NM")
    ax1.set_xlabel("Distance (NM)", fontsize=12)
    ax1.set_ylabel("Probability Density", fontsize=12)
    ax1.set_title(f"{sector_name} — PDF of CSSD distances\n(n={model['n_samples']})",
                  fontsize=13)
    ax1.legend(fontsize=9, loc="upper right")
    ax1.set_xlim(0, min(d_grid[-1], 2.5))
    ax1.grid(alpha=0.3)

    # ---- Right: CDF and CR ----
    ax2.plot(d_grid, cdf, color="steelblue", linewidth=2.5, label="CDF: F(d|θ)")
    ax2.plot(d_grid, 1 - cdf, color="crimson", linewidth=2.5, linestyle="--",
             label="CR(d) = 1 − F(d|θ)")

    # Mark alpha levels → CR
    for alpha in ALPHA_LEVELS:
        idx = np.searchsorted(cdf, alpha)
        if idx < len(x_grid):
            d_alpha = d_grid[idx]
            cr_val = 1 - alpha

            # Horizontal + vertical lines on CDF
            ax2.plot([0, d_alpha], [alpha, alpha], color=ALPHA_COLORS[alpha],
                     linestyle=":", linewidth=1.2, alpha=0.7)
            ax2.plot([d_alpha, d_alpha], [0, alpha], color=ALPHA_COLORS[alpha],
                     linestyle=":", linewidth=1.2, alpha=0.7)
            ax2.scatter([d_alpha], [alpha], color=ALPHA_COLORS[alpha],
                        s=80, zorder=5, edgecolors="white", linewidth=1.5)

            # Annotation
            ax2.annotate(
                f"α={alpha:.2f}\nd={d_alpha:.3f} NM\nCR={cr_val:.2f}",
                xy=(d_alpha, alpha),
                xytext=(d_alpha + 0.08, alpha - 0.08),
                fontsize=8.5, fontweight="bold",
                color=ALPHA_COLORS[alpha],
                arrowprops=dict(arrowstyle="->", color=ALPHA_COLORS[alpha],
                                lw=1.2),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor=ALPHA_COLORS[alpha], alpha=0.9),
            )

    ax2.set_xlabel("Distance d (NM)", fontsize=12)
    ax2.set_ylabel("Probability", fontsize=12)
    ax2.set_title(f"{sector_name} — CDF & Collision Risk\nCR(θ,d) = 1 − F(d|θ)",
                  fontsize=13)
    ax2.legend(fontsize=11, loc="center right")
    ax2.set_xlim(0, min(d_grid[-1], 2.5))
    ax2.set_ylim(-0.02, 1.05)
    ax2.grid(alpha=0.3)

    # Add interpretation text box
    textstr = ("Interpretation:\n"
               "CR = 1.0 → inside forbidden boundary\n"
               "CR = 0.50 → closer than 50% of ships\n"
               "CR = 0.05 → closer than only 5% of ships\n"
               "CR → 0 → very safe distance")
    ax2.text(0.98, 0.02, textstr, transform=ax2.transAxes,
             fontsize=8.5, verticalalignment="bottom", horizontalalignment="right",
             bbox=dict(boxstyle="round", facecolor="lightyellow",
                       edgecolor="orange", alpha=0.9))

    fig.suptitle("From Probabilistic Ship Domain to Collision Risk Assessment",
                 fontsize=15, y=1.02, fontweight="bold")
    fig.tight_layout()
    outpath = FIGURES_DIR / "cr_01_sector_cdf_and_cr.png"
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath.name}")


# ==============================================================================
# Helper: smooth domain boundary for plotting
# ==============================================================================

def _smooth_boundary(boundary_raw):
    """Smooth per-sector boundary values and return (fine_angles_rad, fine_values)."""
    boundary = circular_smooth(boundary_raw)
    valid = ~np.isnan(boundary)
    if valid.sum() < 4:
        return None, None
    angles_s = SECTOR_CENTERS_DEG[valid]
    vals_s = boundary[valid]
    wrapped_a = np.concatenate([angles_s - 360, angles_s, angles_s + 360])
    wrapped_v = np.concatenate([vals_s, vals_s, vals_s])
    cs = CubicSpline(wrapped_a, wrapped_v)
    fine_a = np.linspace(0, 360, 360, endpoint=False)
    fine_v = np.maximum(cs(fine_a), 0)
    return np.radians(fine_a), fine_v


def _get_alpha_boundary(sector_models, alpha):
    """Get raw per-sector boundary for a given alpha level."""
    boundary = np.full(NUM_SECTORS, np.nan)
    for s in range(NUM_SECTORS):
        if s in sector_models:
            model = sector_models[s]
            idx = np.searchsorted(model["cdf"], alpha)
            if idx < len(model["x_grid"]):
                boundary[s] = model["r_min"] + model["x_grid"][idx]
    return boundary


# ==============================================================================
# Figure 2: Polar heatmap of CR — 5-level risk classification
#   Inspired by Chen et al. (2024) Table 2
# ==============================================================================

# 5-level risk mapping (adapted from Chen et al. 2024 to our α-domain):
#   Level I   Alarm        : inside forbidden boundary (r_min)      CR ≈ 1.0
#   Level II  Warning      : r_min ~ α=0.50 boundary               0.50 < CR < 1.0
#   Level III Caution      : α=0.50 ~ α=0.75 boundary              0.25 < CR < 0.50
#   Level IV  Heedfulness  : α=0.75 ~ α=0.95 boundary              0.05 < CR < 0.25
#   Level V   Safe         : outside α=0.95 boundary                CR < 0.05

RISK_LEVELS = [
    {"name": "I - Alarm",       "cr_min": 0.50, "cr_max": 1.00,
     "color": "#B71C1C", "label_cn": "警报"},
    {"name": "II - Warning",    "cr_min": 0.25, "cr_max": 0.50,
     "color": "#E65100", "label_cn": "警告"},
    {"name": "III - Caution",   "cr_min": 0.10, "cr_max": 0.25,
     "color": "#F9A825", "label_cn": "注意"},
    {"name": "IV - Heedfulness","cr_min": 0.05, "cr_max": 0.10,
     "color": "#558B2F", "label_cn": "留意"},
    {"name": "V - Safe",        "cr_min": 0.00, "cr_max": 0.05,
     "color": "#1565C0", "label_cn": "安全"},
]


def plot_cr_polar_heatmap(sector_models):
    """
    Polar heatmap with 5-level risk classification.
    Uses discrete risk bands with smooth color transitions.
    """
    from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    import matplotlib.patheffects as pe

    # Build CR grid
    n_angles = 360
    n_radii = 300
    max_r = 2.0

    angles_deg = np.linspace(0, 360, n_angles, endpoint=False)
    radii = np.linspace(0.01, max_r, n_radii)

    cr_grid = np.full((n_radii, n_angles), np.nan)

    for i_a, angle in enumerate(angles_deg):
        sector_id = int(angle // SECTOR_ANGLE_DEG) % NUM_SECTORS
        if sector_id in sector_models:
            cr_grid[:, i_a] = get_cr_array(sector_models, sector_id, radii)

    # Fill any remaining NaN columns
    for i_a in range(n_angles):
        if np.all(np.isnan(cr_grid[:, i_a])):
            sector_id = int(angles_deg[i_a] // SECTOR_ANGLE_DEG) % NUM_SECTORS
            for offset in [1, -1, 2, -2]:
                nb = (sector_id + offset) % NUM_SECTORS
                if nb in sector_models:
                    cr_grid[:, i_a] = get_cr_array(sector_models, nb, radii)
                    break

    # ---- Custom colormap: smooth gradient matching 5 risk levels ----
    # Deep blue (safe) → teal → green-yellow → orange → dark red (alarm)
    cmap_colors = [
        (0.00, "#1565C0"),  # Safe: deep blue
        (0.03, "#1E88E5"),  # Safe edge
        (0.05, "#43A047"),  # Heedfulness start: green
        (0.10, "#7CB342"),  # Heedfulness end
        (0.15, "#C0CA33"),  # Caution: yellow-green
        (0.25, "#FDD835"),  # Caution end: yellow
        (0.35, "#FFB300"),  # Warning: amber
        (0.50, "#F4511E"),  # Warning end: deep orange
        (0.70, "#D32F2F"),  # Alarm: red
        (1.00, "#B71C1C"),  # Alarm: dark red
    ]
    cmap_positions = [c[0] for c in cmap_colors]
    cmap_hexes = [c[1] for c in cmap_colors]
    # Convert hex to RGB tuples
    cmap_rgbs = [tuple(int(h.lstrip("#")[i:i+2], 16) / 255
                       for i in (0, 2, 4)) for h in cmap_hexes]
    cmap = LinearSegmentedColormap.from_list("risk", list(zip(cmap_positions, cmap_rgbs)))
    norm = colors.Normalize(vmin=0, vmax=1)

    # ---- Create figure ----
    fig = plt.figure(figsize=(16, 10))
    # Main polar plot — leave right margin for legend
    ax = fig.add_axes([0.02, 0.03, 0.55, 0.82], projection="polar")

    # Build edge arrays
    d_theta = np.radians(angles_deg[1] - angles_deg[0])
    theta_edges = np.radians(angles_deg) - d_theta / 2
    theta_edges = np.append(theta_edges, theta_edges[-1] + d_theta)
    d_r = radii[1] - radii[0]
    r_edges = np.concatenate([[radii[0] - d_r / 2], radii + d_r / 2])

    pcm = ax.pcolormesh(theta_edges, r_edges, cr_grid, cmap=cmap, norm=norm,
                        shading="flat", rasterized=True)

    # ---- Overlay domain boundaries as white dashed lines ----
    boundary_configs = [
        (0.50, "white",  2.0, "-",  "α=0.50  (CR=0.50)"),
        (0.75, "white",  1.8, "--", "α=0.75  (CR=0.25)"),
        (0.90, "white",  1.5, "-.", "α=0.90  (CR=0.10)"),
        (0.95, "white",  1.5, ":",  "α=0.95  (CR=0.05)"),
    ]

    for alpha, lc, lw, ls, lbl in boundary_configs:
        raw = _get_alpha_boundary(sector_models, alpha)
        fa, fv = _smooth_boundary(raw)
        if fa is None:
            continue
        fa_c = np.append(fa, fa[0])
        fv_c = np.append(fv, fv[0])
        line, = ax.plot(fa_c, fv_c, color=lc, linewidth=lw, linestyle=ls,
                        alpha=0.9, label=lbl)
        line.set_path_effects([pe.Stroke(linewidth=lw + 1.5, foreground="black",
                                         alpha=0.3), pe.Normal()])

    # Forbidden boundary (r_min)
    r_min_raw = np.full(NUM_SECTORS, np.nan)
    for s in range(NUM_SECTORS):
        if s in sector_models:
            r_min_raw[s] = sector_models[s]["r_min"]
    fa_rm, fv_rm = _smooth_boundary(r_min_raw)
    if fa_rm is not None:
        fa_rm_c = np.append(fa_rm, fa_rm[0])
        fv_rm_c = np.append(fv_rm, fv_rm[0])
        line_rm, = ax.plot(fa_rm_c, fv_rm_c, color="white", linewidth=2.5,
                           linestyle="-", alpha=0.95, label="Forbidden (r_min)")
        line_rm.set_path_effects([pe.Stroke(linewidth=4, foreground="black",
                                            alpha=0.4), pe.Normal()])

    # Own ship marker
    ax.plot(0, 0, marker="^", color="white", markersize=10, zorder=10,
            markeredgecolor="black", markeredgewidth=1.5)

    # ---- Configure axes ----
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, max_r)
    ax.set_rlabel_position(210)
    ax.tick_params(axis="y", labelsize=9, colors="#333333")
    ax.set_thetagrids(
        [0, 45, 90, 135, 180, 225, 270, 315],
        ["Bow (0°)", "45°", "Stb (90°)", "135°",
         "Stern (180°)", "225°", "Port (270°)", "315°"],
        fontsize=10, fontweight="bold",
    )
    ax.grid(color="white", alpha=0.2, linewidth=0.5)

    # ---- Colorbar ----
    cbar_ax = fig.add_axes([0.59, 0.10, 0.015, 0.65])
    cbar = fig.colorbar(pcm, cax=cbar_ax)
    cbar.set_label("CR(θ, d) = 1 − F(d|θ)", fontsize=11, labelpad=10)
    cbar.ax.tick_params(labelsize=9)
    for cr_boundary in [0.05, 0.10, 0.25, 0.50]:
        cbar.ax.axhline(cr_boundary, color="white", linewidth=1.2, alpha=0.8)

    # ---- Risk level legend (right side) ----
    legend_ax = fig.add_axes([0.65, 0.08, 0.33, 0.78])
    legend_ax.axis("off")

    legend_ax.text(0.0, 1.0, "Risk Alert Levels",
                   fontsize=14, fontweight="bold", transform=legend_ax.transAxes,
                   verticalalignment="top")
    legend_ax.text(0.0, 0.955,
                   "(adapted from Chen et al. 2024)",
                   fontsize=8, style="italic", color="#666666",
                   transform=legend_ax.transAxes, verticalalignment="top")

    y_start = 0.90
    box_h = 0.11
    gap = 0.025

    for i, level in enumerate(RISK_LEVELS):
        y = y_start - i * (box_h + gap)
        rect = plt.Rectangle((0.0, y - box_h), 0.10, box_h,
                              facecolor=level["color"], edgecolor="white",
                              linewidth=1.5, transform=legend_ax.transAxes,
                              clip_on=False)
        legend_ax.add_patch(rect)
        legend_ax.text(0.14, y - box_h / 2 + 0.015, level["name"],
                       fontsize=10.5, fontweight="bold",
                       transform=legend_ax.transAxes, verticalalignment="center")
        cr_text = f"CR: {level['cr_min']:.2f} – {level['cr_max']:.2f}"
        legend_ax.text(0.14, y - box_h / 2 - 0.02, cr_text,
                       fontsize=9, color="#444444",
                       transform=legend_ax.transAxes, verticalalignment="center")

    # Domain boundary legend
    y_bl = y_start - len(RISK_LEVELS) * (box_h + gap) - 0.01
    legend_ax.text(0.0, y_bl, "Domain Boundaries",
                   fontsize=12, fontweight="bold",
                   transform=legend_ax.transAxes, verticalalignment="top")
    y_bl -= 0.05
    bl_items = [
        ("Forbidden (r_min)", "-",  2.5),
        ("α=0.50  (CR=0.50)", "-",  2.0),
        ("α=0.75  (CR=0.25)", "--", 1.8),
        ("α=0.90  (CR=0.10)", "-.", 1.5),
        ("α=0.95  (CR=0.05)", ":",  1.5),
    ]
    for j, (bl_label, bl_ls, bl_lw) in enumerate(bl_items):
        yy = y_bl - j * 0.045
        legend_ax.plot([0.0, 0.08], [yy, yy], color="#333333",
                       linewidth=bl_lw, linestyle=bl_ls,
                       transform=legend_ax.transAxes, clip_on=False)
        legend_ax.text(0.12, yy, bl_label, fontsize=9,
                       transform=legend_ax.transAxes, verticalalignment="center")

    # Title
    fig.text(0.30, 0.96,
             "Collision Risk Assessment — Polar Heatmap",
             fontsize=15, fontweight="bold", ha="center")
    fig.text(0.30, 0.93,
             "CR(θ, d) = 1 − F(d|θ)  ·  based on AIS-derived probabilistic ship domain",
             fontsize=10, ha="center", color="#555555")

    outpath = FIGURES_DIR / "cr_02_polar_heatmap.png"
    fig.savefig(outpath, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {outpath.name}")


# ==============================================================================
# Figure 3: Case study — real encounter with CR
# ==============================================================================

def plot_case_study(df, sector_models):
    """
    Find real encounters and plot their CR values.
    Pick encounters that show different risk levels.
    """
    # Find encounters: group by (own_mmsi, target_mmsi), pick ones with
    # varying distances to show CR evolution
    # For a static case study, pick a few individual CPA events at different CR levels

    # Compute CR for all data points
    cr_values = np.full(len(df), np.nan)
    for s in range(NUM_SECTORS):
        mask = df["sector_id"] == s
        if mask.sum() == 0 or s not in sector_models:
            continue
        dists = df.loc[mask, "distance"].values
        cr_values[mask.values] = get_cr_array(sector_models, s, dists)

    df = df.copy()
    df["CR"] = cr_values

    # Find cases at different risk levels
    cases = []
    # High risk: CR > 0.8
    high = df[df["CR"] > 0.8].nsmallest(1, "distance")
    if len(high) > 0:
        cases.append(("High Risk", high.iloc[0]))
    # Medium risk: 0.3 < CR < 0.5
    medium = df[(df["CR"] > 0.3) & (df["CR"] < 0.5)]
    if len(medium) > 0:
        cases.append(("Medium Risk", medium.sample(1, random_state=42).iloc[0]))
    # Low risk: 0.05 < CR < 0.15
    low = df[(df["CR"] > 0.05) & (df["CR"] < 0.15)]
    if len(low) > 0:
        cases.append(("Low Risk", low.sample(1, random_state=42).iloc[0]))
    # Very safe: CR < 0.03
    safe = df[(df["CR"] < 0.03) & (df["CR"] > 0.001)]
    if len(safe) > 0:
        cases.append(("Very Safe", safe.sample(1, random_state=42).iloc[0]))

    if len(cases) == 0:
        print("  No suitable cases found!")
        return

    # Create figure: left = polar plot with all cases, right = table
    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1])
    ax_polar = fig.add_subplot(gs[0], projection="polar")
    ax_table = fig.add_subplot(gs[1])

    # Draw domain boundaries on polar plot
    for alpha in ALPHA_LEVELS:
        boundary = np.full(NUM_SECTORS, np.nan)
        for s in range(NUM_SECTORS):
            if s in sector_models:
                model = sector_models[s]
                idx = np.searchsorted(model["cdf"], alpha)
                if idx < len(model["x_grid"]):
                    boundary[s] = model["r_min"] + model["x_grid"][idx]
        boundary = circular_smooth(boundary)
        valid = ~np.isnan(boundary)
        if valid.sum() < 4:
            continue
        angles_s = SECTOR_CENTERS_DEG[valid]
        vals_s = boundary[valid]
        wrapped_a = np.concatenate([angles_s - 360, angles_s, angles_s + 360])
        wrapped_v = np.concatenate([vals_s, vals_s, vals_s])
        cs = CubicSpline(wrapped_a, wrapped_v)
        fine_a = np.linspace(0, 360, 360, endpoint=False)
        fine_v = np.maximum(cs(fine_a), 0)
        fa = np.append(np.radians(fine_a), np.radians(fine_a[0]))
        fv = np.append(fine_v, fine_v[0])
        ax_polar.plot(fa, fv, color=ALPHA_COLORS[alpha], linewidth=2,
                      label=f"α={alpha:.2f}", alpha=0.7)
        ax_polar.fill(fa, fv, color=ALPHA_COLORS[alpha], alpha=0.04)

    # Plot each case as a point
    case_colors = {"High Risk": "#D32F2F", "Medium Risk": "#FF9800",
                   "Low Risk": "#4CAF50", "Very Safe": "#2196F3"}
    case_markers = {"High Risk": "X", "Medium Risk": "D",
                    "Low Risk": "o", "Very Safe": "s"}

    table_data = []
    for label, row in cases:
        bearing_rad = np.radians(row["relative_bearing"])
        dist = row["distance"]
        cr = row["CR"]
        color = case_colors[label]
        marker = case_markers[label]

        ax_polar.scatter(bearing_rad, dist, c=color, s=200, marker=marker,
                         edgecolors="black", linewidth=1.5, zorder=10,
                         label=f"{label}: CR={cr:.3f}")

        # Add annotation
        ax_polar.annotate(
            f"CR={cr:.3f}",
            xy=(bearing_rad, dist),
            xytext=(bearing_rad + 0.15, dist + 0.15),
            fontsize=9, fontweight="bold", color=color,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                      edgecolor=color, alpha=0.9),
        )

        table_data.append([
            label,
            f"{row['own_mmsi']:.0f}",
            f"{row['target_mmsi']:.0f}",
            f"{dist:.3f}",
            f"{row['relative_bearing']:.1f}°",
            f"Sector {int(row['sector_id'])}",
            f"{cr:.3f}",
            f"{row['own_speed']:.1f}",
            str(row.get("own_ship_type", "N/A")),
        ])

    ax_polar.plot(0, 0, "r*", markersize=15, zorder=10)
    ax_polar.set_theta_zero_location("N")
    ax_polar.set_theta_direction(-1)
    ax_polar.set_ylim(0, 2.5)
    ax_polar.set_rlabel_position(45)
    ax_polar.set_thetagrids([0, 45, 90, 135, 180, 225, 270, 315],
                            ["Bow\n0°", "45°", "Stb\n90°", "135°",
                             "Stern\n180°", "225°", "Port\n270°", "315°"])
    ax_polar.legend(loc="upper right", bbox_to_anchor=(1.4, 1.15), fontsize=9)
    ax_polar.set_title("Real CPA Events on Domain Map", fontsize=13, pad=20,
                       fontweight="bold")

    # ---- Right: Table ----
    ax_table.axis("off")

    col_labels = ["Risk Level", "Own MMSI", "Target MMSI", "Distance\n(NM)",
                  "Rel. Bearing", "Sector", "CR", "Speed\n(kn)", "Ship Type"]
    table = ax_table.table(
        cellText=table_data,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.0)

    # Color the risk level cells
    for i, (label, _) in enumerate(cases):
        cell = table[i + 1, 0]
        cell.set_facecolor(case_colors[label])
        cell.set_text_props(color="white", fontweight="bold")
        # Color CR cell
        cr_cell = table[i + 1, 6]
        cr_cell.set_facecolor(case_colors[label])
        cr_cell.set_text_props(color="white", fontweight="bold")

    # Header styling
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor("#37474F")
        cell.set_text_props(color="white", fontweight="bold")

    # Add interpretation below table
    interp_text = (
        "CR(θ, d) = 1 − F(d|θ)\n\n"
        "• CR ≈ 1.0:  Inside forbidden boundary — extremely dangerous\n"
        "• CR > 0.5:  Closer than 50% of observed ships — high risk\n"
        "• 0.1 < CR < 0.5:  Within normal range but needs attention\n"
        "• CR < 0.05:  Safer than 95% of observed ships — low risk\n\n"
        "The CR is derived entirely from real AIS data — no assumed formula.\n"
        "It reflects how real mariners maintain safe distances in Northern European open waters."
    )
    ax_table.text(0.5, -0.05, interp_text, transform=ax_table.transAxes,
                  fontsize=10, verticalalignment="top", horizontalalignment="center",
                  bbox=dict(boxstyle="round", facecolor="lightyellow",
                            edgecolor="orange", alpha=0.9),
                  family="monospace")

    fig.suptitle("Case Study: Collision Risk Assessment Using Probabilistic Ship Domain",
                 fontsize=15, y=0.98, fontweight="bold")
    fig.tight_layout()
    outpath = FIGURES_DIR / "cr_03_case_study.png"
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath.name}")


# ==============================================================================
# Main
# ==============================================================================

def main():
    print("=" * 60)
    print("Collision Risk Visualization from Probabilistic Ship Domain")
    print("=" * 60)

    # Load data
    df = load_open_sea_data()

    # Build per-sector KDE models
    print("\nBuilding per-sector KDE models...")
    sector_models = build_sector_kdes(df)
    print(f"  Built models for {len(sector_models)}/{NUM_SECTORS} sectors")

    # Print domain boundary summary
    print("\n  Alpha-domain boundaries (NM) at key sectors:")
    print(f"  {'Sector':<20} {'r_min':>8} {'α=0.50':>8} {'α=0.75':>8} {'α=0.90':>8} {'α=0.95':>8}")
    for name, sid in [("Bow (0°)", 0), ("Stb (90°)", 6), ("Stern (180°)", 12), ("Port (270°)", 18)]:
        if sid in sector_models:
            m = sector_models[sid]
            rm = m["r_min"]
            vals = []
            for alpha in ALPHA_LEVELS:
                idx = np.searchsorted(m["cdf"], alpha)
                vals.append(rm + m["x_grid"][min(idx, len(m["x_grid"])-1)])
            print(f"  {name:<20} {rm:>8.3f} {vals[0]:>8.3f} {vals[1]:>8.3f} {vals[2]:>8.3f} {vals[3]:>8.3f}")

    # Figure 1: Sector CDF with CR
    print("\n[Figure 1] Sector CDF with CR annotations...")
    plot_sector_cdf_with_cr(sector_models, df, sector_id=0, sector_name="Bow (0°)")

    # Figure 2: Polar heatmap
    print("\n[Figure 2] CR polar heatmap...")
    plot_cr_polar_heatmap(sector_models)

    # Figure 3: Case study
    print("\n[Figure 3] Case study with real encounters...")
    plot_case_study(df, sector_models)

    print("\n" + "=" * 60)
    print("Done! All figures saved to:", FIGURES_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
