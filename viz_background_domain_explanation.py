"""
Background figure: Detailed explanation of forbidden boundary, desired boundary,
and α-domain construction using real CSSD data from one sector.

Two panels:
  (a) CSSD data scatter plot with domain boundaries overlaid
      - Bottom 5% outliers shown in red; filtered data in grey
  (b) Zoomed single-sector view: histogram + KDE + CDF + density/r curve + annotations

Output: output/figures/background_domain_explanation.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from scipy.interpolate import CubicSpline
from pathlib import Path

# ── Style: match viz_ssd_cssd_definition.py ───────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 13,
})

# ── Palette (blue / red / gray, matching reference figures) ───
C_BLUE   = "#1565C0"   # own ship, desired boundary, δ* arrow
C_RED    = "#C62828"    # forbidden boundary, CSSD label
C_TLBL   = "#E53935"    # outlier data, target-red
C_GRAY   = "#9E9E9E"    # filtered scatter data
C_LGRAY  = "#BDBDBD"    # reference circles, histogram bars
C_DGRAY  = "#37474F"    # α=0.90 contour
C_MGRAY  = "#78909C"    # α=0.50 contour, CDF curve
C_KDE    = "#212121"    # KDE curve (near-black)
C_SEC    = "#E0E0E0"    # sector lines, grid
C_INFO   = "#757575"    # info text

FIGURE_DIR = Path("output/figures")
CSSD_FILE = Path("output/cssd_ps_open_sea.parquet")
BOTTOM_PERCENTILE = 0.05
NUM_SECTORS = 24
SECTOR_ANGLE = 15.0


def compute_domain_for_sector(dists, l_theta=2.0):
    """Compute domain parameters for one sector."""
    if len(dists) < 30:
        return None

    dists_sorted = np.sort(dists)
    critical_idx = int(np.ceil(len(dists) * BOTTOM_PERCENTILE))
    if critical_idx >= len(dists):
        critical_idx = len(dists) - 1
    critical_distance = dists_sorted[critical_idx]
    dists_filtered = dists[dists >= critical_distance]

    rm = np.min(dists_filtered)
    delta = dists_filtered - rm
    delta = delta[delta >= 0]

    if len(delta) < 30 or np.std(delta) < 1e-5:
        return None

    kde = gaussian_kde(delta, bw_method="scott")
    x_max = l_theta - rm  # sample space upper bound: δ ∈ [0, l(θ) - r_min]
    x_grid = np.linspace(0, x_max, 2000)
    pdf = kde(x_grid)
    dx = x_grid[1] - x_grid[0]
    cdf = np.cumsum(pdf) * dx
    if cdf[-1] > 0:
        cdf /= cdf[-1]

    # Alpha boundaries
    alphas = {}
    for alpha in [0.25, 0.50, 0.75, 0.90]:
        idx = np.searchsorted(cdf, alpha)
        d_alpha = x_grid[min(idx, len(x_grid) - 1)]
        alphas[alpha] = rm + d_alpha

    # Desired boundary: r* = argmax_r f_delta(r - r_min) / r
    r_space = np.linspace(rm + 1e-6, l_theta, 2000)
    density_over_r = kde(r_space - rm) / r_space
    r_star = r_space[np.argmax(density_over_r)]

    return {
        "r_min": rm,
        "critical_distance": critical_distance,
        "dists_filtered": dists_filtered,
        "delta": delta,
        "kde": kde,
        "x_grid": x_grid,
        "pdf": pdf,
        "cdf": cdf,
        "alphas": alphas,
        "desired": r_star,
        "density_over_r": density_over_r,
        "r_space": r_space,
    }


def compute_all_sectors(cssd_df):
    """Compute domain for all 24 sectors."""
    results = {}
    for s in range(NUM_SECTORS):
        dists = cssd_df[cssd_df["sector_id"] == s]["distance"].values
        res = compute_domain_for_sector(dists)
        if res is not None:
            results[s] = res
    return results


def mark_outliers(sub):
    """Mark bottom 5% outliers per sector. Returns boolean array (True = outlier)."""
    outlier_mask = np.zeros(len(sub), dtype=bool)
    distances = sub["distance"].values
    sector_ids = sub["sector_id"].values
    for s in range(NUM_SECTORS):
        idx = sector_ids == s
        if idx.sum() > 0:
            dists_s = distances[idx]
            n_remove = int(np.ceil(len(dists_s) * BOTTOM_PERCENTILE))
            threshold = np.sort(dists_s)[min(n_remove, len(dists_s) - 1)]
            outlier_in_s = idx & (distances < threshold)
            outlier_mask |= outlier_in_s
    return outlier_mask


def smooth_boundary(values_dict, num_points=360):
    """Smooth per-sector values using CubicSpline only (matching 04_alpha_domain.py)."""
    sector_centers = np.array([s * SECTOR_ANGLE + SECTOR_ANGLE / 2
                               for s in range(NUM_SECTORS)])

    # Build arrays, using NaN for missing sectors
    vals = np.array([values_dict.get(s, np.nan) for s in range(NUM_SECTORS)])
    valid = ~np.isnan(vals)
    if valid.sum() < 4:
        return None, None

    angles = sector_centers[valid]
    v = vals[valid]

    # Wrap for periodic interpolation
    wrapped_a = np.concatenate([angles - 360, angles, angles + 360])
    wrapped_v = np.concatenate([v, v, v])

    cs = CubicSpline(wrapped_a, wrapped_v)
    fine_a = np.linspace(0, 360, num_points, endpoint=False)
    fine_v = np.maximum(cs(fine_a), 0)

    return np.radians(fine_a), fine_v


def main():
    print("Loading CSSD data...")
    df = pd.read_parquet(CSSD_FILE)

    # Use CARGO 100-200m
    mask = (df["own_ship_type"] == "CARGO") & \
           (df["own_ship_length"] >= 100) & (df["own_ship_length"] < 200)
    sub = df[mask].copy()
    print(f"  CARGO 100-200m: {len(sub):,} records")

    # Compute domain for all sectors
    sector_results = compute_all_sectors(sub)
    print(f"  Valid sectors: {len(sector_results)}")

    # Mark bottom 5% outliers per sector
    outlier_mask = mark_outliers(sub)
    n_outlier = outlier_mask.sum()
    print(f"  Outliers (bottom 5%): {n_outlier} ({n_outlier/len(sub)*100:.1f}%)")

    # Choose a good sector for detailed view (bow sector 0)
    demo_sector = 0
    demo_dists = sub[sub["sector_id"] == demo_sector]["distance"].values
    demo = compute_domain_for_sector(demo_dists)

    if demo is None:
        print("  Sector 0 insufficient data, trying sector 1")
        demo_sector = 1
        demo_dists = sub[sub["sector_id"] == demo_sector]["distance"].values
        demo = compute_domain_for_sector(demo_dists)

    print(f"  Demo sector {demo_sector}: {len(demo_dists)} records")
    print(f"    r_min = {demo['r_min']:.3f} NM")
    print(f"    desired = {demo['desired']:.3f} NM")
    for a, v in demo["alphas"].items():
        print(f"    alpha={a:.2f}: R = {v:.3f} NM")

    # ======================================================================
    # Create figure: 2 panels
    # ======================================================================
    fig = plt.figure(figsize=(16, 7.5))

    # === Panel (a): CSSD scatter + domain boundaries ===
    ax1 = fig.add_axes([0.03, 0.08, 0.42, 0.84])

    # Scatter: separate filtered data vs outliers
    r_all = sub["distance"].values
    theta_all = sub["relative_bearing"].values
    x_all = r_all * np.sin(np.radians(theta_all))
    y_all = r_all * np.cos(np.radians(theta_all))

    # Plot filtered data (grey)
    filt = ~outlier_mask
    ax1.scatter(x_all[filt], y_all[filt], s=1.5, alpha=0.15, c=C_GRAY,
                rasterized=True, zorder=1, label=None)

    # Plot outliers (red)
    ax1.scatter(x_all[outlier_mask], y_all[outlier_mask], s=2, alpha=0.35,
                c=C_TLBL, rasterized=True, zorder=2, label=None)

    # Own ship
    ax1.scatter(0, 0, marker="^", s=150, c=C_BLUE, zorder=10,
                edgecolors="black", linewidths=0.8)
    ax1.text(0.08, -0.12, "Own\nship", fontsize=11, ha="center", va="top",
             fontweight="bold", color=C_BLUE)

    # --- Domain boundary configs ---
    boundary_configs = [
        ("r_min",  C_RED,   "-",  2.5, "Forbidden ($r_{\\min}$)"),
        ("desired", C_BLUE, "--", 2.5, "Desired ($r^*$)"),
    ]
    alpha_configs = [
        (0.50, C_MGRAY, "-", 1.8, "$\\alpha = 0.50$"),
        (0.90, C_DGRAY, "-", 1.8, "$\\alpha = 0.90$"),
    ]

    for key, color, ls, lw, label in boundary_configs:
        vals = {s: res[key] for s, res in sector_results.items()}
        theta_s, r_s = smooth_boundary(vals)
        bx = r_s * np.sin(theta_s)
        by = r_s * np.cos(theta_s)
        bx = np.append(bx, bx[0])
        by = np.append(by, by[0])
        ax1.plot(bx, by, color=color, ls=ls, lw=lw, label=label, zorder=5)

    for alpha, color, ls, lw, label in alpha_configs:
        vals = {s: res["alphas"][alpha] for s, res in sector_results.items()}
        theta_s, r_s = smooth_boundary(vals)
        bx = r_s * np.sin(theta_s)
        by = r_s * np.cos(theta_s)
        bx = np.append(bx, bx[0])
        by = np.append(by, by[0])
        ax1.plot(bx, by, color=color, ls=ls, lw=lw, label=label, zorder=5)

    # Reference circles — labels along starboard axis
    for radius in [0.5, 1.0, 1.5, 2.0]:
        circle = plt.Circle((0, 0), radius, fill=False, ls=":", color=C_LGRAY,
                             lw=0.6, zorder=0)
        ax1.add_patch(circle)
        ax1.text(radius, -0.08, f"{radius}", fontsize=7, color=C_LGRAY,
                 ha="center", va="top", clip_on=True)

    # Highlight the demo sector with a wedge
    s_start = demo_sector * SECTOR_ANGLE
    s_end = s_start + SECTOR_ANGLE
    mpl_start = 90 - s_end
    mpl_end = 90 - s_start
    wedge = mpatches.Wedge((0, 0), 2.0, mpl_start, mpl_end,
                           fc="#ECEFF1", ec=C_MGRAY, lw=1.5, alpha=0.4, zorder=0)
    ax1.add_patch(wedge)
    mid_angle = np.radians(s_start + SECTOR_ANGLE / 2)
    ax1.text(2.15 * np.sin(mid_angle), 2.15 * np.cos(mid_angle),
             f"Sector {demo_sector}\n(detail in b)",
             fontsize=8.5, ha="center", va="center", color=C_DGRAY,
             fontweight="bold",
             bbox=dict(fc="white", ec=C_MGRAY, pad=2, boxstyle="round,pad=0.2"))

    ax1.axhline(0, color=C_SEC, lw=0.5)
    ax1.axvline(0, color=C_SEC, lw=0.5)
    ax1.set_xlim(-2.3, 2.3)
    ax1.set_ylim(-2.3, 2.3)
    ax1.set_aspect("equal")
    ax1.set_xlabel("Starboard / Port (NM)", fontsize=11)
    ax1.set_ylabel("Bow / Stern (NM)", fontsize=11)
    ax1.set_title("(a) CSSD spatial distribution with domain boundaries\n"
                  "(CARGO 100\u2013200 m)", fontsize=12, fontweight="bold", pad=10)

    # Custom legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C_GRAY,
               markersize=5, label='CSSD data (filtered)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C_TLBL,
               markersize=5, label='Bottom 5% (removed)'),
        Line2D([0], [0], color=C_RED, ls='-', lw=2.5,
               label='Forbidden ($r_{\\min}$)'),
        Line2D([0], [0], color=C_BLUE, ls='--', lw=2.5,
               label='Desired ($r^*$)'),
        Line2D([0], [0], color=C_MGRAY, ls='-', lw=1.8,
               label='$\\alpha = 0.50$'),
        Line2D([0], [0], color=C_DGRAY, ls='-', lw=1.8,
               label='$\\alpha = 0.90$'),
    ]
    ax1.legend(handles=legend_elements, loc="lower right", fontsize=8.5,
               framealpha=0.9, ncol=1)

    # === Panel (b): Single-sector detailed KDE view ===
    ax2 = fig.add_axes([0.52, 0.12, 0.44, 0.78])

    rm = demo["r_min"]

    # --- Histogram: filtered vs outlier, normalized to match KDE ---
    filtered_dists = demo_dists[demo_dists >= rm]
    outlier_dists = demo_dists[demo_dists < rm]
    n_filt = len(filtered_dists)

    # Filtered data bins (gray)
    bin_edges_f = np.linspace(rm, min(filtered_dists.max(), 2.5), 35)
    counts_f, _ = np.histogram(filtered_dists, bins=bin_edges_f)
    bw_f = np.diff(bin_edges_f)
    dens_f = counts_f / (n_filt * bw_f)
    for i in range(len(counts_f)):
        ax2.bar(bin_edges_f[i], dens_f[i], width=bw_f[i],
                align="edge", alpha=0.30, color=C_LGRAY, edgecolor="white", zorder=1)

    # Outlier bins (red)
    if len(outlier_dists) > 0:
        bin_edges_o = np.linspace(demo_dists.min(), rm, 8)
        counts_o, _ = np.histogram(outlier_dists, bins=bin_edges_o)
        bw_o = np.diff(bin_edges_o)
        dens_o = counts_o / (n_filt * bw_o)
        for i in range(len(counts_o)):
            ax2.bar(bin_edges_o[i], dens_o[i], width=bw_o[i],
                    align="edge", alpha=0.5, color=C_TLBL, edgecolor="white",
                    zorder=2)

    # Dummy legend entries
    ax2.bar([], [], color=C_LGRAY, alpha=0.30, label="CSSD (filtered)")
    ax2.bar([], [], color=C_TLBL, alpha=0.5, label="Bottom 5% (removed)")

    # KDE curve
    r_grid = demo["x_grid"] + rm
    pdf_r = demo["pdf"]
    ax2.plot(r_grid, pdf_r, color=C_KDE, lw=2.5, zorder=4,
             label="KDE $\\hat{f}_{\\delta(\\theta)}$")
    ax2.fill_between(r_grid, pdf_r, alpha=0.05, color=C_KDE, zorder=3)

    # Density per arc length curve: f_δ(r - r_min) / r
    r_dense = demo["r_space"]
    rho_curve = demo["density_over_r"]
    rho_scale = max(pdf_r) * 0.6 / max(rho_curve)
    rho_scaled = rho_curve * rho_scale
    ax2.plot(r_dense, rho_scaled, color=C_BLUE, lw=2, ls="-.", zorder=4,
             alpha=0.8, label="$\\hat{f}_{\\delta}/r$ (scaled)")

    # CDF dummy entry for unified legend
    ax2.plot([], [], color=C_MGRAY, lw=2, alpha=0.7,
             label="CDF $F_{\\delta(\\theta)}$")

    # === Boundaries ===
    r_star = demo["desired"]
    r_50 = demo["alphas"][0.50]
    r_90 = demo["alphas"][0.90]
    y_max = max(pdf_r) * 1.15
    x_max_plot = 2.0  # l(θ) = 2.0 NM

    # Set primary axis limits
    ax2.set_xlim(0, x_max_plot)
    ax2.set_ylim(0, y_max * 1.05)

    # Forbidden boundary — RED SOLID
    ax2.axvline(rm, color=C_RED, ls="-", lw=2.5, zorder=5)
    ax2.text(rm - 0.02, y_max * 0.97,
             f"$r_{{\\min}}$ = {rm:.3f}",
             fontsize=10, color=C_RED, fontweight="bold",
             ha="right", va="top",
             bbox=dict(fc="white", ec=C_RED, pad=2, boxstyle="round,pad=0.2"))

    # Desired boundary — BLUE DASHED
    ax2.axvline(r_star, color=C_BLUE, ls="--", lw=2.5, zorder=5)
    peak_idx = np.argmax(rho_curve)
    ax2.plot(r_dense[peak_idx], rho_scaled[peak_idx], 'o', color=C_BLUE,
             ms=8, zorder=6, markeredgecolor="white", markeredgewidth=1.5)
    ax2.text(r_star + 0.02, y_max * 0.88,
             f"$r^*$ = {r_star:.3f}\n(desired)",
             fontsize=10, color=C_BLUE, fontweight="bold",
             ha="left", va="top",
             bbox=dict(fc="white", ec=C_BLUE, pad=2, boxstyle="round,pad=0.2"))

    # α = 0.50
    ax2.axvline(r_50, color=C_MGRAY, ls="--", lw=1.8, zorder=5)
    ax2.text(r_50 + 0.02, y_max * 0.68,
             f"$R_{{0.5}}$ = {r_50:.3f}",
             fontsize=9.5, color=C_MGRAY, fontweight="bold",
             ha="left", va="top",
             bbox=dict(fc="white", ec=C_MGRAY, pad=2, boxstyle="round,pad=0.2"))

    # α = 0.90
    ax2.axvline(r_90, color=C_DGRAY, ls="--", lw=1.8, zorder=5)
    ax2.text(r_90 + 0.02, y_max * 0.52,
             f"$R_{{0.9}}$ = {r_90:.3f}",
             fontsize=9.5, color=C_DGRAY, fontweight="bold",
             ha="left", va="top",
             bbox=dict(fc="white", ec=C_DGRAY, pad=2, boxstyle="round,pad=0.2"))

    # === Color-filled zones ===
    ax2.axvspan(0, rm, alpha=0.10, color=C_RED, zorder=0)
    ax2.axvspan(rm, r_star, alpha=0.06, color=C_BLUE, zorder=0)

    # Zone label
    ax2.text(rm / 2, y_max * 0.15, "Forbidden\nzone", fontsize=8.5,
             ha="center", va="center", color=C_RED, style="italic")

    # === δ double-arrows ===
    arrow_y = y_max * 0.42
    ax2.annotate("", xy=(r_90, arrow_y), xytext=(rm, arrow_y),
                 arrowprops=dict(arrowstyle="<->", color=C_DGRAY, lw=2))
    ax2.text((rm + r_90) / 2, arrow_y + y_max * 0.03,
             "$\\delta_{0.9}(\\theta)$",
             fontsize=12, ha="center", va="bottom", color=C_DGRAY,
             fontweight="bold")

    arrow_y2 = y_max * 0.32
    ax2.annotate("", xy=(r_star, arrow_y2), xytext=(rm, arrow_y2),
                 arrowprops=dict(arrowstyle="<->", color=C_BLUE, lw=1.5))
    ax2.text((rm + r_star) / 2, arrow_y2 + y_max * 0.03,
             "$\\delta^*(\\theta)$",
             fontsize=11, ha="center", va="bottom", color=C_BLUE,
             fontweight="bold")

    # === CDF on secondary y-axis ===
    ax2b = ax2.twinx()
    cdf_x = demo["x_grid"] + rm
    cdf_y = demo["cdf"]
    ax2b.plot(cdf_x, cdf_y, color=C_MGRAY, lw=2, alpha=0.7, zorder=3)
    ax2b.set_ylabel("Cumulative probability $F(\\delta)$", fontsize=11,
                     color=C_DGRAY)
    ax2b.set_ylim(0, 1.05)
    ax2b.set_yticks([0, 0.25, 0.5, 0.75, 0.9, 1.0])
    ax2b.tick_params(axis='y', labelcolor=C_DGRAY, labelsize=9)

    # Quantile inversion horizontal lines
    ax2b.plot([r_50, x_max_plot], [0.5, 0.5], ls=":", color=C_MGRAY,
              lw=1.2, alpha=0.6)
    ax2b.plot([r_90, x_max_plot], [0.9, 0.9], ls=":", color=C_DGRAY,
              lw=1.2, alpha=0.6)
    ax2b.text(x_max_plot - 0.02, 0.52, "$\\alpha=0.5$",
              fontsize=8, color=C_MGRAY, ha="right", va="bottom")
    ax2b.text(x_max_plot - 0.02, 0.92, "$\\alpha=0.9$",
              fontsize=8, color=C_DGRAY, ha="right", va="bottom")

    # === Formula box (upper right) ===
    formula_text = (
        "$R_\\alpha(\\theta) = r_{\\min}(\\theta) + \\delta_\\alpha(\\theta)$\n"
        "$r^*(\\theta) = \\arg\\max_r \\; f_{\\delta}(r - r_{\\min}) \\,/\\, r$"
    )
    ax2.text(0.98, 0.98, formula_text,
             transform=ax2.transAxes, fontsize=10,
             va="top", ha="right",
             bbox=dict(fc="white", ec=C_GRAY, pad=4, boxstyle="round,pad=0.3"),
             zorder=10)

    # Sector info (upper left)
    ax2.text(0.02, 0.98,
             f"Sector {demo_sector} (Bow, {demo_sector*15}\u00b0\u2013"
             f"{(demo_sector+1)*15}\u00b0), $n$ = {len(demo_dists):,}",
             transform=ax2.transAxes, fontsize=9,
             va="top", ha="left", color=C_INFO,
             bbox=dict(fc="white", ec=C_LGRAY, pad=3, boxstyle="round,pad=0.2"),
             zorder=10)

    ax2.set_xlabel("Distance $r$ (NM)", fontsize=12)
    ax2.set_ylabel("Probability density", fontsize=12)
    ax2.set_title("(b) Domain boundary determination for a single sector",
                  fontsize=12, fontweight="bold", pad=10)
    ax2.legend(fontsize=7.5, loc="upper left", framealpha=0.9, ncol=2,
               bbox_to_anchor=(0.0, 0.90))
    ax2.grid(True, alpha=0.15)
    ax2.tick_params(labelsize=10)

    # Save
    path = FIGURE_DIR / "background_domain_explanation.png"
    fig.savefig(path, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
