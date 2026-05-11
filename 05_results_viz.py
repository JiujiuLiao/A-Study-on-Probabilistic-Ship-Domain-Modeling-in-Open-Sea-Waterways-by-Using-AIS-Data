#!/usr/bin/env python3
"""
Step 05: Results visualization — CARGO and TANKER type-level domains.

Figures:
  Fig 1: CARGO overall full polar plot (method explanation)
  Fig 2: CARGO vs TANKER side-by-side comparison
  Fig 3: Comparison with classical models (Fujii, Goodwin, Coldwell)

Uses pre-computed domain parameters from output/domain_params/*.csv

Usage:
  python 05_results_viz.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from matplotlib.transforms import Affine2D
from scipy.interpolate import CubicSpline
from pathlib import Path

from config import FIGURES_DIR, OUTPUT_ROOT, NUM_SECTORS, SECTOR_ANGLE_DEG

# ── Style ──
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

PARAMS_DIR = Path("output/domain_params")
SECTOR_CENTERS_DEG = np.array(
    [s * SECTOR_ANGLE_DEG + SECTOR_ANGLE_DEG / 2 for s in range(NUM_SECTORS)]
)

# Ship marker
_SHIP_VERTS = [
    (0.0,  0.50), (0.15, 0.20), (0.15, -0.30),
    (0.10, -0.45), (-0.10, -0.45), (-0.15, -0.30),
    (-0.15, 0.20), (0.0,  0.50),
]
_SHIP_CODES = [MplPath.MOVETO] + [MplPath.LINETO] * 6 + [MplPath.CLOSEPOLY]
_SHIP_PATH = MplPath(_SHIP_VERTS, _SHIP_CODES)

# α-contour styling: subdued background
ALPHA_SPEC = [
    ("R_alpha_0.50", "α = 0.50", "#8FAFC4", "-",                1.0),
    ("R_alpha_0.75", "α = 0.75", "#A8C4D4", (0, (5, 2)),        0.8),
    ("R_alpha_0.90", "α = 0.90", "#BFD5E2", (0, (5, 1, 1, 1)),  0.8),
    ("R_alpha_0.95", "α = 0.95", "#D4E3EE", (0, (1, 1)),        0.7),
]


# ======================================================================
# Helpers
# ======================================================================

def load_params(filename):
    """Load domain parameter CSV."""
    return pd.read_csv(PARAMS_DIR / filename)


def smooth_boundary(values, num_points=360):
    """Cubic spline smoothing for polar plot (wrapping at 360°)."""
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


def draw_ship_marker(ax, color="#1A237E", size=0.06):
    """Draw ship icon at center of polar axis."""
    patch = PathPatch(
        _SHIP_PATH.transformed(Affine2D().scale(size).translate(0.5, 0.5)),
        facecolor=color, edgecolor="black", linewidth=0.8,
        transform=ax.transAxes, zorder=10,
    )
    ax.add_patch(patch)


def style_polar(ax, max_r):
    """Standard polar axis styling."""
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    r_ticks = np.arange(0.5, max_r + 0.01, 0.5)
    ax.set_yticks(r_ticks)
    ax.set_yticklabels([f"{v:.1f}" for v in r_ticks], fontsize=8, color="#555")
    ax.set_ylim(0, max_r)
    ax.set_rlabel_position(45)
    ax.grid(True, linewidth=0.4, alpha=0.4, color="#999")
    ax.spines["polar"].set_linewidth(0.5)
    ax.set_thetagrids(
        np.arange(0, 360, 45),
        labels=["0°", "45°", "90°", "135°", "180°", "225°", "270°", "315°"],
        fontsize=8, color="#777",
    )


def closed_curve(theta, r):
    """Close a polar curve for plotting."""
    return np.append(theta, theta[0]), np.append(r, r[0])


def _plot_full_domain(ax, params, title, show_legend=True):
    """Plot a full domain on a polar axis (α-contours + forbidden + desired)."""
    # α-contours (background)
    for col, label, color, ls, lw in ALPHA_SPEC:
        theta, r = smooth_boundary(params[col].values)
        if theta is not None:
            t, rv = closed_curve(theta, r)
            ax.plot(t, rv, color=color, linewidth=lw, linestyle=ls,
                    label=label, alpha=0.7)

    # Forbidden boundary
    theta, r = smooth_boundary(params["r_min"].values)
    if theta is not None:
        t, rv = closed_curve(theta, r)
        ax.plot(t, rv, color="#C62828", linewidth=2.2, linestyle="-",
                label="Forbidden boundary")

    # Desired boundary
    theta, r = smooth_boundary(params["desired_boundary"].values)
    if theta is not None:
        t, rv = closed_curve(theta, r)
        ax.plot(t, rv, color="#222", linewidth=1.8, linestyle="--",
                label="Desired boundary")

    draw_ship_marker(ax)
    style_polar(ax, max_r=2.5)
    ax.set_title(title, fontsize=12, pad=25, fontweight="bold")

    if show_legend:
        ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), fontsize=9,
                  frameon=True, fancybox=False, edgecolor="#ccc")


# ======================================================================
# Fig 1: CARGO overall — method explanation
# ======================================================================

def fig1_method_showcase():
    """Full polar plot of ALL vessels combined with all boundaries."""
    p = load_params("domain_type_ALL.csv")
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(6, 6))
    _plot_full_domain(ax, p, "All Vessels (n = 171,265)")
    fig.tight_layout()
    out = FIGURES_DIR / "05_method_showcase.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out}")


# ======================================================================
# Fig 2: CARGO vs TANKER side-by-side
# ======================================================================

def fig2_type_comparison():
    """Side-by-side full domains for CARGO and TANKER."""
    p_cargo = load_params("domain_type_CARGO.csv")
    p_tanker = load_params("domain_type_TANKER.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, subplot_kw={"projection": "polar"}, figsize=(13, 6)
    )

    _plot_full_domain(ax1, p_cargo, "CARGO (n = 89,739)", show_legend=False)
    _plot_full_domain(ax2, p_tanker, "TANKER (n = 33,316)", show_legend=False)

    # Single shared legend below
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9,
               frameon=True, fancybox=False, edgecolor="#ccc",
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Probabilistic Ship Domains by Vessel Type",
                 fontsize=13, y=1.02, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "05_type_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out}")


# ======================================================================
# Fig 3: Comparison with classical models
# ======================================================================

def _classical_fujii(L_nm, num_points=360):
    """Fujii & Tanaka (1971): SYMMETRIC ellipse for open waters.
    Semi-axes: a = 8L (fore-aft), b = 3.2L (beam)."""
    a = 8.0 * L_nm
    b = 3.2 * L_nm
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    r = (a * b) / np.sqrt((b * np.cos(theta)) ** 2 + (a * np.sin(theta)) ** 2)
    return theta, r


def _classical_coldwell(num_points=360):
    """Coldwell (1983): asymmetric ellipse in CABLES.
    Fore/aft 3.05 cables = 0.305 NM, stbd 3.25 cables = 0.325 NM,
    port 1.75 cables = 0.175 NM."""
    a_fore = a_aft = 0.305
    b_stbd, b_port = 0.325, 0.175
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    r = np.zeros_like(theta)
    for i, t in enumerate(theta):
        cos_t, sin_t = np.cos(t), np.sin(t)
        a = a_fore if cos_t >= 0 else a_aft
        b = b_stbd if sin_t >= 0 else b_port
        r[i] = (a * b) / np.sqrt((b * cos_t) ** 2 + (a * sin_t) ** 2)
    return theta, r


def _classical_goodwin(num_points=360):
    """Goodwin (1975): three-sector circular.
    Stbd (0-112.5°): 0.85 NM, Stern (112.5-247.5°): 0.45 NM,
    Port (247.5-360°): 0.70 NM."""
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    r = np.zeros_like(theta)
    for i, t in enumerate(theta):
        deg = np.degrees(t) % 360
        if deg < 112.5:
            r[i] = 0.85
        elif deg < 247.5:
            r[i] = 0.45
        else:
            r[i] = 0.70
    return theta, r


def fig3_classical_comparison():
    """Compare empirical forbidden & desired boundaries with classical models."""
    p = load_params("domain_type_CARGO.csv")

    # Mean CARGO ship length: 131 m (per-record weighted, from cssd_ps_open_sea)
    L_mean = 131.0
    L_nm = L_mean / 1852.0

    fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(7, 7))

    # Empirical boundaries
    theta, r = smooth_boundary(p["r_min"].values)
    if theta is not None:
        t, rv = closed_curve(theta, r)
        ax.plot(t, rv, color="#C62828", linewidth=2.2, linestyle="-",
                label="Empirical forbidden", zorder=5)

    theta, r = smooth_boundary(p["desired_boundary"].values)
    if theta is not None:
        t, rv = closed_curve(theta, r)
        ax.plot(t, rv, color="#222", linewidth=2.0, linestyle="--",
                label="Empirical desired", zorder=5)

    theta, r = smooth_boundary(p["R_alpha_0.50"].values)
    if theta is not None:
        t, rv = closed_curve(theta, r)
        ax.plot(t, rv, color="#8FAFC4", linewidth=1.0, linestyle="-",
                label="Empirical α = 0.50", zorder=4, alpha=0.7)

    # Classical models
    t_f, r_f = _classical_fujii(L_nm)
    t_f_c, r_f_c = closed_curve(t_f, r_f)
    ax.plot(t_f_c, r_f_c, color="#E65100", linewidth=1.8, linestyle=":",
            label=f"Fujii 1971 (L={L_mean:.0f}m)", zorder=3)

    t_c, r_c = _classical_coldwell()
    t_c_c, r_c_c = closed_curve(t_c, r_c)
    ax.plot(t_c_c, r_c_c, color="#2E7D32", linewidth=1.8, linestyle="-.",
            label="Coldwell 1983 (head-on)", zorder=3)

    t_g, r_g = _classical_goodwin()
    t_g_c, r_g_c = closed_curve(t_g, r_g)
    ax.plot(t_g_c, r_g_c, color="#6A1B9A", linewidth=1.8, linestyle="--",
            label="Goodwin 1975", zorder=3)

    draw_ship_marker(ax)
    style_polar(ax, max_r=1.5)
    ax.set_title(f"CARGO Overall vs Classical Models\n(mean L = {L_mean:.0f} m)",
                 fontsize=12, pad=25, fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), fontsize=9,
              frameon=True, fancybox=False, edgecolor="#ccc")

    fig.tight_layout()
    out = FIGURES_DIR / "05_classical_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out}")


# ======================================================================
# Main
# ======================================================================

def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("Step 05: Results Visualization")
    print("=" * 60)

    fig1_method_showcase()
    fig2_type_comparison()
    fig3_classical_comparison()

    print("\nDone!")


if __name__ == "__main__":
    main()
