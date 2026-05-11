"""
Background concept figures for the paper Section 2.

Generates three publication-quality figures:
  (a) SSD and CSSD concept illustration
  (b) α-domain construction with KDE inset
  (c) Relative bearing and sector definition

Output: output/figures/background_*.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Arc, Wedge
import numpy as np
from pathlib import Path

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "dejavuserif"

FIGURE_DIR = Path("output/figures")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ======================================================================
# Helper: draw a ship icon (simplified triangle)
# ======================================================================
def draw_ship(ax, x, y, heading_deg, size=0.3, color="black", label=None, label_offset=(0, -0.4)):
    """Draw a simplified ship icon (triangle) at (x,y) pointing in heading_deg."""
    heading_rad = np.radians(heading_deg)
    # Triangle vertices: bow, port-stern, starboard-stern
    bow = np.array([x + size * np.sin(heading_rad), y + size * np.cos(heading_rad)])
    port = np.array([x - size * 0.35 * np.cos(heading_rad) - size * 0.6 * np.sin(heading_rad),
                     y + size * 0.35 * np.sin(heading_rad) - size * 0.6 * np.cos(heading_rad)])
    stbd = np.array([x + size * 0.35 * np.cos(heading_rad) - size * 0.6 * np.sin(heading_rad),
                     y - size * 0.35 * np.sin(heading_rad) - size * 0.6 * np.cos(heading_rad)])
    triangle = plt.Polygon([bow, port, stbd], closed=True, fc=color, ec="black", lw=1.2, zorder=5)
    ax.add_patch(triangle)
    if label:
        ax.text(x + label_offset[0], y + label_offset[1], label,
                fontsize=11, ha="center", va="top", fontweight="bold", zorder=6)


def draw_dashed_circle(ax, cx, cy, r, **kwargs):
    circle = plt.Circle((cx, cy), r, fill=False, **kwargs)
    ax.add_patch(circle)


# ======================================================================
# Figure 1: SSD and CSSD concept (per-sector)
# ======================================================================
def fig_ssd_cssd():
    """
    Two spatial panels showing per-sector SSD at t1 and CSSD at t2.
    Based on Zhang & Meng (2019) Fig. 4, with sector boundaries added.
    Panel (a): SSD per sector at t1 — one sector has two targets, nearest is SSD.
    Panel (b): Targets moved at t2 — CSSD per sector = min SSD over time.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for ax, title in [(ax1, "(a) Ship safety distance at time $t_1$"),
                       (ax2, "(b) Critical ship safety distance at time $t_2$")]:
        ax.set_xlim(-4.5, 4.5)
        ax.set_ylim(-4.5, 4.5)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=13, pad=15)

        # Faint sector lines (24 sectors of 15 deg)
        for s in range(24):
            rad = np.radians(s * 15)
            ax.plot([0, 4.0 * np.sin(rad)], [0, 4.0 * np.cos(rad)],
                    color="#E8E8E8", lw=0.4, zorder=0)

        # l(theta) circle
        draw_dashed_circle(ax, 0, 0, 4.0, ls=":", lw=1.5, color="gray", alpha=0.5)
        ax.text(2.9, 2.9, "$l(\\theta)$", fontsize=11, color="gray")

    # === Panel (a): t1 — per-sector SSD ===
    draw_ship(ax1, 0, 0, 0, size=0.4, color="#2196F3", label="Own ship", label_offset=(0, -0.6))

    # Highlight sector 2 (30-45 deg) — will contain two targets
    w = Wedge((0, 0), 4.0, 90 - 45, 90 - 30,
              fc="#FFF3E0", ec="#FF8F00", lw=1.0, alpha=0.35, zorder=0)
    ax1.add_patch(w)
    ax1.text(2.6, 3.5, "sector $s{=}2$", fontsize=9, color="#E65100", fontweight="bold")

    # Target ships at t1: T1 and T2 in same sector (s=2), T3 in different sector
    # Sector 2 = relative bearing 30-45 deg
    # rb_to_xy: x = d*sin(rb), y = d*cos(rb)
    targets_t1 = [
        (3.0 * np.sin(np.radians(35)), 3.0 * np.cos(np.radians(35)), 225, "Target 1"),  # sector 2, far
        (1.5 * np.sin(np.radians(40)), 1.5 * np.cos(np.radians(40)), 210, "Target 2"),  # sector 2, near
        (-2.5, 1.5, 135, "Target 3"),  # port side (sector ~19)
    ]

    dists_t1 = []
    for tx, ty, th, name in targets_t1:
        draw_ship(ax1, tx, ty, th, size=0.3, color="#E53935")
        d = np.sqrt(tx**2 + ty**2)
        dists_t1.append((d, name, tx, ty))
        # Distance line
        ax1.plot([0, tx], [0, ty], "k--", lw=1.0, alpha=0.5, zorder=1)

    # Label distances
    for d, name, tx, ty in dists_t1:
        mx, my = tx * 0.5, ty * 0.5
        ax1.annotate("$d^{t_1}$" + f" = {d:.1f}",
                     xy=(mx, my), fontsize=9.5,
                     ha="center", va="center",
                     bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5),
                     zorder=4)
        ax1.text(tx, ty + 0.45, name, fontsize=9, ha="center", color="#C62828", zorder=6)

    # SSD per sector: highlight nearest in sector 2 (Target 2), and Target 3 in its sector
    # Sector 2: Target 2 is nearest
    t2_d, _, t2_x, t2_y = dists_t1[1]
    ax1.plot([0, t2_x], [0, t2_y], color="#1565C0", lw=2.5, zorder=3)
    # Sector ~19: Target 3 is only one
    t3_d, _, t3_x, t3_y = dists_t1[2]
    ax1.plot([0, t3_x], [0, t3_y], color="#1565C0", lw=2.5, zorder=3)

    # "not nearest" annotation for Target 1 (farther in same sector)
    t1_d, _, t1_x, t1_y = dists_t1[0]
    ax1.annotate("not nearest\nin sector",
                 xy=(t1_x * 0.6, t1_y * 0.6), fontsize=7.5,
                 ha="center", color="#888888", style="italic", zorder=6)

    ax1.text(0.2, -3.8,
             f"SSD($\\theta_2, t_1$) = {t2_d:.1f}    SSD($\\theta_{{19}}, t_1$) = {t3_d:.1f}",
             fontsize=10.5, ha="center", color="#1565C0", fontweight="bold",
             bbox=dict(fc="#E3F2FD", ec="#1565C0", pad=4, boxstyle="round,pad=0.3"))

    # === Panel (b): t2 — targets moved, CSSD = min SSD over time ===
    draw_ship(ax2, 0, 0, 0, size=0.4, color="#2196F3", label="Own ship", label_offset=(0, -0.6))

    # Same sector highlight
    w2 = Wedge((0, 0), 4.0, 90 - 45, 90 - 30,
               fc="#FFF3E0", ec="#FF8F00", lw=1.0, alpha=0.35, zorder=0)
    ax2.add_patch(w2)

    # Targets at t2: moved positions
    targets_t2 = [
        (0.6 * np.sin(np.radians(38)), 0.6 * np.cos(np.radians(38)), 210, "Target 1"),  # sector 2, now closest
        (2.5 * np.sin(np.radians(55)), 2.5 * np.cos(np.radians(55)), 180, "Target 2"),  # moved to sector 3
        (-1.8, 0.5, 100, "Target 3"),  # port side, moved closer
    ]

    dists_t2 = []
    for tx, ty, th, name in targets_t2:
        draw_ship(ax2, tx, ty, th, size=0.3, color="#E53935")
        d = np.sqrt(tx**2 + ty**2)
        dists_t2.append((d, name, tx, ty))
        ax2.plot([0, tx], [0, ty], "k--", lw=1.0, alpha=0.5, zorder=1)

    for d, name, tx, ty in dists_t2:
        mx, my = tx * 0.5, ty * 0.5
        ax2.annotate("$d^{t_2}$" + f" = {d:.1f}",
                     xy=(mx, my), fontsize=9.5,
                     ha="center", va="center",
                     bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5),
                     zorder=4)
        ax2.text(tx, ty + 0.45, name, fontsize=9, ha="center", color="#C62828", zorder=6)

    # CSSD: for sector 2, min over time = min(SSD(t1)=1.5, SSD(t2)=0.6) = 0.6
    t1_t2_d, _, t1_t2_x, t1_t2_y = dists_t2[0]  # Target 1 at t2, now nearest in sector 2
    ax2.plot([0, t1_t2_x], [0, t1_t2_y], color="#C62828", lw=2.5, zorder=3)

    ax2.annotate("CSSD($\\theta_2$)", xy=(t1_t2_x * 0.55, t1_t2_y * 0.55),
                 fontsize=12, fontweight="bold", color="#C62828",
                 ha="center", va="bottom",
                 bbox=dict(fc="#FFEBEE", ec="#C62828", pad=3, boxstyle="round,pad=0.3"),
                 zorder=7)

    # Target 3 sector CSSD
    t3_t2_d, _, t3_t2_x, t3_t2_y = dists_t2[2]
    ax2.plot([0, t3_t2_x], [0, t3_t2_y], color="#C62828", lw=2.5, zorder=3)

    ax2.text(0.2, -3.8,
             "CSSD($\\theta$) = min$_t$ SSD($\\theta, t$)\n"
             f"CSSD($\\theta_2$) = min({t2_d:.1f}, {t1_t2_d:.1f}) = {t1_t2_d:.1f}",
             fontsize=10.5, ha="center", color="#C62828", fontweight="bold",
             bbox=dict(fc="#FFEBEE", ec="#C62828", pad=4, boxstyle="round,pad=0.3"))

    plt.tight_layout()
    path = FIGURE_DIR / "background_ssd_cssd.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {path}")


# ======================================================================
# Figure 2: α-domain illustration with KDE inset
# ======================================================================
def fig_alpha_domain():
    """
    Polar plot showing α-domain concept:
    - Forbidden boundary (r_min)
    - Desired boundary (r*)
    - α-contours (α=0.5, 0.9)
    - KDE inset for one sector showing δ, PDF, and CDF quantile inversion
    Similar to Zhang & Meng (2019) Fig. 2.
    """
    fig = plt.figure(figsize=(14, 7))

    # --- Left: Polar α-domain ---
    ax_polar = fig.add_axes([0.02, 0.05, 0.48, 0.88], projection="polar")
    ax_polar.set_theta_zero_location("N")
    ax_polar.set_theta_direction(-1)

    theta = np.linspace(0, 2 * np.pi, 360)

    # --- FIXED: Fourier interpolation for smooth ship-domain shape ---
    # Exactly matches r_bow (theta=0), r_stbd (theta=pi/2),
    # r_stern (theta=pi), r_port (theta=3pi/2)
    def domain_shape(r_bow, r_stern, r_port, r_stbd):
        """Smooth ship-domain shape via Fourier interpolation of 4 cardinal radii."""
        r_avg = (r_bow + r_stern + r_port + r_stbd) / 4
        a1 = (r_bow - r_stern) / 2          # fore-aft asymmetry
        b1 = (r_stbd - r_port) / 2          # port-starboard asymmetry
        a2 = (r_bow + r_stern - r_port - r_stbd) / 4  # elongation
        return r_avg + a1 * np.cos(theta) + b1 * np.sin(theta) + a2 * np.cos(2 * theta)

    # --- FIXED: port > starboard (COLREGS asymmetry), bow >> stern ---
    r_forbidden = domain_shape(0.35, 0.15, 0.25, 0.20)
    r_desired   = domain_shape(0.65, 0.35, 0.50, 0.40)
    r_alpha50   = domain_shape(0.90, 0.55, 0.72, 0.60)
    r_alpha90   = domain_shape(1.30, 0.80, 1.05, 0.88)

    # Fill regions with colors
    ax_polar.fill(theta, r_alpha90, color="#FFCDD2", alpha=0.3, zorder=1)
    ax_polar.fill(theta, r_alpha50, color="#FFF9C4", alpha=0.4, zorder=2)
    ax_polar.fill(theta, r_desired, color="#C8E6C9", alpha=0.4, zorder=3)
    ax_polar.fill(theta, r_forbidden, color="#BBDEFB", alpha=0.5, zorder=4)

    # Draw boundaries
    ax_polar.plot(theta, r_forbidden, color="#1565C0", lw=2.5, ls="--",
                  label="Forbidden boundary ($\\alpha=0$)", zorder=5)
    ax_polar.plot(theta, r_desired, color="#2E7D32", lw=2.5,
                  label="Desired boundary ($r^*$)", zorder=5)
    ax_polar.plot(theta, r_alpha50, color="#F57F17", lw=2.0,
                  label="$\\alpha = 0.5$", zorder=5)
    ax_polar.plot(theta, r_alpha90, color="#C62828", lw=2.0,
                  label="$\\alpha = 0.9$", zorder=5)

    # Own ship marker
    ax_polar.plot(0, 0, "k^", markersize=10, zorder=10)

    # Annotate r_min and δ(θ) on one sector (e.g., ~40°)
    theta_anno = np.radians(40)
    r_min_at = np.interp(theta_anno, theta, r_forbidden)
    r_des_at = np.interp(theta_anno, theta, r_desired)
    r_90_at = np.interp(theta_anno, theta, r_alpha90)

    # Arrow for r_min
    ax_polar.annotate("", xy=(theta_anno, r_min_at), xytext=(theta_anno, 0),
                      arrowprops=dict(arrowstyle="<->", color="#1565C0", lw=1.8),
                      zorder=8)
    ax_polar.text(theta_anno + 0.06, r_min_at * 0.45, "$r_{\\min}(\\theta)$",
                  fontsize=11, color="#1565C0", fontweight="bold", zorder=9)

    # Arrow for δ(θ)
    ax_polar.annotate("", xy=(theta_anno, r_90_at), xytext=(theta_anno, r_min_at),
                      arrowprops=dict(arrowstyle="<->", color="#C62828", lw=1.8),
                      zorder=8)
    ax_polar.text(theta_anno + 0.08, (r_min_at + r_90_at) / 2, "$\\delta(\\theta)$",
                  fontsize=11, color="#C62828", fontweight="bold", zorder=9)

    # Sector line
    ax_polar.plot([theta_anno, theta_anno], [0, r_90_at * 1.15],
                  color="gray", lw=0.8, ls=":", zorder=1)

    # θ label
    arc_r = 0.12
    ax_polar.annotate("$\\theta$", xy=(theta_anno * 0.5, arc_r + 0.03),
                      fontsize=12, color="black", zorder=9)

    # Zone labels (curved text approximation — place at fixed positions)
    ax_polar.text(np.radians(200), r_forbidden.mean() * 0.5, "Forbidden\nzone",
                  fontsize=8.5, ha="center", va="center", color="#0D47A1",
                  style="italic", zorder=9)
    ax_polar.text(np.radians(160), (r_forbidden.mean() + r_desired.mean()) * 0.5,
                  "Desired\nzone", fontsize=8.5, ha="center", va="center",
                  color="#1B5E20", style="italic", zorder=9)

    ax_polar.set_ylim(0, 1.6)
    ax_polar.set_rticks([0.3, 0.6, 0.9, 1.2])
    ax_polar.set_rlabel_position(135)
    ax_polar.tick_params(labelsize=9)
    ax_polar.set_title("(a) $\\alpha$-domain", fontsize=13, pad=20)
    ax_polar.legend(loc="upper left", bbox_to_anchor=(-0.15, -0.08),
                    fontsize=9.5, ncol=2, framealpha=0.9)

    # --- Right: KDE inset for one sector ---
    ax_kde = fig.add_axes([0.55, 0.12, 0.42, 0.78])

    # Simulated δ data for one sector (shifted exponential-like)
    np.random.seed(42)
    delta_data = np.random.gamma(2.5, 0.15, 800)
    delta_data = delta_data[delta_data < 1.5]

    from scipy.stats import gaussian_kde
    kde = gaussian_kde(delta_data, bw_method="scott")
    x = np.linspace(0, 1.2, 500)
    pdf = kde(x)

    # PDF
    ax_kde.fill_between(x, pdf, alpha=0.15, color="#1565C0")
    ax_kde.plot(x, pdf, color="#1565C0", lw=2.5, label="KDE: $\\hat{f}_{\\delta(\\theta)}(x)$")

    # Histogram
    ax_kde.hist(delta_data, bins=35, density=True, alpha=0.25, color="gray",
                edgecolor="white", zorder=1, label="CSSD data ($\\delta$)")

    # CDF quantile lines
    dx = x[1] - x[0]
    cdf = np.cumsum(pdf) * dx
    cdf /= cdf[-1]

    alpha_levels = [(0.5, "#F57F17", "$\\alpha=0.5$"),
                    (0.9, "#C62828", "$\\alpha=0.9$")]

    for alpha, color, label_text in alpha_levels:
        idx = np.searchsorted(cdf, alpha)
        d_alpha = x[min(idx, len(x) - 1)]
        ax_kde.axvline(d_alpha, color=color, ls="--", lw=2, alpha=0.85)
        ax_kde.annotate(f"{label_text}\n$\\delta_\\alpha$ = {d_alpha:.2f}",
                        xy=(d_alpha, pdf[min(idx, len(pdf)-1)] * 0.6),
                        xytext=(d_alpha + 0.12, pdf[min(idx, len(pdf)-1)] * 0.6 + 0.3),
                        fontsize=10, color=color, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=color, lw=1.5),
                        zorder=8)

    # --- FIXED: Desired boundary annotation ---
    peak_idx = np.argmax(pdf)
    ax_kde.plot(x[peak_idx], pdf[peak_idx], "o", color="#2E7D32",
                markersize=10, zorder=9)
    ax_kde.annotate("Desired boundary ($r^*$)",
                    xy=(x[peak_idx], pdf[peak_idx]),
                    xytext=(x[peak_idx] + 0.2, pdf[peak_idx] + 0.2),
                    fontsize=10, color="#2E7D32", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#2E7D32", lw=1.5),
                    zorder=8)

    # r_min annotation
    ax_kde.annotate("$r_{\\min}$\n(forbidden)", xy=(0, 0),
                    xytext=(0.08, pdf.max() * 0.85),
                    fontsize=10, color="#1565C0", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#1565C0", lw=1.5),
                    zorder=8)

    # Domain boundary formula
    ax_kde.text(0.95, 0.95,
                "$R_\\alpha(\\theta) = r_{\\min}(\\theta) + \\delta_\\alpha(\\theta)$\n"
                "where $\\int_0^{\\delta_\\alpha} f_{\\delta(\\theta)}(\\omega)\\,d\\omega = \\alpha$",
                transform=ax_kde.transAxes, fontsize=11,
                va="top", ha="right",
                bbox=dict(fc="#FFF8E1", ec="#F57F17", pad=6, boxstyle="round,pad=0.4"),
                zorder=10)

    ax_kde.set_xlabel("$\\delta(\\theta) = r(\\theta) - r_{\\min}(\\theta)$ (NM)", fontsize=12)
    ax_kde.set_ylabel("Probability density", fontsize=12)
    ax_kde.set_title("(b) KDE of shifted CSSD and $\\alpha$-boundary determination",
                     fontsize=13, pad=12)
    ax_kde.legend(fontsize=10, loc="upper right", framealpha=0.9)
    ax_kde.set_xlim(-0.02, 1.2)
    ax_kde.set_ylim(bottom=0)
    ax_kde.grid(True, alpha=0.2)
    ax_kde.tick_params(labelsize=10)

    path = FIGURE_DIR / "background_alpha_domain.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {path}")


# ======================================================================
# Figure 3: Relative bearing and sector definition
# ======================================================================
def fig_bearing_sectors():
    """
    Shows:
    - Own ship at center with COG arrow
    - Target ship at some position
    - True bearing (TB), relative bearing (θ_rel)
    - 24 sectors of 15° each around own ship
    Similar to Chen et al. (2024) Fig. 3.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5))

    # === Panel (a): Bearing definition ===
    ax = ax1
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3.5, 4.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) True bearing and relative bearing", fontsize=13, pad=15)

    # Own ship
    own_x, own_y = 0, 0
    own_cog = 30  # COG = 30° (NE)

    draw_ship(ax, own_x, own_y, own_cog, size=0.45, color="#2196F3")
    ax.text(own_x - 0.7, own_y - 0.5, "Own ship\n$(x_A, y_A)$",
            fontsize=11, ha="center", fontweight="bold")

    # Target ship
    tgt_x, tgt_y = 2.0, 2.5
    tgt_cog = 270
    draw_ship(ax, tgt_x, tgt_y, tgt_cog, size=0.35, color="#E53935")
    ax.text(tgt_x + 0.5, tgt_y + 0.4, "Target ship\n$(x_B, y_B)$",
            fontsize=11, ha="center", color="#C62828", fontweight="bold")

    # North arrow
    ax.annotate("N", xy=(0, 3.5), xytext=(0, 2.5),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=2),
                fontsize=13, fontweight="bold", ha="center", va="bottom")

    # COG arrow (from own ship)
    cog_rad = np.radians(own_cog)
    cog_len = 2.2
    cog_dx = cog_len * np.sin(cog_rad)
    cog_dy = cog_len * np.cos(cog_rad)
    ax.annotate("", xy=(own_x + cog_dx, own_y + cog_dy), xytext=(own_x, own_y),
                arrowprops=dict(arrowstyle="-|>", color="#1565C0", lw=2.5, ls="--"))
    ax.text(own_x + cog_dx + 0.3, own_y + cog_dy, "COG",
            fontsize=11, color="#1565C0", fontweight="bold")

    # Distance line (own to target)
    ax.plot([own_x, tgt_x], [own_y, tgt_y], "k-", lw=1.5, zorder=2)
    mx, my = (own_x + tgt_x) / 2, (own_y + tgt_y) / 2
    ax.text(mx + 0.3, my - 0.1, "$D_{AB}$", fontsize=12, fontweight="bold")

    # True bearing arc (from North to line OS→TS)
    tb_angle = np.degrees(np.arctan2(tgt_x - own_x, tgt_y - own_y))  # degrees from N
    arc_r = 1.2
    tb_start_mpl = 90  # North
    tb_end_mpl = 90 - tb_angle  # clockwise
    arc_angles = np.linspace(np.radians(tb_end_mpl), np.radians(tb_start_mpl), 50)
    arc_x = own_x + arc_r * np.cos(arc_angles)
    arc_y = own_y + arc_r * np.sin(arc_angles)
    ax.plot(arc_x, arc_y, color="#333333", lw=1.5, zorder=3)
    # TB label
    tb_mid = (tb_start_mpl + tb_end_mpl) / 2
    ax.text(own_x + (arc_r + 0.25) * np.cos(np.radians(tb_mid)),
            own_y + (arc_r + 0.25) * np.sin(np.radians(tb_mid)),
            "TB", fontsize=12, fontweight="bold", ha="center", va="center")

    # Relative bearing arc (from COG to line OS→TS)
    cog_mpl = 90 - own_cog
    arc_r2 = 0.8
    rb_angle = tb_angle - own_cog  # relative bearing
    rb_end_mpl = 90 - tb_angle
    arc_angles2 = np.linspace(np.radians(rb_end_mpl), np.radians(cog_mpl), 50)
    arc_x2 = own_x + arc_r2 * np.cos(arc_angles2)
    arc_y2 = own_y + arc_r2 * np.sin(arc_angles2)
    ax.plot(arc_x2, arc_y2, color="#C62828", lw=2, zorder=3)
    rb_mid = (cog_mpl + rb_end_mpl) / 2
    ax.text(own_x + (arc_r2 + 0.3) * np.cos(np.radians(rb_mid)),
            own_y + (arc_r2 + 0.3) * np.sin(np.radians(rb_mid)),
            "$\\theta_{rel}$", fontsize=13, fontweight="bold", color="#C62828",
            ha="center", va="center")

    # Δx, Δy annotations
    ax.plot([own_x, tgt_x], [own_y, own_y], ":", color="gray", lw=1)
    ax.plot([tgt_x, tgt_x], [own_y, tgt_y], ":", color="gray", lw=1)
    ax.text((own_x + tgt_x) / 2, own_y - 0.25, "$\\Delta x_{AB}$",
            fontsize=10, ha="center", color="gray")
    ax.text(tgt_x + 0.35, (own_y + tgt_y) / 2, "$\\Delta y_{AB}$",
            fontsize=10, ha="center", color="gray")

    # Formula box
    ax.text(-3.3, -2.5,
            "$\\mathrm{TB} = \\arctan2(\\sin\\Delta\\lambda \\cos\\varphi_B,\\;"
            "\\cos\\varphi_A \\sin\\varphi_B - \\sin\\varphi_A \\cos\\varphi_B \\cos\\Delta\\lambda)$\n\n"
            "$\\theta_{rel} = (\\mathrm{TB} - \\mathrm{COG}) \\; \\mathrm{mod} \\; 360°$",
            fontsize=9.5, va="top",
            bbox=dict(fc="#F5F5F5", ec="#999999", pad=6, boxstyle="round,pad=0.4"))

    # === Panel (b): 24 sectors ===
    ax = ax2
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3.5, 3.8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(b) 24 bearing sectors ($15°$ each)", fontsize=13, pad=15)

    # Draw 24 sector wedges
    sector_r = 2.8
    sector_colors_map = {
        0: "#E3F2FD",   # bow
        6: "#FFF3E0",   # starboard
        12: "#F3E5F5",  # stern
        18: "#E8F5E9",  # port
    }

    for s in range(24):
        angle_start = s * 15  # relative bearing start
        mpl_start = 90 - angle_start - 15
        color = sector_colors_map.get(s, "#FAFAFA")
        wedge = Wedge((0, 0), sector_r, mpl_start, mpl_start + 15,
                      fc=color, ec="#AAAAAA", lw=0.8, alpha=0.7, zorder=1)
        ax.add_patch(wedge)

    # Sector lines
    for s in range(24):
        angle = np.radians(s * 15)
        x_end = sector_r * np.sin(angle)
        y_end = sector_r * np.cos(angle)
        ax.plot([0, x_end], [0, y_end], color="#AAAAAA", lw=0.6, zorder=2)

    # Label key sectors
    key_labels = {
        0: ("Bow\n$s=0$", "#1565C0"),
        6: ("Starboard\n$s=6$", "#E65100"),
        12: ("Stern\n$s=12$", "#6A1B9A"),
        18: ("Port\n$s=18$", "#2E7D32"),
    }
    for s, (label, color) in key_labels.items():
        mid_angle = np.radians(s * 15 + 7.5)
        label_r = sector_r + 0.5
        lx = label_r * np.sin(mid_angle)
        ly = label_r * np.cos(mid_angle)
        ax.text(lx, ly, label, fontsize=10, ha="center", va="center",
                color=color, fontweight="bold")

    # Degree labels on outer ring (every 90°)
    for deg in [0, 90, 180, 270]:
        r_label = sector_r + 0.15
        lx = r_label * np.sin(np.radians(deg))
        ly = r_label * np.cos(np.radians(deg))
        ax.text(lx, ly, f"{deg}°", fontsize=10, ha="center", va="center",
                fontweight="bold", color="#333333")

    # Own ship marker
    draw_ship(ax, 0, 0, 0, size=0.35, color="#2196F3")

    # Highlight one sector (e.g., sector 2: 30°-45°)
    mpl_start_h = 90 - 30 - 15
    wedge_h = Wedge((0, 0), sector_r, mpl_start_h, mpl_start_h + 15,
                    fc="#FFCDD2", ec="#C62828", lw=2.0, alpha=0.7, zorder=3)
    ax.add_patch(wedge_h)
    mid_h = np.radians(37.5)
    ax.text(1.8 * np.sin(mid_h), 1.8 * np.cos(mid_h), "$s=2$",
            fontsize=11, ha="center", va="center", color="#C62828", fontweight="bold")

    # Sector formula
    ax.text(-3.3, -3.0,
            "$s = \\lfloor \\theta_{rel} \\,/\\, 15° \\rfloor$\n"
            "$s \\in \\{0, 1, ..., 23\\}$",
            fontsize=11, va="top",
            bbox=dict(fc="#F5F5F5", ec="#999999", pad=6, boxstyle="round,pad=0.4"))

    plt.tight_layout()
    path = FIGURE_DIR / "background_bearing_sectors.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {path}")


# ======================================================================
# Main
# ======================================================================
if __name__ == "__main__":
    print("Generating background concept figures...")
    fig_ssd_cssd()
    fig_alpha_domain()
    fig_bearing_sectors()
    print("Done!")
