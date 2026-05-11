"""
Bearing and sector assignment explanation figure — v2.

Panel (a): SSD geometry style (coordinate axes, Ship A/B, Δx/Δy, arcs)
Panel (b): 24 bearing sectors (unchanged from v1)

Output: output/figures/bearing_sector_assignment_v2.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Polygon as MplPolygon
import numpy as np
from pathlib import Path

from plot_style import apply_style
apply_style()

FIGURE_DIR = Path("output/figures")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ── Ship drawing helpers ─────────────────────────────────────────
def draw_ship_hull(ax, cx, cy, heading_rad, length=1.2, width=0.45,
                   color="#F5DEB3", edge_color="black", lw=1.8):
    """Detailed hull shape (from viz_ssd_geometry)."""
    bow = length * 0.5
    stern = -length * 0.5
    hw = width / 2
    pts_local = np.array([
        [-hw, stern], [-hw, bow * 0.3], [-hw * 0.3, bow * 0.85],
        [0, bow], [hw * 0.3, bow * 0.85], [hw, bow * 0.3],
        [hw, stern], [-hw, stern],
    ])
    cos_h, sin_h = np.cos(heading_rad), np.sin(heading_rad)
    rot = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
    pts_rot = pts_local @ rot.T
    pts_rot[:, 0] += cx
    pts_rot[:, 1] += cy
    ax.add_patch(MplPolygon(pts_rot, closed=True, facecolor=color,
                            edgecolor=edge_color, linewidth=lw, zorder=10))


def draw_ship_triangle(ax, x, y, heading_deg, size=0.3, color="black",
                       label=None, label_offset=(0, -0.4), label_fontsize=11,
                       label_color="black"):
    """Simple triangle ship (for panel b)."""
    heading_rad = np.radians(heading_deg)
    bow = np.array([x + size * np.sin(heading_rad),
                    y + size * np.cos(heading_rad)])
    port = np.array([x - size * 0.35 * np.cos(heading_rad)
                        - size * 0.6 * np.sin(heading_rad),
                     y + size * 0.35 * np.sin(heading_rad)
                        - size * 0.6 * np.cos(heading_rad)])
    stbd = np.array([x + size * 0.35 * np.cos(heading_rad)
                        - size * 0.6 * np.sin(heading_rad),
                     y - size * 0.35 * np.sin(heading_rad)
                        - size * 0.6 * np.cos(heading_rad)])
    triangle = plt.Polygon([bow, port, stbd], closed=True,
                           fc=color, ec="black", lw=1.2, zorder=5)
    ax.add_patch(triangle)
    if label:
        ax.text(x + label_offset[0], y + label_offset[1], label,
                fontsize=label_fontsize, ha="center", va="top",
                fontweight="bold", color=label_color, zorder=6)


def _nav_to_mpl(nav_deg):
    return 90 - nav_deg


def _draw_angle_arc(ax, cx, cy, r, start_deg, end_deg, color="black",
                    lw=1.5, n=80, zorder=3, ls="-"):
    angles = np.linspace(np.radians(start_deg), np.radians(end_deg), n)
    xs = cx + r * np.cos(angles)
    ys = cy + r * np.sin(angles)
    ax.plot(xs, ys, color=color, lw=lw, zorder=zorder, ls=ls)


def _arc_arrow_tip(ax, cx, cy, r, angle_mpl_deg, direction="ccw",
                   color="black", size=0.15):
    a = np.radians(angle_mpl_deg)
    if direction == "ccw":
        tx, ty = -np.sin(a), np.cos(a)
    else:
        tx, ty = np.sin(a), -np.cos(a)
    px = cx + r * np.cos(a)
    py = cy + r * np.sin(a)
    nx, ny = np.cos(a), np.sin(a)
    b1 = (px - size * tx + size * 0.3 * nx,
          py - size * ty + size * 0.3 * ny)
    b2 = (px - size * tx - size * 0.3 * nx,
          py - size * ty - size * 0.3 * ny)
    tri = plt.Polygon([(px, py), b1, b2], closed=True,
                       fc=color, ec=color, lw=0.5, zorder=8)
    ax.add_patch(tri)


# ══════════════════════════════════════════════════════════════════
def generate_figure():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    # ==============================================================
    # Panel (a): SSD geometry style
    # ==============================================================
    ax = ax1
    ax.set_aspect("equal")
    ax.set_xlim(-3.5, 10)
    ax.set_ylim(-3.5, 10.5)
    ax.set_title("(a) True bearing, COG, and relative bearing",
                 fontsize=13, pad=12)

    # ── Coordinate axes (dark gray) ─────────────────────────────
    ax.annotate("", xy=(9.5, 0), xytext=(-3.0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=2.0,
                                mutation_scale=18))
    ax.text(9.3, -0.7, "Longitude", fontsize=13, fontweight="bold",
            color="#333333", ha="right")

    ax.annotate("", xy=(0, 10.0), xytext=(0, -3.0),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=2.0,
                                mutation_scale=18))
    ax.text(-0.8, 9.7, "Latitude", fontsize=13, fontweight="bold",
            color="#333333", ha="center", rotation=90)

    # ── Parameters ───────────────────────────────────────────────
    tc_deg = 50
    tb_deg = 25
    theta_ab = (tb_deg - tc_deg) % 360

    tc_math = np.radians(90 - tc_deg)
    tb_math = np.radians(90 - tb_deg)
    north_math = np.pi / 2

    # ── Own ship A (blue, matching panel b) ────────────────────
    draw_ship_hull(ax, 0, 0, tc_math - np.pi/2, length=1.4, width=0.55,
                   color="#BBDEFB", edge_color="#1565C0")
    ax.plot(0, 0, "o", color="#1565C0", markersize=10, markeredgecolor="black",
            markeredgewidth=1.5, zorder=11)
    ax.text(0.3, -1.5, r"Ship A$(x_A, y_A)$", fontsize=13, fontweight="bold",
            ha="left", color="#1565C0")
    ax.text(0.3, -2.2, "(Own ship)", fontsize=12, ha="left", color="#1565C0")

    # ── TC / COG arrow ───────────────────────────────────────────
    tc_len = 4.0
    tc_dx = tc_len * np.cos(tc_math)
    tc_dy = tc_len * np.sin(tc_math)
    ax.annotate("", xy=(tc_dx, tc_dy), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#1565C0", lw=2.5,
                                mutation_scale=18))
    ax.text(tc_dx + 0.2, tc_dy + 0.3, "$COG_O$", fontsize=14,
            fontweight="bold", color="#1565C0")

    # ── Target ship B (red, matching panel b) ──────────────────
    dist_ab = 8.5
    bx = dist_ab * np.cos(tb_math)
    by = dist_ab * np.sin(tb_math)
    b_course_deg = 310
    b_course_rad = np.radians(90 - b_course_deg)
    draw_ship_hull(ax, bx, by, b_course_rad - np.pi/2, length=1.4,
                   width=0.55, color="#FFCDD2", edge_color="#C62828")
    b_arrow_len = 2.0
    ax.annotate("", xy=(bx + b_arrow_len * np.cos(b_course_rad),
                         by + b_arrow_len * np.sin(b_course_rad)),
                xytext=(bx, by),
                arrowprops=dict(arrowstyle="-|>", color="#C62828", lw=1.5,
                                mutation_scale=14))
    ax.text(bx - 3.0, by + 0.9, r"Ship B$(x_B, y_B)$", fontsize=13,
            fontweight="bold", color="#C62828")
    ax.text(bx - 3.0, by + 0.2, "(Target ship)", fontsize=12,
            color="#C62828")

    # ── Distance line D_AB ───────────────────────────────────────
    ax.plot([0, bx], [0, by], "--", color="#666666", linewidth=1.5, zorder=5)
    mid_x, mid_y = bx * 0.35, by * 0.35
    perp = tb_math + np.pi / 2
    ax.text(mid_x + 0.7 * np.cos(perp), mid_y + 0.7 * np.sin(perp),
            "$D_{AB}$", fontsize=15, fontweight="bold", fontstyle="italic",
            ha="center", color="#666666")

    # ── Δx, Δy projections ───────────────────────────────────────
    ax.plot([0, bx], [0, 0], "-.", color="#AAAAAA", linewidth=1.2, zorder=3)
    ax.plot([bx, bx], [0, by], "-.", color="#AAAAAA", linewidth=1.2, zorder=3)
    ax.text(bx / 2, -0.6, "$\\Delta x_{AB}$", fontsize=13,
            fontstyle="italic", ha="center", color="#666666")
    ax.text(bx + 0.7, by / 2, "$\\Delta y_{AB}$", fontsize=13,
            fontstyle="italic", ha="left", va="center", color="#666666",
            rotation=90)
    sq = 0.3
    ax.plot([bx - sq, bx - sq, bx], [0, sq, sq], "-", color="#AAAAAA",
            linewidth=1)

    # ── Arc 1: TC (blue) — North → COG ──────────────────────────
    arc_tc_r = 3.0
    angles_tc = np.linspace(tc_math, north_math, 50)
    ax.plot(arc_tc_r * np.cos(angles_tc), arc_tc_r * np.sin(angles_tc),
            "-", color="#1565C0", linewidth=2, zorder=6)
    a1 = tc_math + 0.04
    ax.annotate("", xy=(arc_tc_r * np.cos(tc_math),
                         arc_tc_r * np.sin(tc_math)),
                xytext=(arc_tc_r * np.cos(a1), arc_tc_r * np.sin(a1)),
                arrowprops=dict(arrowstyle="-|>", color="#1565C0", lw=1.8,
                                mutation_scale=14))
    # No TC box on the arc — only the "TC = 50°" callout below is used

    # ── Arc 2: TB (green) — North → bearing line ────────────────
    arc_tb_r = 4.2
    angles_tb = np.linspace(tb_math, north_math, 50)
    ax.plot(arc_tb_r * np.cos(angles_tb), arc_tb_r * np.sin(angles_tb),
            "-", color="#2E7D32", linewidth=2, zorder=6)
    a2 = tb_math + 0.04
    ax.annotate("", xy=(arc_tb_r * np.cos(tb_math),
                         arc_tb_r * np.sin(tb_math)),
                xytext=(arc_tb_r * np.cos(a2), arc_tb_r * np.sin(a2)),
                arrowprops=dict(arrowstyle="-|>", color="#2E7D32", lw=1.8,
                                mutation_scale=14))
    tb_arc_mid = (tb_math + north_math) / 2
    ax.text(4.9 * np.cos(tb_arc_mid), 4.9 * np.sin(tb_arc_mid),
            "$TB$", fontsize=18, fontweight="bold", fontstyle="italic",
            ha="center", va="center", color="#2E7D32",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#2E7D32",
                      alpha=0.8))

    # ── Arc 3: θ_AB (red) — TC → TB ─────────────────────────────
    arc_th_r = 1.8
    angles_th = np.linspace(tb_math, tc_math, 30)
    ax.plot(arc_th_r * np.cos(angles_th), arc_th_r * np.sin(angles_th),
            "-", color="#C62828", linewidth=3, zorder=7)
    a3 = tc_math - 0.04
    ax.annotate("", xy=(arc_th_r * np.cos(tc_math),
                         arc_th_r * np.sin(tc_math)),
                xytext=(arc_th_r * np.cos(a3), arc_th_r * np.sin(a3)),
                arrowprops=dict(arrowstyle="-|>", color="#C62828", lw=2,
                                mutation_scale=14))
    th_mid = (tb_math + tc_math) / 2
    ax.text(2.4 * np.cos(th_mid), 2.4 * np.sin(th_mid),
            "$\\theta_{AB}$", fontsize=20, fontweight="bold",
            fontstyle="italic", ha="center", va="center", color="#C62828",
            bbox=dict(boxstyle="round,pad=0.15", fc="#FFEBEE", ec="#C62828",
                      alpha=0.9))

    # ── Angle value labels ───────────────────────────────────────
    ax.text(-3.0, 4.5, f"$TC = {tc_deg}°$", fontsize=12, color="#1565C0",
            fontweight="bold", fontstyle="italic",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1565C0",
                      alpha=0.8))
    tc_arc_pt = (tc_math + north_math) * 0.55
    ax.annotate("", xy=(3.0 * np.cos(tc_arc_pt), 3.0 * np.sin(tc_arc_pt)),
                xytext=(-2.0, 4.5),
                arrowprops=dict(arrowstyle="->", color="#1565C0", lw=1,
                                connectionstyle="arc3,rad=0.3"))

    # TB label — aligned with arrow start
    ax.text(bx + 1.5, by + 2.0, f"$TB = {tb_deg}°$", fontsize=12,
            color="#2E7D32", fontweight="bold", fontstyle="italic",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#2E7D32",
                      alpha=0.8))
    # Arrow from TB label to TB arc
    ax.annotate("", xy=(arc_tb_r * np.cos(tb_arc_mid),
                         arc_tb_r * np.sin(tb_arc_mid)),
                xytext=(bx + 1.5, by + 1.7),
                arrowprops=dict(arrowstyle="->", color="#2E7D32", lw=1,
                                connectionstyle="arc3,rad=-0.3"))

    # ── Formula box ──────────────────────────────────────────────
    formula_text = (
        "$\\theta_{AB} = (TB - TC)$ mod $360°$\n"
        f"$= ({tb_deg}° - {tc_deg}°)$ mod $360°$\n"
        f"$= {theta_ab}°$"
    )
    ax.text(6.5, 3.0, formula_text, fontsize=12, ha="left", va="center",
            color="#C62828", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.5", fc="#FFEBEE", ec="#C62828",
                      linewidth=2, alpha=0.95),
            linespacing=1.8)

    # ── "N" label ────────────────────────────────────────────────
    ax.text(0.3, 9.7, "N", fontsize=14, fontweight="bold", ha="left",
            va="center")

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # ==============================================================
    # Panel (b): 24 bearing sectors  (unchanged from v1)
    # ==============================================================
    ax = ax2
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-4.5, 5.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(b) 24 bearing sectors (15$\\degree$ each)",
                 fontsize=13, pad=12)

    sector_r = 3.4

    for s in range(24):
        angle_start_nav = s * 15
        mpl_start = _nav_to_mpl(angle_start_nav + 15)
        mpl_extent = 15
        wedge = Wedge((0, 0), sector_r, mpl_start, mpl_start + mpl_extent,
                      fc="#F5F5F5", ec="#AAAAAA", lw=0.8, alpha=0.7, zorder=1)
        ax.add_patch(wedge)

    for s in range(24):
        angle_nav = s * 15
        angle_rad = np.radians(angle_nav)
        x_end = sector_r * np.sin(angle_rad)
        y_end = sector_r * np.cos(angle_rad)
        ax.plot([0, x_end], [0, y_end], color="#BBBBBB", lw=0.6, zorder=2)

    for s in range(24):
        mid_nav = s * 15 + 7.5
        mid_rad = np.radians(mid_nav)
        label_r = sector_r * 0.82
        lx = label_r * np.sin(mid_rad)
        ly = label_r * np.cos(mid_rad)
        ax.text(lx, ly, str(s), fontsize=8.5, ha="center", va="center",
                color="#666666", zorder=4)

    draw_ship_triangle(ax, 0, 0, 0, size=0.40, color="#2196F3")
    ax.text(0, -0.70, "Own ship", fontsize=9.5, ha="center",
            fontweight="bold", color="#1565C0")

    # Sector 22 (330°–345°) matches panel (a): θ_AB = 335°
    target_sector = 22
    tgt_rb_nav = target_sector * 15 + 7.5   # 337.5°
    tgt_dist_s = sector_r * 0.60

    mpl_start_h = _nav_to_mpl(target_sector * 15 + 15)
    wedge_h = Wedge((0, 0), sector_r, mpl_start_h, mpl_start_h + 15,
                    fc="#FFCDD2", ec="#C62828", lw=2.2, alpha=0.8, zorder=3)
    ax.add_patch(wedge_h)

    tgt_rad = np.radians(tgt_rb_nav)
    tgt_x2 = tgt_dist_s * np.sin(tgt_rad)
    tgt_y2 = tgt_dist_s * np.cos(tgt_rad)
    # Target heading ~310° to match panel (a) Ship B course
    draw_ship_triangle(ax, tgt_x2, tgt_y2, 310, size=0.28, color="#E53935")

    ax.annotate("", xy=(tgt_x2, tgt_y2), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#C62828",
                                lw=1.8, ls="-"), zorder=4)

    ax.text(tgt_x2 + 0.2, tgt_y2 + 0.35, "Target ship",
            fontsize=10.5, ha="center", color="#C62828", fontweight="bold",
            zorder=6)

    ax.annotate("$s = 22$\n($330\\degree$ to $345\\degree$)",
                xy=(tgt_x2 * 0.5, tgt_y2 * 0.5),
                xytext=(tgt_x2 - 2.5, tgt_y2 + 1.0),
                fontsize=10.5, ha="center", va="center", color="#C62828",
                fontweight="bold",
                bbox=dict(fc="#FFEBEE", ec="#C62828", pad=4,
                          boxstyle="round,pad=0.3"),
                arrowprops=dict(arrowstyle="->", color="#C62828", lw=1.5),
                zorder=7)

    # θ_rel arc: from bow (0°) clockwise all the way to 337.5°
    # Draw the arc as a large sweep
    arc_r_p2 = 1.3
    _draw_angle_arc(ax, 0, 0, arc_r_p2,
                    _nav_to_mpl(tgt_rb_nav), _nav_to_mpl(0),
                    color="#C62828", lw=2.0)
    _arc_arrow_tip(ax, 0, 0, arc_r_p2, _nav_to_mpl(tgt_rb_nav),
                   direction="ccw", color="#C62828", size=0.12)
    # Label at ~170° nav (roughly opposite side of the arc)
    rb_label_nav = 180
    rb_label_mpl = _nav_to_mpl(rb_label_nav)
    ax.text((arc_r_p2 + 0.45) * np.cos(np.radians(rb_label_mpl)),
            (arc_r_p2 + 0.45) * np.sin(np.radians(rb_label_mpl)),
            "$\\theta_{rel}$",
            fontsize=12, ha="center", va="center", color="#C62828",
            fontweight="bold", zorder=6)

    ax.text(-4.3, -3.8,
            "$s = \\lfloor\\, \\theta_{rel}\\, /\\, 15\\degree \\,\\rfloor"
            " = \\lfloor\\, 335\\degree / 15\\degree \\,\\rfloor = 22$"
            ",  $s \\in \\{0, 1, \\ldots, 23\\}$",
            fontsize=10, va="top", ha="left",
            bbox=dict(fc="#F5F5F5", ec="#999999", pad=6,
                      boxstyle="round,pad=0.4"))

    # ── Save ─────────────────────────────────────────────────────
    plt.tight_layout(w_pad=2.0)
    out_path = FIGURE_DIR / "bearing_sector_assignment_v2.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    generate_figure()
