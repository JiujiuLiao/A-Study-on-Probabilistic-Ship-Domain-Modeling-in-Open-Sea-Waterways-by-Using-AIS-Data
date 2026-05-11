"""
Bearing and sector assignment explanation figure for the ship domain paper.

Two-panel figure:
  Left:  True Bearing, COG, and Relative Bearing with concrete example
  Right: 24 bearing sectors with labels and target ship sector assignment

Output: paper/img/bearing_sector_assignment.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
import numpy as np
from pathlib import Path

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "dejavuserif"

FIGURE_DIR = Path("paper/img")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def draw_ship(ax, x, y, heading_deg, size=0.3, color="black",
              label=None, label_offset=(0, -0.4), label_fontsize=11,
              label_color="black"):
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


def _nav_to_mpl(nav_deg):
    """Convert navigation angle (0=N, CW) to matplotlib angle (0=E, CCW)."""
    return 90 - nav_deg


def generate_figure():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5))

    # ==================================================================
    # Panel (a): True Bearing, COG, and Relative Bearing
    # ==================================================================
    ax = ax1
    ax.set_xlim(-4.5, 5.5)
    ax.set_ylim(-3.5, 5.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) True bearing, COG, and relative bearing",
                 fontsize=13, pad=12)

    own_x, own_y = 0.0, 0.0
    own_cog = 30
    draw_ship(ax, own_x, own_y, own_cog, size=0.50, color="#2196F3")
    ax.text(own_x - 1.2, own_y - 0.6, "Own ship",
            fontsize=11, ha="center", fontweight="bold", color="#1565C0")
    ax.text(own_x - 1.2, own_y - 1.1, "$( \\phi_1,\\, \\lambda_1 )$",
            fontsize=10, ha="center", color="#1565C0")

    tb_desired = 75
    tgt_dist_plot = 4.0
    tgt_x = tgt_dist_plot * np.sin(np.radians(tb_desired))
    tgt_y = tgt_dist_plot * np.cos(np.radians(tb_desired))
    tgt_cog = 250
    draw_ship(ax, tgt_x, tgt_y, tgt_cog, size=0.35, color="#E53935")
    ax.text(tgt_x + 0.15, tgt_y + 0.55, "Target ship",
            fontsize=11, ha="center", fontweight="bold", color="#C62828")
    ax.text(tgt_x + 0.15, tgt_y + 1.05, "$( \\phi_2,\\, \\lambda_2 )$",
            fontsize=10, ha="center", color="#C62828")

    # True North arrow
    north_len = 4.8
    ax.annotate("", xy=(own_x, own_y + north_len),
                xytext=(own_x, own_y),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=2.0))
    ax.text(own_x - 0.15, own_y + north_len + 0.15, "N",
            fontsize=14, fontweight="bold", ha="right", va="bottom")

    # COG arrow
    cog_rad = np.radians(own_cog)
    cog_len = 4.0
    cog_dx = cog_len * np.sin(cog_rad)
    cog_dy = cog_len * np.cos(cog_rad)
    ax.annotate("", xy=(own_x + cog_dx, own_y + cog_dy),
                xytext=(own_x, own_y),
                arrowprops=dict(arrowstyle="-|>", color="#1565C0",
                                lw=2.5, ls="--"))
    ax.text(own_x + cog_dx + 0.15, own_y + cog_dy + 0.25,
            "COG", fontsize=11.5, color="#1565C0", fontweight="bold")

    # Line from own ship to target (bearing line)
    ax.annotate("", xy=(tgt_x, tgt_y),
                xytext=(own_x, own_y),
                arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.5))

    # --- Angle arcs ---

    # True Bearing arc: North → TB (clockwise)
    tb_mpl_north = 90.0
    tb_mpl_target = _nav_to_mpl(tb_desired)
    arc_r_tb = 2.2
    _draw_angle_arc(ax, own_x, own_y, arc_r_tb,
                    tb_mpl_target, tb_mpl_north,
                    color="#333333", lw=2.0)
    _arc_arrow_tip(ax, own_x, own_y, arc_r_tb, tb_mpl_target,
                   direction="ccw", color="#333333", size=0.14)
    tb_mid_mpl = _nav_to_mpl(tb_desired / 2)
    lbl_r_tb = arc_r_tb + 0.35
    ax.text(own_x + lbl_r_tb * np.cos(np.radians(tb_mid_mpl)),
            own_y + lbl_r_tb * np.sin(np.radians(tb_mid_mpl)),
            f"TB = {tb_desired}$\\degree$",
            fontsize=11.5, ha="center", va="center", fontweight="bold",
            color="#333333",
            bbox=dict(fc="white", ec="#999999", alpha=0.92, pad=2,
                      boxstyle="round,pad=0.2"))

    # COG arc: North → COG (clockwise)
    cog_mpl = _nav_to_mpl(own_cog)
    arc_r_cog = 3.2
    _draw_angle_arc(ax, own_x, own_y, arc_r_cog,
                    cog_mpl, tb_mpl_north,
                    color="#1565C0", lw=1.8, ls="--")
    _arc_arrow_tip(ax, own_x, own_y, arc_r_cog, cog_mpl,
                   direction="ccw", color="#1565C0", size=0.13)
    cog_mid_mpl = _nav_to_mpl(own_cog / 2)
    lbl_r_cog = arc_r_cog + 0.40
    ax.text(own_x + lbl_r_cog * np.cos(np.radians(cog_mid_mpl)),
            own_y + lbl_r_cog * np.sin(np.radians(cog_mid_mpl)),
            f"COG = {own_cog}$\\degree$",
            fontsize=11, ha="center", va="center", fontweight="bold",
            color="#1565C0",
            bbox=dict(fc="white", ec="#1565C0", alpha=0.92, pad=2,
                      boxstyle="round,pad=0.2"))

    # Relative Bearing arc: COG → TB (clockwise)
    rel_bearing = (tb_desired - own_cog) % 360  # = 45
    arc_r_rb = 1.4
    _draw_angle_arc(ax, own_x, own_y, arc_r_rb,
                    tb_mpl_target, cog_mpl,
                    color="#C62828", lw=2.5)
    _arc_arrow_tip(ax, own_x, own_y, arc_r_rb, tb_mpl_target,
                   direction="ccw", color="#C62828", size=0.12)
    rb_mid_nav = own_cog + rel_bearing / 2
    rb_mid_mpl = _nav_to_mpl(rb_mid_nav)
    lbl_r_rb = arc_r_rb + 0.45
    ax.text(own_x + lbl_r_rb * np.cos(np.radians(rb_mid_mpl)),
            own_y + lbl_r_rb * np.sin(np.radians(rb_mid_mpl)),
            "$\\theta_{rel}$" + f" = TB $-$ COG\n= {rel_bearing:.0f}$\\degree$",
            fontsize=11, ha="center", va="center", fontweight="bold",
            color="#C62828",
            bbox=dict(fc="#FFEBEE", ec="#C62828", alpha=0.95, pad=3,
                      boxstyle="round,pad=0.3"))

    # Distance label (SSD)
    mx = (own_x + tgt_x) / 2 + 0.4
    my = (own_y + tgt_y) / 2 - 0.35
    ax.text(mx, my, "$d$", fontsize=12, fontweight="bold",
            ha="center", va="center",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))

    # Formula box — consistent with paper Eqs. (5)-(6)
    ax.text(-4.3, -2.5,
            "TB = atan2($\\sin\\Delta\\lambda \\cdot \\cos\\phi_2$,\n"
            "       $\\cos\\phi_1 \\sin\\phi_2 - \\sin\\phi_1 \\cos\\phi_2 \\cos\\Delta\\lambda$)\n\n"
            "$\\theta_{rel} = (\\mathrm{TB} - \\mathrm{COG})$  mod  $360\\degree$",
            fontsize=9.5, va="top", ha="left", linespacing=1.3,
            bbox=dict(fc="#F5F5F5", ec="#999999", pad=6,
                      boxstyle="round,pad=0.4"))

    # ==================================================================
    # Panel (b): 24 sectors with target assignment
    # ==================================================================
    ax = ax2
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-4.5, 5.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(b) 24 bearing sectors (15$\\degree$ each)",
                 fontsize=13, pad=12)

    sector_r = 3.4

    sector_colors_map = {
        0:  "#BBDEFB",   # bow
        6:  "#FFE0B2",   # starboard beam
        12: "#E1BEE7",   # stern
        18: "#C8E6C9",   # port beam
    }

    for s in range(24):
        angle_start_nav = s * 15
        mpl_start = _nav_to_mpl(angle_start_nav + 15)
        mpl_extent = 15
        fc = sector_colors_map.get(s, "#F5F5F5")
        wedge = Wedge((0, 0), sector_r, mpl_start, mpl_start + mpl_extent,
                      fc=fc, ec="#AAAAAA", lw=0.8, alpha=0.7, zorder=1)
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
        fs = 8.5
        fc = "#666666"
        if s in sector_colors_map:
            fs = 9.5
            fc = "#333333"
        ax.text(lx, ly, str(s), fontsize=fs, ha="center", va="center",
                color=fc, zorder=4)

    # Cardinal direction labels
    key_labels = {
        0:   ("Bow\n(0$\\degree$)",       "#1565C0"),
        90:  ("Starboard\n(90$\\degree$)", "#E65100"),
        180: ("Stern\n(180$\\degree$)",    "#6A1B9A"),
        270: ("Port\n(270$\\degree$)",     "#2E7D32"),
    }
    for deg, (label, color) in key_labels.items():
        rad = np.radians(deg)
        lr = sector_r + 0.75
        lx = lr * np.sin(rad)
        ly = lr * np.cos(rad)
        ax.text(lx, ly, label, fontsize=10.5, ha="center", va="center",
                color=color, fontweight="bold", zorder=6)

    # Own ship at center
    draw_ship(ax, 0, 0, 0, size=0.40, color="#2196F3")
    ax.text(0, -0.70, "Own ship", fontsize=9.5, ha="center",
            fontweight="bold", color="#1565C0")

    # Highlight sector 3 (45-60 deg)
    target_sector = 3
    tgt_rb_nav = target_sector * 15 + 7.5
    tgt_dist_s = sector_r * 0.60

    mpl_start_h = _nav_to_mpl(target_sector * 15 + 15)
    wedge_h = Wedge((0, 0), sector_r, mpl_start_h, mpl_start_h + 15,
                    fc="#FFCDD2", ec="#C62828", lw=2.2, alpha=0.8, zorder=3)
    ax.add_patch(wedge_h)

    tgt_rad = np.radians(tgt_rb_nav)
    tgt_x2 = tgt_dist_s * np.sin(tgt_rad)
    tgt_y2 = tgt_dist_s * np.cos(tgt_rad)
    draw_ship(ax, tgt_x2, tgt_y2, 210, size=0.28, color="#E53935")

    ax.annotate("", xy=(tgt_x2, tgt_y2), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#C62828",
                                lw=1.8, ls="-"), zorder=4)

    ax.text(tgt_x2 + 0.65, tgt_y2 + 0.30, "Target",
            fontsize=10.5, ha="center", color="#C62828", fontweight="bold",
            zorder=6)

    ax.annotate("$s = 3$\n(45$\\degree$\u201360$\\degree$)",
                xy=(tgt_x2 * 0.5, tgt_y2 * 0.5),
                xytext=(tgt_x2 + 2.0, tgt_y2 + 0.8),
                fontsize=10.5, ha="center", va="center", color="#C62828",
                fontweight="bold",
                bbox=dict(fc="#FFEBEE", ec="#C62828", pad=4,
                          boxstyle="round,pad=0.3"),
                arrowprops=dict(arrowstyle="->", color="#C62828", lw=1.5),
                zorder=7)

    # Relative bearing arc in sector diagram
    arc_r_p2 = 1.3
    _draw_angle_arc(ax, 0, 0, arc_r_p2,
                    _nav_to_mpl(tgt_rb_nav), _nav_to_mpl(0),
                    color="#C62828", lw=2.0)
    _arc_arrow_tip(ax, 0, 0, arc_r_p2, _nav_to_mpl(tgt_rb_nav),
                   direction="ccw", color="#C62828", size=0.12)
    rb_mid2_mpl = _nav_to_mpl(tgt_rb_nav / 2)
    ax.text((arc_r_p2 + 0.35) * np.cos(np.radians(rb_mid2_mpl)),
            (arc_r_p2 + 0.35) * np.sin(np.radians(rb_mid2_mpl)),
            "$\\theta_{rel}$",
            fontsize=12, ha="center", va="center", color="#C62828",
            fontweight="bold", zorder=6)

    # Sector formula box
    ax.text(-4.3, -3.8,
            "$s = \\lfloor\\, \\theta_{rel}\\, /\\, 15\\degree \\,\\rfloor$"
            ",  $s \\in \\{0, 1, \\ldots, 23\\}$",
            fontsize=10.5, va="top", ha="left",
            bbox=dict(fc="#F5F5F5", ec="#999999", pad=6,
                      boxstyle="round,pad=0.4"))

    plt.tight_layout(w_pad=2.0)
    out_path = FIGURE_DIR / "bearing_sector_assignment.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    generate_figure()
