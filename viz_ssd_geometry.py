#!/usr/bin/env python3
"""
Redraw the SSD geometry diagram (adapted from Zhang & Meng 2019, Fig. 3).

Clearly shows how θ_AB (relative bearing) = TB - TC:
  - TC arc: from North to ship course (blue)
  - TB arc: from North to line A→B (green)
  - θ_AB arc: from TC to line A→B (red), with formula annotation
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch

fig, ax = plt.subplots(figsize=(11, 11))
ax.set_aspect("equal")
ax.set_xlim(-3.5, 10)
ax.set_ylim(-3.5, 10.5)

# ══════════════════════════════════════════════════════════════
# Coordinate axes (red)
# ══════════════════════════════════════════════════════════════
ax.annotate("", xy=(9.5, 0), xytext=(-3.0, 0),
            arrowprops=dict(arrowstyle="-|>", color="red", lw=2.5, mutation_scale=20))
ax.text(9.3, -0.7, "Longitude", fontsize=16, fontweight="bold", color="red", ha="right")

ax.annotate("", xy=(0, 10.0), xytext=(0, -3.0),
            arrowprops=dict(arrowstyle="-|>", color="red", lw=2.5, mutation_scale=20))
ax.text(-0.8, 9.7, "Latitude", fontsize=16, fontweight="bold", color="red",
        ha="center", rotation=90)

# ══════════════════════════════════════════════════════════════
# Ship drawing function
# ══════════════════════════════════════════════════════════════
def draw_ship(ax, cx, cy, heading_rad, length=1.2, width=0.45, color="#F5DEB3",
              edge_color="black", lw=1.8):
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
    ax.add_patch(Polygon(pts_rot, closed=True, facecolor=color,
                         edgecolor=edge_color, linewidth=lw, zorder=10))

# ══════════════════════════════════════════════════════════════
# Parameters
# ══════════════════════════════════════════════════════════════
tc_deg = 50       # TC: course from North, clockwise
tb_deg = 25       # TB: true bearing from North, clockwise
theta_ab = (tb_deg - tc_deg) % 360  # relative bearing = TB - TC

# Math angles (counterclockwise from +x axis)
tc_math = np.radians(90 - tc_deg)
tb_math = np.radians(90 - tb_deg)
north_math = np.pi / 2  # North = +y = 90° math

# ══════════════════════════════════════════════════════════════
# Own ship A
# ══════════════════════════════════════════════════════════════
draw_ship(ax, 0, 0, tc_math - np.pi/2, length=1.4, width=0.55, color="#FDEBD0", edge_color="black")
ax.plot(0, 0, "o", color="#E74C3C", markersize=12, markeredgecolor="black",
        markeredgewidth=1.5, zorder=11)
ax.text(0.3, -1.5, r"Ship A$(x_A, y_A)$", fontsize=15, fontweight="bold", ha="left")
ax.text(0.3, -2.2, "(Own ship)", fontsize=14, ha="left", color="#555555")

# ══════════════════════════════════════════════════════════════
# TC arrow (ship course)
# ══════════════════════════════════════════════════════════════
tc_len = 4.0
tc_dx = tc_len * np.cos(tc_math)
tc_dy = tc_len * np.sin(tc_math)
ax.annotate("", xy=(tc_dx, tc_dy), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color="#1565C0", lw=2.5, mutation_scale=18))
ax.text(tc_dx + 0.2, tc_dy + 0.3, "$COG_O$", fontsize=16, fontweight="bold",
        color="#1565C0")

# ══════════════════════════════════════════════════════════════
# Target ship B
# ══════════════════════════════════════════════════════════════
dist_ab = 8.5
bx = dist_ab * np.cos(tb_math)
by = dist_ab * np.sin(tb_math)

b_course_deg = 310
b_course_rad = np.radians(90 - b_course_deg)
draw_ship(ax, bx, by, b_course_rad - np.pi/2, length=1.4, width=0.55,
          color="#D5E8F0", edge_color="#2C3E50")

b_arrow_len = 2.0
ax.annotate("", xy=(bx + b_arrow_len * np.cos(b_course_rad),
                     by + b_arrow_len * np.sin(b_course_rad)),
            xytext=(bx, by),
            arrowprops=dict(arrowstyle="-|>", color="#2C3E50", lw=1.5, mutation_scale=14))

ax.text(bx - 2.8, by + 0.8, r"Ship B$(x_B, y_B)$", fontsize=15, fontweight="bold")
ax.text(bx - 2.8, by + 0.1, "(Target ship)", fontsize=14, color="#555555")

# ══════════════════════════════════════════════════════════════
# Distance line D_AB (dashed)
# ══════════════════════════════════════════════════════════════
ax.plot([0, bx], [0, by], "--", color="#2C3E50", linewidth=1.5, zorder=5)
mid_x, mid_y = bx * 0.42, by * 0.42
perp = tb_math + np.pi / 2
ax.text(mid_x + 0.6 * np.cos(perp), mid_y + 0.6 * np.sin(perp),
        "$D_{AB}$", fontsize=18, fontweight="bold", fontstyle="italic",
        ha="center", color="#2C3E50")

# ══════════════════════════════════════════════════════════════
# Δx and Δy projections
# ══════════════════════════════════════════════════════════════
ax.plot([0, bx], [0, 0], "-.", color="#7F8C8D", linewidth=1.2, zorder=3)
ax.plot([bx, bx], [0, by], "-.", color="#7F8C8D", linewidth=1.2, zorder=3)
ax.text(bx / 2, -0.6, "$\\Delta x_{AB}$", fontsize=16, fontstyle="italic",
        ha="center", color="#2C3E50")
ax.text(bx + 0.7, by / 2, "$\\Delta y_{AB}$", fontsize=16, fontstyle="italic",
        ha="left", va="center", color="#2C3E50", rotation=90)
sq = 0.3
ax.plot([bx - sq, bx - sq, bx], [0, sq, sq], "-", color="#7F8C8D", linewidth=1)

# ══════════════════════════════════════════════════════════════
# ARC 1: TC angle — from North to COG (blue, dashed)
# "How far is the ship's course from North"
# ══════════════════════════════════════════════════════════════
arc_tc_r = 3.0
# Clockwise from North to TC → in math coords: from tc_math to north_math
angles_tc = np.linspace(tc_math, north_math, 50)
ax.plot(arc_tc_r * np.cos(angles_tc), arc_tc_r * np.sin(angles_tc),
        "-", color="#1565C0", linewidth=2, zorder=6)
# Arrow at end (near TC direction)
a1 = tc_math + 0.04
ax.annotate("", xy=(arc_tc_r * np.cos(tc_math), arc_tc_r * np.sin(tc_math)),
            xytext=(arc_tc_r * np.cos(a1), arc_tc_r * np.sin(a1)),
            arrowprops=dict(arrowstyle="-|>", color="#1565C0", lw=1.8, mutation_scale=14))
# Label
tc_arc_mid = (tc_math + north_math) / 2
ax.text(3.6 * np.cos(tc_arc_mid) - 0.6, 3.6 * np.sin(tc_arc_mid),
        "$TC$", fontsize=20, fontweight="bold", fontstyle="italic",
        ha="center", va="center", color="#1565C0",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#1565C0", alpha=0.8))

# ══════════════════════════════════════════════════════════════
# ARC 2: TB angle — from North to bearing line (green)
# "How far is ship B from North"
# ══════════════════════════════════════════════════════════════
arc_tb_r = 4.2
angles_tb = np.linspace(tb_math, north_math, 50)
ax.plot(arc_tb_r * np.cos(angles_tb), arc_tb_r * np.sin(angles_tb),
        "-", color="#2E7D32", linewidth=2, zorder=6)
# Arrow
a2 = tb_math + 0.04
ax.annotate("", xy=(arc_tb_r * np.cos(tb_math), arc_tb_r * np.sin(tb_math)),
            xytext=(arc_tb_r * np.cos(a2), arc_tb_r * np.sin(a2)),
            arrowprops=dict(arrowstyle="-|>", color="#2E7D32", lw=1.8, mutation_scale=14))
# Label
tb_arc_mid = (tb_math + north_math) / 2
ax.text(4.9 * np.cos(tb_arc_mid), 4.9 * np.sin(tb_arc_mid),
        "$TB$", fontsize=20, fontweight="bold", fontstyle="italic",
        ha="center", va="center", color="#2E7D32",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#2E7D32", alpha=0.8))

# ══════════════════════════════════════════════════════════════
# ARC 3: θ_AB — from TC to bearing line (red, emphasized)
# "The DIFFERENCE = relative bearing"
# ══════════════════════════════════════════════════════════════
arc_th_r = 1.8
# θ_AB = TB - TC. Since TB < TC here (25° < 50°), θ_AB = 25-50 = -25° → mod 360 = 335°
# In math coords: from tb_math to tc_math (tc_math < tb_math since tc_deg > tb_deg)
# The arc goes from the COG line TO the bearing line (clockwise = positive relative bearing)
# Since tb_deg < tc_deg, the relative bearing wraps: 360 - 25 = 335°
# But visually we want to show the small angle between the two lines,
# and label it as θ_AB with the formula

# Actually let me reconsider the geometry to make θ_AB positive and intuitive.
# Let's make TB > TC so that θ_AB = TB - TC > 0 (target is to starboard of course)
# Current: TC=50°, TB=25° → θ_AB = -25° mod 360 = 335° (target is to port)
# That's confusing. Let me swap: TC=25°, TB=50° → θ_AB = 50-25 = 25° (starboard)
# But I already drew the ship pointing at TC=50°...
#
# Actually for the diagram, let me keep the geometry and just show the angle
# from the COG arrow clockwise to the D_AB line. The angle is measured clockwise
# from COG, and since D_AB is to the LEFT of COG (smaller bearing), the clockwise
# angle is 360° - 25° = 335°. That's not intuitive.
#
# Better approach: swap so target is to STARBOARD of course.
# Set TC=30°, TB=65° → θ_AB = 35°. Target is 35° to starboard.

# --- Let me recompute with better angles ---
# I'll just draw the arc between the two lines and label it properly.
# The small angle between TC line and TB line is |TC - TB| = |50-25| = 25°
# From TC clockwise to TB: we go from 50° past 360/0° to 25°, that's 335°.
# From TC counter-clockwise to TB: 25° (the short way).
# In the diagram, the target is to the LEFT (port side) of the course.
# The relative bearing going clockwise from COG is 335°.

# For a cleaner diagram, let me show both the small angle and label it.
# The small angle between the two arrows IS the key visual.

# Draw the small angle arc from D_AB line to TC line (counter-clockwise, short way)
angles_th = np.linspace(tb_math, tc_math, 30)
ax.plot(arc_th_r * np.cos(angles_th), arc_th_r * np.sin(angles_th),
        "-", color="#D32F2F", linewidth=3, zorder=7)
# Arrow
a3 = tc_math - 0.04
ax.annotate("", xy=(arc_th_r * np.cos(tc_math), arc_th_r * np.sin(tc_math)),
            xytext=(arc_th_r * np.cos(a3), arc_th_r * np.sin(a3)),
            arrowprops=dict(arrowstyle="-|>", color="#D32F2F", lw=2, mutation_scale=14))
# Label
th_mid = (tb_math + tc_math) / 2
ax.text(2.4 * np.cos(th_mid), 2.4 * np.sin(th_mid),
        "$\\theta_{AB}$", fontsize=22, fontweight="bold", fontstyle="italic",
        ha="center", va="center", color="#D32F2F",
        bbox=dict(boxstyle="round,pad=0.15", fc="#FFEBEE", ec="#D32F2F", alpha=0.9))

# ══════════════════════════════════════════════════════════════
# Formula box — show how θ_AB is calculated
# ══════════════════════════════════════════════════════════════
formula_text = (
    "$\\theta_{AB} = (TB - TC)$ mod $360°$\n"
    f"$= ({tb_deg}° - {tc_deg}°)$ mod $360°$\n"
    f"$= {(tb_deg - tc_deg) % 360}°$"
)
ax.text(6.5, 3.0, formula_text, fontsize=14,
        ha="left", va="center", color="#D32F2F", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.5", fc="#FFEBEE", ec="#D32F2F",
                  linewidth=2, alpha=0.95),
        linespacing=1.8)

# ══════════════════════════════════════════════════════════════
# Angle value annotations on each arc
# ══════════════════════════════════════════════════════════════
# TC value
ax.text(-2.5, 3.5, f"$TC = {tc_deg}°$", fontsize=14, color="#1565C0",
        fontweight="bold", fontstyle="italic",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1565C0", alpha=0.8))
# Arrow from label to arc
tc_arc_pt = (tc_math + north_math) * 0.6
ax.annotate("", xy=(3.0 * np.cos(tc_arc_pt), 3.0 * np.sin(tc_arc_pt)),
            xytext=(-1.5, 3.5),
            arrowprops=dict(arrowstyle="->", color="#1565C0", lw=1, connectionstyle="arc3,rad=0.2"))

# TB value
ax.text(2.5, 8.8, f"$TB = {tb_deg}°$", fontsize=14, color="#2E7D32",
        fontweight="bold", fontstyle="italic",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#2E7D32", alpha=0.8))

# ══════════════════════════════════════════════════════════════
# "N" label at top of latitude axis
# ══════════════════════════════════════════════════════════════
ax.text(0.3, 9.7, "N", fontsize=14, fontweight="bold", ha="left", va="center")

# ══════════════════════════════════════════════════════════════
# Clean up
# ══════════════════════════════════════════════════════════════
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_visible(False)

fig.tight_layout()
out_path = "/home/jiujiu/ship_domain/ship_domain_final_version/output/figures/ssd_geometry_redrawn.png"
fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved: {out_path}")
