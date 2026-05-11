#!/usr/bin/env python3
"""
Generate a conceptual diagram for SSD / CSSD / relative bearing.

Shows:
  - Own ship at center with COG arrow
  - Two target ships at different bearings/distances
  - True bearing, relative bearing, distance annotations
  - 24 sectors (faint)
  - North arrow
  - Clear geometric relationship between all quantities
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Arc, Wedge
from matplotlib.lines import Line2D

fig, axes = plt.subplots(1, 2, figsize=(18, 9))

# ══════════════════════════════════════════════════════════════
# Panel (a): SSD concept — own ship, targets, bearings, sectors
# ══════════════════════════════════════════════════════════════
ax = axes[0]
ax.set_aspect("equal")
ax.set_xlim(-2.8, 2.8)
ax.set_ylim(-2.8, 2.8)
ax.set_title("(a) Ship Safety Distance and Relative Bearing", fontsize=13, fontweight="bold", pad=15)

# --- Draw 24 sectors (faint) ---
for i in range(24):
    angle = i * 15
    rad = np.radians(90 - angle)  # convert bearing to math angle
    x_end = 2.6 * np.cos(rad)
    y_end = 2.6 * np.sin(rad)
    ax.plot([0, x_end], [0, y_end], color="#E0E0E0", linewidth=0.4, zorder=1)

# Sector labels for key directions
for angle, label in [(0, "0°\n(Bow)"), (90, "90°\n(Stbd)"), (180, "180°\n(Stern)"), (270, "270°\n(Port)")]:
    rad = np.radians(90 - angle)
    x = 2.55 * np.cos(rad)
    y = 2.55 * np.sin(rad)
    ax.text(x, y, label, ha="center", va="center", fontsize=8, color="#757575", fontweight="bold")

# Distance rings
for r in [0.5, 1.0, 1.5, 2.0]:
    circle = plt.Circle((0, 0), r, fill=False, linestyle="--", color="#BDBDBD",
                         linewidth=0.6, zorder=1)
    ax.add_patch(circle)
    ax.text(r + 0.05, -0.12, f"{r}", fontsize=7, color="#9E9E9E")

# 2.0 NM search radius (emphasized)
search_circle = plt.Circle((0, 0), 2.0, fill=False, linestyle="-", color="#42A5F5",
                            linewidth=1.5, alpha=0.5, zorder=1)
ax.add_patch(search_circle)
ax.text(1.3, -1.55, "$d_{max}$ = 2.0 NM", fontsize=9, color="#1565C0", fontstyle="italic")

# --- Own ship at center ---
# Ship body (triangle pointing up-right to show COG)
own_cog_deg = 30  # COG = 30° from North
own_cog_rad = np.radians(90 - own_cog_deg)

# Ship triangle
ship_size = 0.18
ship_angles = [own_cog_rad, own_cog_rad + np.radians(140), own_cog_rad - np.radians(140)]
ship_x = [ship_size * 1.5 * np.cos(a) for a in ship_angles]
ship_y = [ship_size * 1.5 * np.sin(a) for a in ship_angles]
ship_x.append(ship_x[0])
ship_y.append(ship_y[0])
ax.fill(ship_x, ship_y, color="#D32F2F", zorder=10)
ax.text(0.15, -0.35, "Own Ship $O$", fontsize=11, fontweight="bold", color="#D32F2F",
        ha="center")

# COG arrow
cog_len = 1.2
cog_dx = cog_len * np.cos(own_cog_rad)
cog_dy = cog_len * np.sin(own_cog_rad)
ax.annotate("", xy=(cog_dx, cog_dy), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color="#D32F2F", lw=2.5, mutation_scale=18),
            zorder=9)
ax.text(cog_dx + 0.15, cog_dy + 0.15, "$COG_O$", fontsize=11, color="#D32F2F", fontweight="bold")

# North arrow (top)
ax.annotate("", xy=(0, 2.5), xytext=(0, 2.0),
            arrowprops=dict(arrowstyle="-|>", color="black", lw=2, mutation_scale=15))
ax.text(0, 2.6, "N", fontsize=12, ha="center", va="bottom", fontweight="bold")

# --- Target Ship T1 (starboard bow) ---
t1_bearing = 75  # true bearing
t1_dist = 1.3
t1_rad = np.radians(90 - t1_bearing)
t1_x = t1_dist * np.cos(t1_rad)
t1_y = t1_dist * np.sin(t1_rad)

# T1 ship triangle
t1_cog = 250  # heading roughly towards own ship
t1_cog_rad = np.radians(90 - t1_cog)
t1_angles = [t1_cog_rad, t1_cog_rad + np.radians(140), t1_cog_rad - np.radians(140)]
t1_sx = [t1_x + 0.12 * 1.5 * np.cos(a) for a in t1_angles]
t1_sy = [t1_y + 0.12 * 1.5 * np.sin(a) for a in t1_angles]
t1_sx.append(t1_sx[0])
t1_sy.append(t1_sy[0])
ax.fill(t1_sx, t1_sy, color="#1565C0", zorder=10)
ax.text(t1_x + 0.25, t1_y + 0.15, "$T_1$", fontsize=12, fontweight="bold", color="#1565C0")

# Distance line O -> T1
ax.plot([0, t1_x], [0, t1_y], color="#1565C0", linewidth=1.5, linestyle="-", zorder=5)
# Distance label
mid_x, mid_y = t1_x / 2, t1_y / 2
ax.text(mid_x + 0.15, mid_y + 0.1, f"$d_1$ = {t1_dist} NM", fontsize=10,
        color="#1565C0", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1565C0", alpha=0.9))

# True bearing arc (from North to T1)
arc_r = 0.7
theta1 = 90 - t1_bearing  # math angle of T1
theta2 = 90  # North = 90° in math coords
# Draw arc from North clockwise to T1 bearing
arc_angles = np.linspace(np.radians(theta1), np.radians(theta2), 30)
arc_x = arc_r * np.cos(arc_angles)
arc_y = arc_r * np.sin(arc_angles)
ax.plot(arc_x, arc_y, color="#616161", linewidth=1.5, zorder=6)
# Label
arc_mid_angle = np.radians((theta1 + theta2) / 2)
ax.text(0.85 * np.cos(arc_mid_angle), 0.85 * np.sin(arc_mid_angle),
        f"$B_1={t1_bearing}°$", fontsize=9, color="#616161", ha="center",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))

# Relative bearing arc (from COG to T1)
rel_bearing_1 = (t1_bearing - own_cog_deg) % 360
arc_r2 = 0.45
theta_cog = 90 - own_cog_deg
arc_angles2 = np.linspace(np.radians(min(theta1, theta_cog)), np.radians(max(theta1, theta_cog)), 20)
arc_x2 = arc_r2 * np.cos(arc_angles2)
arc_y2 = arc_r2 * np.sin(arc_angles2)
ax.plot(arc_x2, arc_y2, color="#E65100", linewidth=2, zorder=6)
arc_mid2 = np.radians((theta1 + theta_cog) / 2)
ax.text(0.6 * np.cos(arc_mid2) + 0.1, 0.6 * np.sin(arc_mid2) - 0.05,
        f"$B_{{r,1}}={rel_bearing_1}°$", fontsize=9, color="#E65100", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", fc="#FFF3E0", ec="#E65100", alpha=0.9))

# --- Target Ship T2 (port quarter) ---
t2_bearing = 320  # true bearing
t2_dist = 0.8
t2_rad = np.radians(90 - t2_bearing)
t2_x = t2_dist * np.cos(t2_rad)
t2_y = t2_dist * np.sin(t2_rad)

t2_cog = 100
t2_cog_rad = np.radians(90 - t2_cog)
t2_angles = [t2_cog_rad, t2_cog_rad + np.radians(140), t2_cog_rad - np.radians(140)]
t2_sx = [t2_x + 0.12 * 1.5 * np.cos(a) for a in t2_angles]
t2_sy = [t2_y + 0.12 * 1.5 * np.sin(a) for a in t2_angles]
t2_sx.append(t2_sx[0])
t2_sy.append(t2_sy[0])
ax.fill(t2_sx, t2_sy, color="#2E7D32", zorder=10)
ax.text(t2_x - 0.4, t2_y + 0.2, "$T_2$", fontsize=12, fontweight="bold", color="#2E7D32")

# Distance line O -> T2
ax.plot([0, t2_x], [0, t2_y], color="#2E7D32", linewidth=1.5, linestyle="-", zorder=5)
mid_x2, mid_y2 = t2_x / 2, t2_y / 2
ax.text(mid_x2 - 0.35, mid_y2, f"$d_2$ = {t2_dist} NM", fontsize=10,
        color="#2E7D32", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#2E7D32", alpha=0.9))

# Relative bearing for T2
rel_bearing_2 = (t2_bearing - own_cog_deg) % 360
ax.text(t2_x - 0.4, t2_y - 0.25, f"$B_{{r,2}}={rel_bearing_2}°$", fontsize=9,
        color="#E65100", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", fc="#FFF3E0", ec="#E65100", alpha=0.9))

# Highlight the sector T1 falls in
sector_t1 = int(rel_bearing_1 // 15)
sec_start = own_cog_deg + sector_t1 * 15
sec_end = own_cog_deg + (sector_t1 + 1) * 15
# Wedge in bearing convention
wedge_start = 90 - sec_end  # math angle
wedge_end = 90 - sec_start
wedge = Wedge((0, 0), 2.0, wedge_start, wedge_end, facecolor="#E3F2FD",
              edgecolor="#42A5F5", linewidth=1, alpha=0.4, zorder=0)
ax.add_patch(wedge)
ax.text(1.7 * np.cos(np.radians((wedge_start + wedge_end) / 2)),
        1.7 * np.sin(np.radians((wedge_start + wedge_end) / 2)),
        f"Sector {sector_t1}", fontsize=8, color="#1565C0", ha="center",
        fontweight="bold")

# Remove axes
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_visible(False)

# ══════════════════════════════════════════════════════════════
# Panel (b): How CSSD builds the domain shape
# ══════════════════════════════════════════════════════════════
ax = axes[1]
ax.set_aspect("equal")
ax.set_xlim(-2.8, 2.8)
ax.set_ylim(-2.8, 2.8)
ax.set_title("(b) From CSSD Records to Ship Domain Shape", fontsize=13, fontweight="bold", pad=15)

# Generate synthetic CSSD-like data
np.random.seed(42)
n_points = 300

# Asymmetric distribution: larger ahead & starboard, smaller astern & port
bearings = np.random.uniform(0, 360, n_points)
base_r = np.zeros(n_points)
for i, b in enumerate(bearings):
    if 0 <= b < 45 or 315 <= b < 360:     # bow
        base_r[i] = np.random.exponential(0.5) + 0.3
    elif 45 <= b < 135:                     # starboard
        base_r[i] = np.random.exponential(0.4) + 0.2
    elif 135 <= b < 225:                    # stern
        base_r[i] = np.random.exponential(0.35) + 0.15
    else:                                    # port
        base_r[i] = np.random.exponential(0.3) + 0.15
base_r = np.clip(base_r, 0.05, 2.0)

# Convert to Cartesian (bearing: 0=bow=up)
cssd_x = base_r * np.sin(np.radians(bearings))
cssd_y = base_r * np.cos(np.radians(bearings))

# Plot CSSD points
ax.scatter(cssd_x, cssd_y, s=12, alpha=0.4, color="#5C6BC0", zorder=3, rasterized=True)

# Distance rings
for r in [0.5, 1.0, 1.5, 2.0]:
    circle = plt.Circle((0, 0), r, fill=False, linestyle="--", color="#BDBDBD",
                         linewidth=0.6, zorder=1)
    ax.add_patch(circle)

# Draw a smooth domain boundary (alpha=0.95 style)
from scipy.interpolate import CubicSpline
sector_angles = np.arange(0, 360, 15)
sector_r95 = []
for sa in sector_angles:
    mask = (bearings >= sa) & (bearings < sa + 15)
    if mask.sum() > 3:
        sector_r95.append(np.percentile(base_r[mask], 95))
    else:
        sector_r95.append(1.0)
sector_r95 = np.array(sector_r95)
sector_centers = sector_angles + 7.5

# Smooth with wrapping
wrapped_a = np.concatenate([sector_centers - 360, sector_centers, sector_centers + 360])
wrapped_v = np.concatenate([sector_r95, sector_r95, sector_r95])
cs = CubicSpline(wrapped_a, wrapped_v)
fine_a = np.linspace(0, 360, 360, endpoint=False)
fine_v = np.maximum(cs(fine_a), 0.1)

# Domain boundary
bx = fine_v * np.sin(np.radians(fine_a))
by = fine_v * np.cos(np.radians(fine_a))
bx = np.append(bx, bx[0])
by = np.append(by, by[0])
ax.plot(bx, by, color="#D32F2F", linewidth=2.5, label="$\\alpha$-domain boundary ($\\alpha=0.95$)", zorder=5)
ax.fill(bx, by, color="#FFEBEE", alpha=0.3, zorder=0)

# Inner boundary (alpha=0.50)
sector_r50 = []
for sa in sector_angles:
    mask = (bearings >= sa) & (bearings < sa + 15)
    if mask.sum() > 3:
        sector_r50.append(np.percentile(base_r[mask], 50))
    else:
        sector_r50.append(0.5)
sector_r50 = np.array(sector_r50)
wrapped_v50 = np.concatenate([sector_r50, sector_r50, sector_r50])
cs50 = CubicSpline(wrapped_a, wrapped_v50)
fine_v50 = np.maximum(cs50(fine_a), 0.05)
bx50 = fine_v50 * np.sin(np.radians(fine_a))
by50 = fine_v50 * np.cos(np.radians(fine_a))
bx50 = np.append(bx50, bx50[0])
by50 = np.append(by50, by50[0])
ax.plot(bx50, by50, color="#1565C0", linewidth=2, linestyle="--",
        label="$\\alpha$-domain boundary ($\\alpha=0.50$)", zorder=5)

# Own ship
ax.scatter(0, 0, marker="*", s=300, c="red", zorder=10)
ax.text(0.15, -0.25, "Own Ship", fontsize=10, fontweight="bold", color="#D32F2F")

# Direction labels
for angle, label in [(0, "Bow\n(0°)"), (90, "Starboard\n(90°)"),
                      (180, "Stern\n(180°)"), (270, "Port\n(270°)")]:
    rad = np.radians(90 - angle)
    ax.text(2.45 * np.cos(rad), 2.45 * np.sin(rad), label, ha="center", va="center",
            fontsize=9, color="#424242", fontweight="bold")

# Annotate the asymmetry
ax.annotate("Larger clearance\nahead", xy=(0, 1.6), fontsize=9,
            color="#D32F2F", ha="center", fontstyle="italic",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#D32F2F", alpha=0.8))
ax.annotate("Smaller clearance\nastern", xy=(0, -1.3), fontsize=9,
            color="#1565C0", ha="center", fontstyle="italic",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1565C0", alpha=0.8))

# Annotate one CSSD point
idx_show = 42
ax.annotate(f"CSSD record\n($B_r$={bearings[idx_show]:.0f}°, $d$={base_r[idx_show]:.2f} NM)",
            xy=(cssd_x[idx_show], cssd_y[idx_show]),
            xytext=(cssd_x[idx_show] + 0.8, cssd_y[idx_show] + 0.6),
            fontsize=8, color="#37474F",
            arrowprops=dict(arrowstyle="->", color="#37474F", lw=1),
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#37474F", alpha=0.9))

ax.legend(loc="lower right", fontsize=9, framealpha=0.9)

ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel("← Port          Starboard →", fontsize=10, color="#616161")
ax.set_ylabel("← Stern          Bow →", fontsize=10, color="#616161")
for spine in ax.spines.values():
    spine.set_visible(False)

fig.tight_layout(w_pad=3)
out_path = "/home/jiujiu/ship_domain/ship_domain_final_version/output/figures/viz_ssd_concept.png"
fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved: {out_path}")
