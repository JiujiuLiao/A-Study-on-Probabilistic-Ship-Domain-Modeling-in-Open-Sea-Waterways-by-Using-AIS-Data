#!/usr/bin/env python3
"""
Visualize the timestamp alignment step in Phase 0.

Shows how unsynchronized interpolation timestamps from different ships
are "snapped" to a common 30s grid, enabling same-timeslice comparison.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

INTERVAL = 30  # seconds

# ── Simulated ships with different interpolation start times ──
ships = {
    "Ship A": {"start": 3,  "color": "#E53935", "y": 3},   # red
    "Ship B": {"start": 17, "color": "#1E88E5", "y": 2},   # blue
    "Ship C": {"start": 8,  "color": "#43A047", "y": 1},   # green
}

base_t = 0  # use simple offsets for readability
n_points = 6

fig, axes = plt.subplots(3, 1, figsize=(16, 12), gridspec_kw={"height_ratios": [3, 3, 2.5]})

# ══════════════════════════════════════════════════════════════
# Panel 1: BEFORE alignment — each ship has its own time grid
# ══════════════════════════════════════════════════════════════
ax = axes[0]
ax.set_title("Before Alignment: Each Ship Has Its Own Time Grid", fontsize=14, fontweight="bold", pad=12)

for name, info in ships.items():
    times = [base_t + info["start"] + i * INTERVAL for i in range(n_points)]
    y = info["y"]
    color = info["color"]

    # Draw timeline
    ax.plot([times[0] - 10, times[-1] + 10], [y, y], color=color, linewidth=1.5, alpha=0.3)
    # Draw points
    ax.scatter(times, [y] * len(times), color=color, s=120, zorder=5, edgecolors="white", linewidths=1.2)
    # Label each point
    for t in times:
        ax.annotate(f"t={t}s", (t, y), textcoords="offset points",
                    xytext=(0, 14), ha="center", fontsize=8, color=color, fontweight="bold")

    # Ship label
    ax.text(times[0] - 18, y, name, ha="right", va="center", fontsize=11,
            fontweight="bold", color=color)

# Draw vertical dashed lines showing misalignment
for i in range(n_points):
    times_at_i = [base_t + info["start"] + i * INTERVAL for info in ships.values()]
    ys = [info["y"] for info in ships.values()]
    for t, y in zip(times_at_i, ys):
        ax.plot([t, t], [y - 0.15, y + 0.15], color="gray", linewidth=0.5, alpha=0.4)

# Annotation: no common timestamps
ax.annotate("No common timestamps!\nCannot compare positions",
            xy=(55, 2.5), fontsize=11, color="#D32F2F", fontweight="bold",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.4", fc="#FFEBEE", ec="#D32F2F", alpha=0.9))

ax.set_xlim(-30, 175)
ax.set_ylim(0.3, 3.8)
ax.set_yticks([])
ax.set_xlabel("Time (seconds)", fontsize=11)
ax.grid(axis="x", alpha=0.2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)

# ══════════════════════════════════════════════════════════════
# Panel 2: AFTER alignment — snapped to 30s grid
# ══════════════════════════════════════════════════════════════
ax = axes[1]
ax.set_title("After Alignment: All Ships Snapped to Common 30s Grid", fontsize=14, fontweight="bold", pad=12)

# Draw the 30s grid
grid_times = [i * INTERVAL for i in range(-1, n_points + 1)]
for gt in grid_times:
    ax.axvline(gt, color="#BDBDBD", linewidth=1, linestyle=":", alpha=0.6)
    ax.text(gt, 3.65, f"{gt}s", ha="center", fontsize=9, color="#757575")

# Draw alignment arrows and aligned points
aligned_data = {}  # grid_time -> list of (ship_name, color)
for name, info in ships.items():
    times_orig = [base_t + info["start"] + i * INTERVAL for i in range(n_points)]
    times_aligned = [(t // INTERVAL) * INTERVAL for t in times_orig]
    y = info["y"]
    color = info["color"]

    # Draw timeline
    ax.plot([times_aligned[0] - 10, times_aligned[-1] + 10], [y, y],
            color=color, linewidth=1.5, alpha=0.3)

    for t_orig, t_align in zip(times_orig, times_aligned):
        # Arrow from original to aligned position
        if abs(t_orig - t_align) > 0.5:
            ax.annotate("", xy=(t_align, y), xytext=(t_orig, y),
                        arrowprops=dict(arrowstyle="->", color=color, lw=1.2, alpha=0.4,
                                        connectionstyle="arc3,rad=0.3"))
            # Small dot at original position
            ax.scatter(t_orig, y, color=color, s=30, alpha=0.3, zorder=3)

        # Aligned point (solid)
        ax.scatter(t_align, y, color=color, s=120, zorder=5,
                   edgecolors="white", linewidths=1.2)

        # Track which ships land on each grid time
        if t_align not in aligned_data:
            aligned_data[t_align] = []
        aligned_data[t_align].append((name, color))

    # Ship label
    ax.text(times_aligned[0] - 18, y, name, ha="right", va="center",
            fontsize=11, fontweight="bold", color=color)

# Highlight columns where multiple ships overlap (= same timeslice)
for gt, ship_list in aligned_data.items():
    if len(ship_list) >= 2:
        ys = [ships[s[0]]["y"] for s in ship_list]
        # Draw vertical connector
        ax.plot([gt, gt], [min(ys) - 0.1, max(ys) + 0.1],
                color="#FF9800", linewidth=2.5, alpha=0.7, zorder=4)
        # Green checkmark area
        rect = plt.Rectangle((gt - 8, min(ys) - 0.2), 16, max(ys) - min(ys) + 0.4,
                              facecolor="#E8F5E9", edgecolor="#43A047",
                              alpha=0.3, linewidth=1.5, linestyle="-", zorder=1)
        ax.add_patch(rect)

# Formula annotation
ax.annotate("aligned_t = (t // 30) × 30\n(floor to nearest 30s)",
            xy=(130, 3.3), fontsize=11, color="#1565C0", fontweight="bold",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.4", fc="#E3F2FD", ec="#1565C0", alpha=0.9))

ax.set_xlim(-30, 175)
ax.set_ylim(0.3, 3.8)
ax.set_yticks([])
ax.set_xlabel("Time (seconds)", fontsize=11)
ax.grid(axis="x", alpha=0.1)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)

# ══════════════════════════════════════════════════════════════
# Panel 3: Time slices — which ships are in each slice
# ══════════════════════════════════════════════════════════════
ax = axes[2]
ax.set_title("Result: Ships Grouped into Common Time Slices (for KD-tree)", fontsize=14, fontweight="bold", pad=12)

# Collect all unique aligned times and which ships are there
all_aligned = {}
for name, info in ships.items():
    times_orig = [base_t + info["start"] + i * INTERVAL for i in range(n_points)]
    for t in times_orig:
        at = (t // INTERVAL) * INTERVAL
        if at not in all_aligned:
            all_aligned[at] = []
        all_aligned[at].append((name, info["color"]))

sorted_slices = sorted(all_aligned.keys())

bar_width = 18
for idx, gt in enumerate(sorted_slices):
    ship_list = all_aligned[gt]
    n_ships = len(ship_list)

    # Background bar
    bg_color = "#E8F5E9" if n_ships >= 2 else "#FFF3E0"
    border_color = "#43A047" if n_ships >= 2 else "#FF9800"
    rect = plt.Rectangle((gt - bar_width / 2, 0), bar_width, n_ships,
                          facecolor=bg_color, edgecolor=border_color,
                          linewidth=1.5, zorder=2)
    ax.add_patch(rect)

    # Ship dots inside bar
    for si, (sname, scolor) in enumerate(ship_list):
        ax.scatter(gt, si + 0.5, color=scolor, s=100, zorder=5,
                   edgecolors="white", linewidths=1)
        ax.text(gt + 0.5, si + 0.5, f" {sname}", ha="left", va="center",
                fontsize=7.5, color=scolor, fontweight="bold")

    # Label
    ax.text(gt, -0.3, f"t={gt}s", ha="center", fontsize=9, fontweight="bold", color="#424242")
    label = f"{n_ships} ships" if n_ships >= 2 else "1 ship"
    check = " ✓" if n_ships >= 2 else ""
    ax.text(gt, n_ships + 0.2, f"{label}{check}", ha="center", fontsize=8.5,
            color=border_color, fontweight="bold")

ax.set_xlim(-30, 175)
ax.set_ylim(-0.7, 4.2)
ax.set_yticks([])
ax.set_xlabel("Aligned Time (seconds)", fontsize=11)
ax.axhline(0, color="gray", linewidth=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)

# Legend
legend_elements = [
    mpatches.Patch(facecolor="#E8F5E9", edgecolor="#43A047", label="≥2 ships → can compute distances (KD-tree)"),
    mpatches.Patch(facecolor="#FFF3E0", edgecolor="#FF9800", label="1 ship → no pairs possible"),
]
ax.legend(handles=legend_elements, loc="upper right", fontsize=10, framealpha=0.9)

fig.tight_layout(h_pad=2.0)
out_path = "/home/jiujiu/ship_domain/ship_domain_final_version/output/figures/viz_time_alignment.png"
fig.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out_path}")
