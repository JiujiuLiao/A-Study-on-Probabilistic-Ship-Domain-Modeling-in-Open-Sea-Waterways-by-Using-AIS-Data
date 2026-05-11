#!/usr/bin/env python3
"""
Three-panel illustration of SSD and CSSD definitions.
Style: reference figure (blue own ship, red targets, serif, clean).

(a) SSD at t1: sectors, targets, SSD = nearest per sector (blue)
(b) SSD at t2: ships moved, SSD changed
(c) CSSD: ghost t1 + solid t2, min SSD over time (red)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge

# ── Style ─────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 13,
})

C_OWN   = "#1565C0"
C_TGT   = "#B71C1C"
C_TLBL  = "#E53935"
C_SSD   = "#1565C0"
C_CSSD  = "#C62828"
C_GRAY  = "#9E9E9E"
C_CIRC  = "#BDBDBD"
C_SEC   = "#E0E0E0"
C_GHOST = "#D0D0D0"

R_LTH = 2.6
M, DT = 8, 45

# White background for text labels (ensures readability over arrows)
DIST_BBOX = dict(fc="white", ec="none", pad=0.1, alpha=0.9)
TGT_BBOX  = dict(fc="white", ec="none", pad=0.05, alpha=0.85)


def bxy(brg, dist):
    r = np.radians(90 - brg)
    return dist * np.cos(r), dist * np.sin(r)


def draw_ship(ax, cx, cy, hdg, size, color, alpha=1.0, zorder=10):
    r = np.radians(90 - hdg)
    pts = [
        (cx + size * 2.0 * np.cos(r), cy + size * 2.0 * np.sin(r)),
        (cx + size * 1.2 * np.cos(r + np.radians(145)),
         cy + size * 1.2 * np.sin(r + np.radians(145))),
        (cx + size * 1.2 * np.cos(r - np.radians(145)),
         cy + size * 1.2 * np.sin(r - np.radians(145))),
    ]
    ax.add_patch(plt.Polygon(pts, closed=True, fc=color, ec="black",
                              lw=0.8, alpha=alpha, zorder=zorder))


def draw_sectors(ax, radius):
    for i in range(M):
        rad = np.radians(90 - i * DT)
        ax.plot([0, radius * np.cos(rad)], [0, radius * np.sin(rad)],
                ":", color=C_SEC, lw=0.7, zorder=1)


def ssd_arrow(ax, x, y, color, lw=2.5, ls="-"):
    ax.annotate("", xy=(x, y), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                linestyle=ls, mutation_scale=15,
                                shrinkA=5, shrinkB=18),
                zorder=6)


# ── Target data ───────────────────────────────────────────────
targets_t1 = [
    (25,  1.5, 20,  "Target 1"),
    (115, 1.7, 300, "Target 2"),
    (200, 1.9, 15,  "Target 3"),
    (310, 1.3, 315, "Target 4"),
]

targets_t2 = [
    (20,  2.1, 20,  "Target 1"),
    (120, 1.0, 300, "Target 2"),
    (195, 1.2, 15,  "Target 3"),
    (315, 1.8, 315, "Target 4"),
]

cssd_info = [
    (25,  1.5, "$t_1$"),
    (120, 1.0, "$t_2$"),
    (195, 1.2, "$t_2$"),
    (310, 1.3, "$t_1$"),
]

# ── Label offsets ─────────────────────────────────────────────
MID_PCT = 0.55

# Panel (a): (target_label, distance_label)
lbl_a = [
    ((0.30, 0.25),  ( 0.25,  0.15)),   # T1
    ((0.30,-0.25),  ( 0.10,  0.15)),    # T2: closer to arrow midpoint
    ((-0.45,-0.30), (-0.35,  0.20)),    # T3
    ((-0.40, 0.25), (-0.30,  0.25)),    # T4
]

# Panel (b): (target_label, distance_label)
lbl_b = [
    ((0.30, 0.28),  ( 0.25,  0.15)),   # T1
    ((0.30,-0.25),  ( 0.15,  0.15)),    # T2: closer to arrow midpoint
    ((-0.45,-0.30), (-0.45,  0.30)),    # T3
    ((-0.40, 0.25), (-0.30,  0.25)),    # T4
]

# Panel (c): target labels at t₂, CSSD labels
lbl_c_tgt = [
    ( 0.30,  0.28),
    ( 0.30, -0.25),
    (-0.45, -0.30),
    (-0.40,  0.25),
]

lbl_c_cssd = [
    (-0.45,  0.18),
    ( 0.30,  0.30),    # T2: moved right-above, away from own ship center
    (-0.50,  0.22),
    ( 0.40,  0.18),
]


# ── Figure ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(22, 7.5))

for ax in axes:
    ax.set_aspect("equal")
    ax.set_xlim(-3.3, 3.3)
    ax.set_ylim(-3.7, 3.2)
    ax.axis("off")
    th = np.linspace(0, 2 * np.pi, 300)
    ax.plot(R_LTH * np.cos(th), R_LTH * np.sin(th),
            ":", color=C_CIRC, lw=1.3)
    ax.text(R_LTH * np.cos(np.radians(50)) + 0.15,
            R_LTH * np.sin(np.radians(50)) + 0.15,
            "$l(\\theta)$", fontsize=14, color="#757575", fontstyle="italic")
    draw_sectors(ax, R_LTH + 0.2)


# ═══════════════════════════════════════════════════════════════
# Panel (a): SSD at t₁
# ═══════════════════════════════════════════════════════════════
ax = axes[0]
ax.set_title("(a) Ship safety distance at time $t_1$",
             fontsize=15, fontweight="bold", pad=16)

# Draw arrows FIRST (zorder=6), then ships ON TOP (zorder=10)
for i, (brg, dist, hdg, name) in enumerate(targets_t1):
    tx, ty = bxy(brg, dist)
    ssd_arrow(ax, tx, ty, C_SSD, lw=2.5)

draw_ship(ax, 0, 0, 0, 0.22, C_OWN)

for i, (brg, dist, hdg, name) in enumerate(targets_t1):
    tx, ty = bxy(brg, dist)
    draw_ship(ax, tx, ty, hdg, 0.17, C_TGT)

    tl, dl = lbl_a[i]
    ax.text(tx + tl[0], ty + tl[1], name, fontsize=11, color=C_TLBL,
            bbox=TGT_BBOX, zorder=12)

    mx, my = tx * MID_PCT, ty * MID_PCT
    ax.text(mx + dl[0], my + dl[1], f"$d^{{t_1}}={dist}$",
            fontsize=11, ha="left", va="center",
            bbox=DIST_BBOX, zorder=12)

ax.text(0, -3.3,
        "$\\mathrm{SSD}(\\theta,\\, t_1) = "
        "\\min\\{d_i^{\\,t_1} : i \\in "
        "\\mathrm{sector}\\;\\theta\\}$",
        fontsize=12, ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.4", fc="white", ec=C_SSD, lw=1.5))


# ═══════════════════════════════════════════════════════════════
# Panel (b): SSD at t₂
# ═══════════════════════════════════════════════════════════════
ax = axes[1]
ax.set_title("(b) Ship safety distance at time $t_2$",
             fontsize=15, fontweight="bold", pad=16)

for i, (brg, dist, hdg, name) in enumerate(targets_t2):
    tx, ty = bxy(brg, dist)
    ssd_arrow(ax, tx, ty, C_SSD, lw=2.5)

draw_ship(ax, 0, 0, 0, 0.22, C_OWN)

for i, (brg, dist, hdg, name) in enumerate(targets_t2):
    tx, ty = bxy(brg, dist)
    draw_ship(ax, tx, ty, hdg, 0.17, C_TGT)

    tl, dl = lbl_b[i]
    ax.text(tx + tl[0], ty + tl[1], name, fontsize=11, color=C_TLBL,
            bbox=TGT_BBOX, zorder=12)

    mx, my = tx * MID_PCT, ty * MID_PCT
    ax.text(mx + dl[0], my + dl[1], f"$d^{{t_2}}={dist}$",
            fontsize=11, ha="left", va="center",
            bbox=DIST_BBOX, zorder=12)

ax.text(0, -3.3,
        "Ships moved $\\rightarrow$ SSD values changed",
        fontsize=12, ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.4", fc="white", ec=C_SSD, lw=1.5))


# ═══════════════════════════════════════════════════════════════
# Panel (c): CSSD = min SSD over time
# ═══════════════════════════════════════════════════════════════
ax = axes[2]
ax.set_title("(c) Critical ship safety distance",
             fontsize=15, fontweight="bold", pad=16)

draw_ship(ax, 0, 0, 0, 0.22, C_OWN)

for i in range(4):
    brg1, d1, hdg1, name = targets_t1[i]
    brg2, d2, hdg2, _    = targets_t2[i]
    c_brg, c_d, c_src    = cssd_info[i]

    t1x, t1y = bxy(brg1, d1)
    t2x, t2y = bxy(brg2, d2)

    # Gray dashed line for t₂ distance
    ax.plot([0, t2x], [0, t2y], "--", color=C_GRAY, lw=0.8, zorder=3, alpha=0.4)

    # Red CSSD arrow (drawn before ships)
    cx, cy = bxy(c_brg, c_d)
    ssd_arrow(ax, cx, cy, C_CSSD, lw=2, ls="--")

    # Ghost ship at t₁
    draw_ship(ax, t1x, t1y, hdg1, 0.13, C_GHOST, alpha=0.45, zorder=5)

    # Solid ship at t₂
    draw_ship(ax, t2x, t2y, hdg2, 0.17, C_TGT)

    # Movement arrow t₁ → t₂
    ax.annotate("", xy=(t2x, t2y), xytext=(t1x, t1y),
                arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=0.8,
                                connectionstyle="arc3,rad=0.25",
                                mutation_scale=10, shrinkA=8, shrinkB=8),
                zorder=4)

    # Target label at t₂
    tl = lbl_c_tgt[i]
    ax.text(t2x + tl[0], t2y + tl[1], name, fontsize=11, color=C_TLBL,
            bbox=TGT_BBOX, zorder=12)

    # CSSD label
    cl = lbl_c_cssd[i]
    ax.text(cx + cl[0], cy + cl[1],
            f"CSSD={c_d}",
            fontsize=9.5, fontweight="bold", color=C_CSSD,
            ha="center", va="center",
            bbox=dict(boxstyle="square,pad=0.15", fc="white",
                      ec=C_CSSD, lw=1),
            zorder=12)

ax.text(0, -3.3,
        "$\\mathrm{CSSD}(\\theta) = "
        "\\min_t\\, \\mathrm{SSD}(\\theta,\\, t)$",
        fontsize=13, ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.4", fc="white", ec=C_CSSD, lw=1.5))

# ── Save ──────────────────────────────────────────────────────
fig.tight_layout(w_pad=2.5)
out = "/home/jiujiu/ship_domain/ship_domain_final_version/output/figures/viz_ssd_cssd_definition.png"
fig.savefig(out, dpi=250, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved → {out}")
