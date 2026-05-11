"""
Circular schematic: own ship at center facing north.
- Forbidden area: solid red-orange
- Risk area: smooth Gaussian-like glow fading to white
- Curly-brace annotations for r_min, δ, r(θ)
- l(θ) on a separate radial
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
import io

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def draw_ship(ax, cx, cy, size=0.15, angle=90, color="#1A3A6B"):
    a = np.radians(angle)
    pts = np.array([[0, size * 2.0],
                    [-size * 0.65, -size * 0.8],
                    [0, -size * 0.3],
                    [size * 0.65, -size * 0.8]])
    R = np.array([[np.cos(a), -np.sin(a)],
                  [np.sin(a),  np.cos(a)]])
    pts = pts @ R.T + np.array([cx, cy])
    ax.fill(pts[:, 0], pts[:, 1], color=color, zorder=10)


def draw_glow(ax, r_forb, r_l, xlim, ylim):
    """
    Use imshow with a radial Gaussian-like gradient for smooth natural glow.
    """
    res = 500
    x = np.linspace(xlim[0], xlim[1], res)
    y = np.linspace(ylim[0], ylim[1], res)
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2)

    # Forbidden area: deep red, solid
    # Risk area: medium red fading to light pink to white
    sigma = (r_l - r_forb) * 0.38

    intensity = np.zeros_like(R)
    mask_forb = R <= r_forb
    intensity[mask_forb] = 1.0
    mask_risk = R > r_forb
    intensity[mask_risk] = np.exp(-((R[mask_risk] - r_forb) / sigma)**2)

    # Deep red for center, lighter red/pink for outer
    rgba = np.zeros((*intensity.shape, 4))
    # Interpolate color: very deep red → light salmon
    deep_r, deep_g, deep_b = 0.55, 0.0, 0.0
    light_r, light_g, light_b = 0.95, 0.45, 0.40
    # Use intensity to blend: high intensity = deep red, low = light pink
    rgba[:, :, 0] = deep_r * intensity + light_r * (1 - intensity)
    rgba[:, :, 1] = deep_g * intensity + light_g * (1 - intensity)
    rgba[:, :, 2] = deep_b * intensity + light_b * (1 - intensity)
    # Forbidden area nearly opaque, risk area fades out
    rgba[:, :, 3] = np.where(mask_forb, 0.85, intensity * 0.55)

    ax.imshow(rgba, extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
              origin="lower", zorder=1, interpolation="bilinear")


def brace_profile(s):
    """Curly-brace { profile for s in [0, 1]."""
    prof = np.zeros_like(s)
    for i, si in enumerate(s):
        hump = 0.5 * np.sin(np.pi * si) ** 0.7
        tip = 0.6 * np.exp(-((si - 0.5) / 0.025) ** 2)
        prof[i] = hump + tip
    return prof


def draw_brace(ax, p1, p2, label, color="#333", fontsize=12,
               bulge=0.5, label_offset=0.4, side="left", lw=1.3):
    p1, p2 = np.array(p1, float), np.array(p2, float)
    d = p2 - p1
    L = np.linalg.norm(d)
    if L < 1e-6:
        return
    t_hat = d / L
    if side == "left":
        n_hat = np.array([-t_hat[1], t_hat[0]])
    else:
        n_hat = np.array([t_hat[1], -t_hat[0]])

    n_pts = 200
    s = np.linspace(0, 1, n_pts)
    prof = brace_profile(s) * bulge

    pts_x = p1[0] + d[0] * s + n_hat[0] * prof
    pts_y = p1[1] + d[1] * s + n_hat[1] * prof
    ax.plot(pts_x, pts_y, color=color, linewidth=lw, zorder=8,
            solid_capstyle="round")

    mid = (p1 + p2) / 2 + n_hat * (bulge * 1.1 + label_offset)
    ax.text(mid[0], mid[1], label, fontsize=fontsize, color=color,
            ha="center", va="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                      edgecolor="none", alpha=0.92),
            zorder=9)


def main():
    fig, ax = plt.subplots(figsize=(8, 8.5), facecolor="white")
    xlim = (-5.5, 5.5)
    ylim = (-5.5, 5.5)
    ax.set_xlim(xlim)
    ax.set_ylim(-6.0, 5.5)
    ax.set_aspect("equal")
    ax.axis("off")

    r_forb = 1.5
    r_target = 3.5
    r_l = 4.6

    # ── Smooth Gaussian glow ──────────────────────────────────────────────
    draw_glow(ax, r_forb, r_l, xlim, ylim)

    # ── Forbidden boundary (dashed circle) ────────────────────────────────
    ax.add_patch(Circle((0, 0), r_forb, fill=False,
                         color="#C62828", linewidth=1.8,
                         linestyle="--", zorder=5))

    # ── l(θ) dashed circle ────────────────────────────────────────────────
    ax.add_patch(Circle((0, 0), r_l, fill=False, linestyle="--",
                         color="#9E9E9E", linewidth=1.0, zorder=3))

    # ── Area labels ───────────────────────────────────────────────────────
    ax.text(0, -0.55, "Forbidden area", ha="center", va="center",
            fontsize=11, color="white", fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2, foreground="#B71C1C")],
            zorder=12)

    ax.text(2.5, -2.8, "Risk area", ha="center", va="center",
            fontsize=11, color="#C62828", fontstyle="italic", alpha=0.7)

    ax.text(-3.8, 3.8, "Safe area", ha="center", va="center",
            fontsize=11, color="#757575", fontstyle="italic")

    # ── Own ship (center, pointing UP = north) ────────────────────────────
    draw_ship(ax, 0, 0, size=0.28, angle=0, color="#1A3A6B")

    # ── Target: bearing 45° ───────────────────────────────────────────────
    bearing = 45
    math_a = np.radians(90 - bearing)
    ca, sa = np.cos(math_a), np.sin(math_a)

    bx, by = r_forb * ca, r_forb * sa
    tgt_x, tgt_y = r_target * ca, r_target * sa

    # Guide line from center to target ONLY (no extension beyond target)
    ax.plot([0, tgt_x], [0, tgt_y],
            color="#BDBDBD", linewidth=0.7, linestyle="-", zorder=3)

    # Target ship
    draw_ship(ax, tgt_x, tgt_y, size=0.22, angle=bearing + 180,
              color="#D32F2F")
    n_perp = np.array([-sa, ca])
    lbl = np.array([tgt_x, tgt_y]) - n_perp * 0.65
    ax.text(lbl[0], lbl[1], "Target ship", fontsize=10, color="#D32F2F",
            fontweight="bold", ha="center", va="center")

    # ── Curly braces ──────────────────────────────────────────────────────

    # r_min(θ): origin → forbidden boundary (right side)
    draw_brace(ax, [0, 0], [bx, by],
               "$r_{\\min}(\\theta)$", color="#C62828",
               bulge=0.4, label_offset=0.3, fontsize=12, side="right")

    # δ(θ): forbidden boundary → target (right side)
    draw_brace(ax, [bx, by], [tgt_x, tgt_y],
               "$\\delta(\\theta)$", color="#1565C0",
               bulge=0.4, label_offset=0.3, fontsize=12, side="right")

    # r(θ): origin → target (left side)
    draw_brace(ax, [0, 0], [tgt_x, tgt_y],
               "$r(\\theta)$", color="#424242",
               bulge=0.45, label_offset=0.35, fontsize=12, side="left")

    # ── l(θ) on bearing ~210° ────────────────────────────────────────────
    l_bearing = 210
    l_math = np.radians(90 - l_bearing)
    l_cx, l_sx = np.cos(l_math), np.sin(l_math)
    l_px, l_py = r_l * l_cx, r_l * l_sx

    ax.plot([0, l_px], [0, l_py],
            color="#9E9E9E", linewidth=0.8, linestyle=":", zorder=3)
    ax.plot(l_px, l_py, "o", color="#757575", markersize=4, zorder=6)
    ax.text(l_px * 0.52 + 0.45, l_py * 0.52,
            "$l(\\theta)$", fontsize=13, color="#757575",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                      edgecolor="#BDBDBD", alpha=0.9))

    # ── Equation ──────────────────────────────────────────────────────────
    ax.text(0, -5.5,
            "$r(\\theta) = r_{\\min}(\\theta) + \\delta(\\theta)$",
            ha="center", va="center", fontsize=14, color="#333333",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F5F5F5",
                      edgecolor="#BDBDBD", linewidth=1.0))

    ax.set_title(
        "Risk area and distance decomposition around the own ship",
        fontsize=12, fontweight="bold", pad=12)

    plt.tight_layout()

    out = "/home/jiujiu/ship_domain/ship_domain_final_version/output/figures"
    img = "/home/jiujiu/ship_domain/ship_domain_final_version/paper/img"
    for p in [f"{out}/risk_area_schematic.png",
              f"{img}/risk_area_schematic.png"]:
        fig.savefig(p)
    plt.close(fig)
    print("Saved: risk_area_schematic.png")


if __name__ == "__main__":
    main()
