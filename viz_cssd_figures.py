"""
Generate figures for Section 4 (CSSD Computation):
  1. cssd_pipeline.png — Flowchart of the SSD → CSSD pipeline
  2. cssd_method_comparison.png — Original per-sector vs global nearest-neighbor

Output: paper/img/cssd_pipeline.png, paper/img/cssd_method_comparison.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from pathlib import Path

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "dejavuserif"

IMG_DIR = Path("paper/img")


# ======================================================================
# Figure 1: SSD → CSSD pipeline
# ======================================================================
def draw_pipeline():
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.set_xlim(-0.5, 14.5)
    ax.set_ylim(-1.5, 4)
    ax.axis("off")

    phases = [
        {"x": 0.3, "w": 3.2, "title": "Stage 1: SSD",
         "subtitle": "Compute SSD\nat each time step",
         "detail": "KD-tree neighbors ($l_q = 2.5$ NM)\n"
                   "Interpolate target to $t_{\\mathrm{own}}$\n"
                   "Global nearest ($d \\leq 2.0$ NM)\n"
                   "Bearing $\\to$ 24 sectors ($15^\\circ$)",
         "color": "#E3F2FD", "ec": "#1565C0"},
        {"x": 4.3, "w": 3.2, "title": "Stage 2: CSSD",
         "subtitle": "Aggregate SSD\nto CSSD",
         "detail": "Group by\n(own ship, sector, 1h window)\n"
                   "CSSD = min(SSD)\nper group",
         "color": "#E8F5E9", "ec": "#2E7D32"},
        {"x": 8.3, "w": 3.2, "title": "Stage 3: Filter",
         "subtitle": "Open sea\nfilter",
         "detail": "Distance to nearest land\n"
                   "$d_{\\mathrm{land}} \\geq 5$ NM\n"
                   "Retain open sea records",
         "color": "#FFF3E0", "ec": "#E65100"},
    ]

    box_y = 1.0
    box_h = 2.5

    for p in phases:
        rect = FancyBboxPatch((p["x"], box_y), p["w"], box_h,
                              boxstyle="round,pad=0.15",
                              facecolor=p["color"], edgecolor=p["ec"],
                              linewidth=2)
        ax.add_patch(rect)

        cx = p["x"] + p["w"] / 2
        ax.text(cx, box_y + box_h - 0.25, p["title"],
                fontsize=12, fontweight="bold", ha="center", va="top",
                color=p["ec"])
        ax.text(cx, box_y + box_h - 0.7, p["subtitle"],
                fontsize=10, ha="center", va="top", color="#333333",
                fontweight="bold")
        ax.text(cx, box_y + 0.55, p["detail"],
                fontsize=9, ha="center", va="center", color="#555555",
                linespacing=1.35)

    # Arrows
    arrow_style = dict(arrowstyle="-|>", color="#333333", lw=2.5)
    for i in range(len(phases) - 1):
        x_s = phases[i]["x"] + phases[i]["w"]
        x_e = phases[i + 1]["x"]
        mid_y = box_y + box_h / 2
        ax.annotate("", xy=(x_e, mid_y), xytext=(x_s, mid_y),
                    arrowprops=arrow_style)

    # Input
    ax.annotate("Interpolated\ntrajectories\n(18,491)",
                xy=(phases[0]["x"], box_y + box_h / 2),
                xytext=(-0.3, box_y + box_h / 2),
                fontsize=9, ha="right", va="center", color="#333",
                fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="#333", lw=2))

    # Output
    p_last = phases[-1]
    ax.annotate("CSSD records\n185,271\n(open sea)",
                xy=(p_last["x"] + p_last["w"], box_y + box_h / 2),
                xytext=(p_last["x"] + p_last["w"] + 0.6, box_y + box_h / 2),
                fontsize=9, ha="left", va="center", color="#333",
                fontweight="bold",
                arrowprops=dict(arrowstyle="<|-", color="#333", lw=2))

    # Intermediate counts
    ax.text(phases[0]["x"] + phases[0]["w"] + 0.5, box_y - 0.1,
            "SSD records", fontsize=8, ha="center", color="#888")
    ax.text(phases[1]["x"] + phases[1]["w"] + 0.5, box_y - 0.1,
            "394,830 CSSD records", fontsize=8, ha="center", color="#888",
            fontweight="bold")

    fig.savefig(IMG_DIR / "cssd_pipeline.png", dpi=200,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved: paper/img/cssd_pipeline.png")


# ======================================================================
# Figure 2: Method comparison — pseudo-ray artifact
# ======================================================================
def draw_method_comparison():
    """
    Two-panel polar scatter plot:
      (a) Per-sector scanning → data clusters at sector boundary angles → rays
      (b) Global nearest neighbor → uniform angular distribution → no rays

    Simulate ~40 encounters from random directions. For per-sector scanning,
    each encounter generates records in 2-4 adjacent sectors with bearings
    near sector boundaries. For global nearest, only 1 record per time step.
    """
    rng = np.random.RandomState(42)

    sector_deg = 15.0
    n_sectors = 24
    n_encounters = 200  # many encounters to show the pattern clearly

    # ---------- simulate CSSD points for per-sector method ----------
    # Key insight: when a target crosses a sector boundary, the minimum
    # distance in each sector tends to occur near the boundary angle.
    # This is because the target is "shared" between two adjacent sectors
    # at the transition point.
    angles_a = []
    dists_a = []

    for _ in range(n_encounters):
        center = rng.uniform(0, 360)
        cpa_d = rng.uniform(0.1, 1.85)
        sweep = rng.uniform(25, 55)  # crosses 2-4 sectors
        n_pts = 30
        bearings = np.linspace(center - sweep / 2, center + sweep / 2, n_pts)
        # V-shaped distance profile: closest at center, farther at edges
        t_param = np.linspace(-1, 1, n_pts)
        dists_enc = cpa_d + 0.4 * np.abs(t_param) ** 1.2
        dists_enc += rng.normal(0, 0.015, n_pts)
        dists_enc = np.clip(dists_enc, 0.05, 2.0)

        # Per-sector scanning: min-distance point per sector.
        # The sector with the CPA gets the actual minimum, but adjacent
        # sectors get their minimum near the boundary where the target
        # enters/exits that sector.
        sectors_seen = {}
        for b, d in zip(bearings % 360, dists_enc):
            s = int(b // sector_deg)
            if s not in sectors_seen or d < sectors_seen[s][1]:
                sectors_seen[s] = (b, d)

        for s, (b, d) in sectors_seen.items():
            angles_a.append(b)
            dists_a.append(d)

    angles_a = np.array(angles_a)
    dists_a = np.array(dists_a)

    # ---------- simulate CSSD points for global nearest method ----------
    angles_b = []
    dists_b = []

    for _ in range(n_encounters):
        center = rng.uniform(0, 360)
        cpa_d = rng.uniform(0.1, 1.85)
        # Global nearest: only record the CPA point with its actual bearing
        bearing_cpa = center + rng.normal(0, 3)  # CPA near encounter center
        angles_b.append(bearing_cpa % 360)
        dists_b.append(cpa_d)

    angles_b = np.array(angles_b)
    dists_b = np.array(dists_b)

    # ---------- draw ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5),
                                    subplot_kw=dict(polar=True))

    def setup_polar(ax, title):
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)  # clockwise
        ax.set_rlim(0, 2.15)
        ax.set_rticks([0.5, 1.0, 1.5, 2.0])
        ax.set_rlabel_position(67.5)
        ax.tick_params(axis="both", labelsize=8)
        ax.set_title(title, fontsize=11.5, pad=20, fontweight="bold")

        # sector boundary lines (thin grey dashes)
        for s in range(n_sectors):
            angle_rad = np.radians(s * sector_deg)
            ax.plot([angle_rad, angle_rad], [0, 2.1],
                    color="#BDBDBD", lw=0.5, ls="--", zorder=0)

        # cardinal labels
        for label, angle in [("Bow ($0^\\circ$)", 0),
                              ("Stbd ($90^\\circ$)", 90),
                              ("Stern ($180^\\circ$)", 180),
                              ("Port ($270^\\circ$)", 270)]:
            ax.text(np.radians(angle), 2.55, label,
                    ha="center", va="center", fontsize=8,
                    color="#444", fontweight="bold")

    # ---- Panel (a): per-sector → pseudo-rays ----
    setup_polar(ax1, "(a) Per-sector scanning")

    ax1.scatter(np.radians(angles_a), dists_a,
                s=12, c="#D32F2F", alpha=0.55, edgecolors="none", zorder=3)

    # highlight sector boundary lines (the "rays") in bold red
    for s in range(n_sectors):
        angle_rad = np.radians(s * sector_deg)
        ax1.plot([angle_rad, angle_rad], [0, 2.12],
                 color="#E53935", lw=2.0, ls="-", alpha=0.3, zorder=1)

    # annotation: pseudo-ray explanation
    ax1.annotate(
        "Data clusters at sector\n"
        "boundaries ($0^\\circ, 15^\\circ, 30^\\circ, \\ldots$)\n"
        "forming pseudo-rays",
        xy=(np.radians(30), 1.1),
        xytext=(np.radians(70), 0.35),
        fontsize=9, color="#C62828", fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#C62828",
                         lw=1.5, connectionstyle="arc3,rad=0.25"),
        bbox=dict(fc="#FFEBEE", ec="#C62828", pad=4,
                  boxstyle="round,pad=0.3"),
        zorder=10)

    # ---- Panel (b): global nearest → no rays ----
    setup_polar(ax2, "(b) Global nearest neighbor")

    ax2.scatter(np.radians(angles_b), dists_b,
                s=18, c="#1565C0", alpha=0.65, edgecolors="none", zorder=3)

    ax2.annotate(
        "Uniform angular distribution\n(no boundary clustering)",
        xy=(np.radians(200), 0.9),
        xytext=(np.radians(240), 0.2),
        fontsize=9, color="#2E7D32", fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#2E7D32",
                         lw=1.5, connectionstyle="arc3,rad=0.2"),
        bbox=dict(fc="#E8F5E9", ec="#2E7D32", pad=4,
                  boxstyle="round,pad=0.3"),
        zorder=10)

    fig.tight_layout(w_pad=4)
    fig.savefig(IMG_DIR / "cssd_method_comparison.png", dpi=200,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved: paper/img/cssd_method_comparison.png")


if __name__ == "__main__":
    draw_pipeline()
    draw_method_comparison()
