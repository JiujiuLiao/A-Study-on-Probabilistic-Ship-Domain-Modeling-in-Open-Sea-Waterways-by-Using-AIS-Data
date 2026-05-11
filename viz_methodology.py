"""
Methodology Overview — Full research pipeline flowchart.

Generates a professional flowchart showing the complete pipeline from
raw AIS data to domain validation.

Output: output/figures/methodology_overview.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Liberation Sans", "Arial", "DejaVu Sans"]

FIGURE_DIR = Path("output/figures")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, items, facecolor, edgecolor="#444444"):
    """Draw a rounded box with title and bullet items."""
    box = mpatches.FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.015",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.8,
        transform=ax.transData, zorder=2,
    )
    ax.add_patch(box)

    # Title — bold, slightly inside top
    ax.text(x, y + h / 2 - 0.22, title,
            fontsize=10.5, fontweight="bold", ha="center", va="top",
            color="#1a1a1a", zorder=3)

    # Separator line
    sep_y = y + h / 2 - 0.38
    ax.plot([x - w / 2 + 0.1, x + w / 2 - 0.1], [sep_y, sep_y],
            color=edgecolor, linewidth=0.8, alpha=0.4, zorder=3)

    # Bullet items
    if items:
        for i, item in enumerate(items):
            ax.text(x - w / 2 + 0.2, sep_y - 0.18 - i * 0.24,
                    f"\u2022 {item}",
                    fontsize=8.5, ha="left", va="top",
                    color="#333333", zorder=3)


def draw_arrow_down(ax, x1, y1, x2, y2, label=None):
    """Vertical arrow from bottom of upper box to top of lower box."""
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color="#666666", lw=2.0),
        zorder=1,
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx + 0.12, my, label, fontsize=7.5, color="#888888",
                ha="left", va="center", style="italic", zorder=3,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))


def draw_arrow_right(ax, x1, y, x2):
    """Horizontal arrow within same row."""
    ax.annotate(
        "", xy=(x2, y), xytext=(x1, y),
        arrowprops=dict(arrowstyle="-|>", color="#666666", lw=2.0),
        zorder=1,
    )


def main():
    fig, ax = plt.subplots(figsize=(16, 20))
    ax.set_xlim(-0.5, 16.5)
    ax.set_ylim(-0.5, 20.5)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # ── Title ──
    ax.text(8, 20.0, "Methodology Overview",
            fontsize=22, fontweight="bold", ha="center", va="center",
            color="#1a1a1a")
    ax.text(8, 19.4,
            "Probabilistic Ship Domain Modeling from AIS Data",
            fontsize=13, ha="center", va="center", color="#666666")

    # ── Color scheme ──
    c1 = "#DCEEFB"  # Phase I  — soft blue
    c2 = "#FDE8D0"  # Phase II — soft orange
    c3 = "#D9F0D9"  # Phase III — soft green
    c4 = "#E8D5F5"  # Phase IV — soft purple
    c5 = "#FADDE1"  # Validation — soft pink

    e1 = "#1565C0"
    e2 = "#E65100"
    e3 = "#2E7D32"
    e4 = "#6A1B9A"
    e5 = "#C62828"

    bw = 4.5   # box width
    bh = 1.7   # box height
    gap_h = 0.6  # horizontal gap
    gap_v = 0.7  # vertical gap between rows

    # ══════════════════════════════════════════════════
    # Phase I: Data Processing — 3 boxes in a row
    # ══════════════════════════════════════════════════
    # Phase label
    y_p1 = 18.2
    ax.text(0.3, y_p1, "Phase I: Data Processing",
            fontsize=13, fontweight="bold", color=e1,
            ha="left", va="center")
    ax.plot([0.3, 15.7], [y_p1 - 0.2, y_p1 - 0.2],
            color=e1, linewidth=1.5, alpha=0.4)

    y1 = 16.8
    x_left = 2.5
    x_mid = 8.0
    x_right = 13.5

    draw_box(ax, x_left, y1, bw, bh,
             "Step 1: AIS Data Decoding",
             ["Raw AIS messages (NMEA)",
              "pytsa library decoding",
              "Static + dynamic fields",
              "1 day Baltic Sea data"],
             c1, e1)

    draw_box(ax, x_mid, y1, bw, bh,
             "Step 2: Quality Filtering",
             ["Remove stationary (SOG < 2 kts)",
              "Remove invalid positions",
              "Ship type classification",
              "Length-based grouping"],
             c1, e1)

    draw_box(ax, x_right, y1, bw, bh,
             "Step 3: Trajectory Interpolation",
             ["30-second uniform intervals",
              "Linear interpolation (lat/lon)",
              "COG / SOG synchronization",
              "5,217 ships processed"],
             c1, e1)

    draw_arrow_right(ax, x_left + bw / 2, y1, x_mid - bw / 2)
    draw_arrow_right(ax, x_mid + bw / 2, y1, x_right - bw / 2)

    # ══════════════════════════════════════════════════
    # Phase II: CSSD Computation — 3 boxes
    # ══════════════════════════════════════════════════
    y_p2 = y1 - bh / 2 - gap_v - 0.1
    ax.text(0.3, y_p2, "Phase II: CSSD Computation",
            fontsize=13, fontweight="bold", color=e2,
            ha="left", va="center")
    ax.plot([0.3, 15.7], [y_p2 - 0.2, y_p2 - 0.2],
            color=e2, linewidth=1.5, alpha=0.4)

    y2 = y_p2 - 1.1
    draw_box(ax, x_left, y2, bw, bh,
             "Step 4: Spatial Candidate Search",
             ["KD-tree per time slice",
              "2.5 NM radius threshold",
              "Bidirectional pair records",
              "Multiprocessing (12 cores)"],
             c2, e2)

    draw_box(ax, x_mid, y2, bw, bh,
             "Step 5: CPA Detection",
             ["Group by (own, target, time)",
              "Split encounters (gap > 30 min)",
              "Minimum distance = CPA",
              "185,271 CPA events (open sea)"],
             c2, e2)

    draw_box(ax, x_right, y2, bw, bh,
             "Step 6: Bearing & Sector Mapping",
             ["True bearing (great circle)",
              "Relative bearing = TB - COG",
              "24 sectors (15 deg each)",
              "Attach ship type & length"],
             c2, e2)

    # Vertical arrow: Step 3 → Step 4
    draw_arrow_down(ax, x_right, y1 - bh / 2, x_left, y2 + bh / 2,
                    label="interpolated_ships.pkl")
    draw_arrow_right(ax, x_left + bw / 2, y2, x_mid - bw / 2)
    draw_arrow_right(ax, x_mid + bw / 2, y2, x_right - bw / 2)

    # ══════════════════════════════════════════════════
    # Phase III: Domain Modeling — 3 boxes
    # ══════════════════════════════════════════════════
    y_p3 = y2 - bh / 2 - gap_v - 0.1
    ax.text(0.3, y_p3, "Phase III: Domain Modeling",
            fontsize=13, fontweight="bold", color=e3,
            ha="left", va="center")
    ax.plot([0.3, 15.7], [y_p3 - 0.2, y_p3 - 0.2],
            color=e3, linewidth=1.5, alpha=0.4)

    y3 = y_p3 - 1.1
    draw_box(ax, x_left, y3, bw, bh,
             "Step 7: Data Stratification",
             ["By ship type (CARGO/TANKER/...)",
              "By length (50-100/100-150/...)",
              "By speed and traffic density",
              "6 groups (>= 9,500 records)"],
             c3, e3)

    draw_box(ax, x_mid, y3, bw, bh,
             "Step 8: Sector KDE Fitting",
             ["Per-sector kernel density est.",
              "Bottom 5% filtering (outliers)",
              "r_min = min(filtered data)",
              "Desired = mode of KDE peak"],
             c3, e3)

    draw_box(ax, x_right, y3, bw, bh,
             "Step 9: Alpha-Domain Construction",
             ["Quantile inversion: F(r) = alpha",
              "alpha = {0.1, 0.5, 0.7, 0.9}",
              "Gaussian smoothing (sigma=0.8)",
              "Cubic spline interpolation"],
             c3, e3)

    draw_arrow_down(ax, x_right, y2 - bh / 2, x_left, y3 + bh / 2,
                    label="cssd_open_sea.parquet")
    draw_arrow_right(ax, x_left + bw / 2, y3, x_mid - bw / 2)
    draw_arrow_right(ax, x_mid + bw / 2, y3, x_right - bw / 2)

    # ══════════════════════════════════════════════════
    # Phase IV: Analysis & Validation — 3 boxes
    # ══════════════════════════════════════════════════
    y_p4 = y3 - bh / 2 - gap_v - 0.1
    ax.text(0.3, y_p4, "Phase IV: Analysis & Validation",
            fontsize=13, fontweight="bold", color=e4,
            ha="left", va="center")
    ax.plot([0.3, 15.7], [y_p4 - 0.2, y_p4 - 0.2],
            color=e4, linewidth=1.5, alpha=0.4)

    y4 = y_p4 - 1.2
    bh4 = 1.9

    draw_box(ax, x_left, y4, bw, bh4,
             "Step 10: Cross-Group Analysis",
             ["Domain area vs ship length",
              "Bow/stern asymmetry ratios",
              "Port/starboard asymmetry",
              "Classical model comparison",
              "(Fujii, Goodwin, Coldwell)"],
             c4, e4)

    draw_box(ax, x_mid, y4, bw, bh4,
             "Step 11: Case Study",
             ["3 real AIS encounters",
              "Head-on / Crossing / Overtaking",
              "Risk zone classification",
              "Geographic track visualization",
              "Distance timeline analysis"],
             c4, e4)

    draw_box(ax, x_right, y4, bw, bh4,
             "Step 12: Domain Validation",
             ["Trajectory-level verification",
              "Full path check (+-10 min CPA)",
              "90.7-93.1% outside forbidden",
              "Cross-validated on 6 groups",
              "Consistent with 5% filter theory"],
             c5, e5)

    draw_arrow_down(ax, x_right, y3 - bh / 2, x_left, y4 + bh4 / 2,
                    label="domain parameters (CSV)")
    draw_arrow_right(ax, x_left + bw / 2, y4, x_mid - bw / 2)
    draw_arrow_right(ax, x_mid + bw / 2, y4, x_right - bw / 2)

    # ── Key outputs at bottom ──
    y_out = y4 - bh4 / 2 - 0.8
    ax.text(8, y_out, "Key Outputs",
            fontsize=12, fontweight="bold", ha="center", va="center",
            color="#333333")
    outputs = [
        "6 probabilistic ship domains (type x length, n >= 9,500)",
        "Risk classification: Forbidden / Desired / Caution / Safe",
        "Validation: 90.7-93.1% trajectories respect forbidden boundary across all groups",
    ]
    for i, out in enumerate(outputs):
        ax.text(8, y_out - 0.35 - i * 0.3, f">  {out}",
                fontsize=10, ha="center", va="center", color="#555555")

    # ── Save ──
    save_path = FIGURE_DIR / "methodology_overview.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved: {save_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
