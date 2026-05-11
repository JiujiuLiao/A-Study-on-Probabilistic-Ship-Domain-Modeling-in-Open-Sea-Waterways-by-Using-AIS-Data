"""
Generate CSSD computation pipeline diagram for Section 4.
High-level data-flow view: input → 3 stages → output, with record counts on arrows.
Detail is left to Algorithm 1.

Output: paper/img/cssd_pipeline.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "dejavuserif"

IMG_DIR = Path("paper/img")


def rounded_box(ax, xy, width, height, text, fc="#E3F2FD", ec="#1565C0",
                fontsize=10, text_color="black", lw=1.5, radius=0.015):
    x, y = xy
    box = mpatches.FancyBboxPatch(
        (x, y), width, height,
        boxstyle=f"round,pad={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(box)
    ax.text(x + width / 2, y + height / 2, text,
            ha="center", va="center", fontsize=fontsize,
            color=text_color, zorder=3, linespacing=1.5)


def arrow_with_label(ax, start, end, label=None, color="#333333"):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="->,head_width=0.18,head_length=0.1",
                                color=color, lw=1.8),
                zorder=1)
    if label:
        mx = (start[0] + end[0]) / 2
        my = start[1]
        ax.text(mx, my + 0.13, label,
                ha="center", va="center", fontsize=8,
                color="#444", fontstyle="italic")


def draw_pipeline():
    fig, ax = plt.subplots(figsize=(12, 2.2), dpi=300)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("auto")
    ax.axis("off")

    # ── Layout ──
    bw = 0.145        # box width
    bh = 0.52         # box height
    by = 0.22         # box y
    y_mid = by + bh / 2
    gap = 0.035       # arrow gap
    gap_23 = 0.08     # wider gap between Stage 2 and 3 for label

    # Input text
    inp_cx = 0.06
    # Stage boxes
    s1_x = 0.15
    s2_x = s1_x + bw + gap
    s3_x = s2_x + bw + gap_23
    # Output text
    out_cx = s3_x + bw + 0.08

    # ── Input (plain text) ──
    ax.text(inp_cx, y_mid + 0.02, "Interpolated\nTrajectories",
            ha="center", va="center", fontsize=9,
            fontweight="bold", color="#333")
    ax.text(inp_cx, y_mid - 0.22, "18,486 ships",
            ha="center", va="center", fontsize=7.5, color="#666")

    # ── Stage boxes (names only) ──
    rounded_box(ax, (s1_x, by), bw, bh,
                "Stage 1\n\nSSD\nComputation",
                fc="#E3F2FD", ec="#1565C0", fontsize=9)

    rounded_box(ax, (s2_x, by), bw, bh,
                "Stage 2\n\nCSSD\nAggregation",
                fc="#E3F2FD", ec="#1565C0", fontsize=9)

    rounded_box(ax, (s3_x, by), bw, bh,
                "Stage 3\n\nOpen Sea\nFiltering",
                fc="#E8F5E9", ec="#2E7D32", fontsize=9)

    # ── Output (plain text) ──
    ax.text(out_cx, y_mid + 0.02, "CSSD Records\n(open sea)",
            ha="center", va="center", fontsize=9,
            fontweight="bold", color="#333")
    ax.text(out_cx, y_mid - 0.22, "171,774 (58.9%)",
            ha="center", va="center", fontsize=7.5, color="#666")

    # ── Arrows with counts ──
    arrow_with_label(ax,
                     (inp_cx + 0.05, y_mid), (s1_x - 0.005, y_mid))
    arrow_with_label(ax,
                     (s1_x + bw + 0.005, y_mid), (s2_x - 0.005, y_mid))
    arrow_with_label(ax,
                     (s2_x + bw + 0.005, y_mid), (s3_x - 0.005, y_mid))
    arrow_with_label(ax,
                     (s3_x + bw + 0.005, y_mid), (out_cx - 0.05, y_mid))

    # Count label below arrow between Stage 2 → Stage 3
    mid23_x = (s2_x + bw + s3_x) / 2
    ax.text(mid23_x, y_mid - 0.22, "291,532",
            ha="center", va="center", fontsize=7.5,
            color="#555", fontstyle="italic")

    plt.tight_layout(pad=0.2)
    out = IMG_DIR / "cssd_pipeline.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08,
                facecolor="white")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    draw_pipeline()
