"""
Chapter 3 — Enhanced Data Description Visualizations

Generates three deliverables:
  1. EDA: Speed distribution by ship type + Speed vs Length relationship
  2. Data pipeline funnel diagram
  3. Integrated fleet overview (replaces Table 3.3 + Figure 3.2 + Figure 3.3)
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────────
PROJ   = Path("/home/jiujiu/ship_domain/ship_domain_final_version")
OUTPUT = PROJ / "output"
FIGDIR = OUTPUT / "figures"
IMGDIR = PROJ / "paper" / "img"

# ── style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif":  ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# Ship type display order (by importance for the study)
TYPE_ORDER = [
    "CARGO", "TANKER", "PASSENGER", "OTHER", "TUGTOW",
    "FISHING", "SAILING", "MILITARY", "HSC", "PLEASURE",
    "NOTAVAILABLE",
]
# Color palette (consistent across all plots)
TYPE_COLORS = {
    "CARGO":     "#2196F3",
    "TANKER":    "#F44336",
    "PASSENGER": "#4CAF50",
    "OTHER":     "#FF9800",
    "TUGTOW":    "#9C27B0",
    "FISHING":   "#795548",
    "SAILING":   "#00BCD4",
    "MILITARY":  "#607D8B",
    "HSC":       "#E91E63",
    "PLEASURE":  "#8BC34A",
    "NOTAVAILABLE": "#BDBDBD",
}


# ═══════════════════════════════════════════════════════════════════════════════
#  Load & prepare data
# ═══════════════════════════════════════════════════════════════════════════════

def load_trajectory_summary():
    """Build per-trajectory summary from interpolated_ships.pkl."""
    cache = Path("/tmp/eda_trajectory_summary.parquet")
    if cache.exists():
        return pd.read_parquet(cache)

    with open(OUTPUT / "interpolated_ships.pkl", "rb") as f:
        interp = pickle.load(f)

    rows = []
    for mmsi, tracks in interp.items():
        for tdata in tracks:
            sog = np.asarray(tdata["SOG"])
            rows.append({
                "mmsi": mmsi,
                "ship_type": tdata["ship_type"],
                "ship_length": tdata["ship_length"],
                "n_points": len(tdata["timestamp"]),
                "mean_sog": np.mean(sog),
                "median_sog": np.median(sog),
                "min_sog": np.min(sog),
                "max_sog": np.max(sog),
                "std_sog": np.std(sog),
                "duration_min": (tdata["timestamp"][-1] - tdata["timestamp"][0]) / 60,
            })
    df = pd.DataFrame(rows)
    df.to_parquet(cache)
    return df


def load_per_vessel_summary(df_traj):
    """Aggregate per-trajectory to per-vessel (one row per MMSI)."""
    # Use the longest trajectory for each vessel as representative
    idx = df_traj.groupby("mmsi")["n_points"].idxmax()
    df_vessel = df_traj.loc[idx].copy()
    # Add trajectory count per vessel
    traj_counts = df_traj.groupby("mmsi").size().rename("n_trajectories")
    df_vessel = df_vessel.merge(traj_counts, left_on="mmsi", right_index=True)
    return df_vessel


def load_sog_samples():
    """Sample actual SOG observations from interpolated ships (for speed distribution)."""
    cache = Path("/tmp/eda_sog_samples.parquet")
    if cache.exists():
        return pd.read_parquet(cache)

    with open(OUTPUT / "interpolated_ships.pkl", "rb") as f:
        interp = pickle.load(f)

    rng = np.random.default_rng(42)
    rows = []
    for mmsi, tracks in interp.items():
        for tdata in tracks:
            sog_arr = np.asarray(tdata["SOG"], dtype=float)
            # Sample up to 20 points per trajectory to keep size manageable
            if len(sog_arr) > 20:
                idx = rng.choice(len(sog_arr), 20, replace=False)
                sog_arr = sog_arr[idx]
            for s in sog_arr:
                rows.append({
                    "ship_type": tdata["ship_type"],
                    "ship_length": tdata["ship_length"],
                    "sog": s,
                })
    df = pd.DataFrame(rows)
    df.to_parquet(cache)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  1. EDA — Speed distribution + Speed vs Length
# ═══════════════════════════════════════════════════════════════════════════════



# ═══════════════════════════════════════════════════════════════════════════════
#  2. Data pipeline funnel diagram
# ═══════════════════════════════════════════════════════════════════════════════

def plot_pipeline_funnel():
    """
    Vertical funnel diagram showing data volume at each processing step.
    """
    steps = [
        ("Raw AIS messages",            "42,043,120",   "10 days, North Sea & Baltic Sea"),
        ("Dynamic messages\n(after format filtering)", "37,833,332", "Exclude static (Type 5) messages"),
        ("After speed/course\nfiltering (SOG > 5 kn)", "7,679,242", "Remove anchored, moored, invalid"),
        ("Trajectory construction\n(α-method, α = 0.05)", "846,675 trajectories\n(21,881 vessels)", "Split-point procedure"),
        ("After quality filtering\n(≥50 pts, hull area)", "18,418 trajectories\n(5,199 vessels)", "97.8% trajectories rejected"),
        ("Interpolation\n(30 s intervals)", "18,418 trajectories", "Linear interpolation"),
        ("CSSD computation\n(per-sector, 30-min window)", "290,773 records", "SSD → CSSD aggregation"),
        ("Open sea filtering\n(≥ 5 NM from land)", "171,265 records", "58.9% retained"),
    ]

    fig, ax = plt.subplots(figsize=(8, 8.5))
    ax.set_xlim(0, 10)
    y_spacing = 1.15
    ax.set_ylim(-0.5, (len(steps) - 1) * y_spacing + 0.8)
    ax.axis("off")

    # Color gradient from light to dark blue
    colors = plt.cm.Blues(np.linspace(0.15, 0.75, len(steps)))

    y_positions = [(len(steps) - 1 - i) * y_spacing for i in range(len(steps))]

    for i, (label, count, note) in enumerate(steps):
        y = y_positions[i]
        # Funnel width narrows
        width = 7.5 - i * 0.5
        x_center = 5.0
        x_left = x_center - width / 2

        # Box
        box = FancyBboxPatch(
            (x_left, y - 0.4), width, 0.8,
            boxstyle="round,pad=0.1",
            facecolor=colors[i], edgecolor="white", linewidth=1.5,
            alpha=0.9
        )
        ax.add_patch(box)

        # Step label (left-aligned in box)
        ax.text(x_center - 0.1, y + 0.08, label,
                ha="center", va="center", fontsize=9, fontweight="bold",
                color="white" if i > 2 else "black")

        # Count (right side)
        ax.text(x_center + width / 2 + 0.25, y + 0.08, count,
                ha="left", va="center", fontsize=9, fontweight="bold",
                color=colors[i])

        # Note (right side, smaller)
        ax.text(x_center + width / 2 + 0.25, y - 0.22, note,
                ha="left", va="center", fontsize=7, color="gray",
                style="italic")

        # Arrow to next step
        if i < len(steps) - 1:
            y_next = y_positions[i + 1]
            ax.annotate(
                "", xy=(x_center, y_next + 0.45), xytext=(x_center, y - 0.45),
                arrowprops=dict(arrowstyle="-|>", color="gray",
                                lw=1.5, mutation_scale=15)
            )

    ax.set_title("Data Processing Pipeline", fontsize=13, fontweight="bold",
                 pad=15)

    for path in [FIGDIR / "data_pipeline_funnel.png", IMGDIR / "data_pipeline_funnel.png"]:
        fig.savefig(path)
    plt.close(fig)
    print(f"  [2/3] Saved: data_pipeline_funnel.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  3. Integrated fleet overview (replaces Table 3.3 + Fig 3.2 + Fig 3.3)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_fleet_overview(df_vessel, df_sog):
    """
    Integrated 3-panel figure:
      (a) Vessel count by type (horizontal bar)
      (b) Ship length distribution by type (box plot)
      (c) SOG distribution by type (box plot, actual observations)
    """
    # Only known types (ship_length > 0 already ensured at extraction stage)
    valid_types = [t for t in TYPE_ORDER if t in df_vessel["ship_type"].values]
    df = df_vessel[df_vessel["ship_type"].isin(valid_types)].copy()
    df_sog_valid = df_sog[df_sog["ship_type"].isin(valid_types)].copy()

    # Sort by vessel count (descending)
    type_counts = df["ship_type"].value_counts()
    sorted_types = [t for t in valid_types if t in type_counts.index]
    sorted_types = sorted(sorted_types, key=lambda t: type_counts.get(t, 0), reverse=True)

    fig = plt.figure(figsize=(13, 5.5))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.1, 1.3, 1.3], wspace=0.08)

    # ── (a) Vessel count by type ──────────────────────────────────────────────
    ax_a = fig.add_subplot(gs[0])
    y_pos = np.arange(len(sorted_types))

    counts = [type_counts.get(t, 0) for t in sorted_types]
    bars = ax_a.barh(
        y_pos, counts,
        color=[TYPE_COLORS[t] for t in sorted_types],
        edgecolor="white", linewidth=0.5, height=0.7
    )
    # Add count labels
    for i, (bar, c) in enumerate(zip(bars, counts)):
        ax_a.text(bar.get_width() + max(counts) * 0.02, i,
                  f"{c:,}", va="center", fontsize=8)

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(sorted_types)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Number of Vessels")
    ax_a.set_title("(a) Vessel count by type")
    ax_a.set_xlim(0, max(counts) * 1.2)

    # ── (b) Ship length distribution ──────────────────────────────────────────
    ax_b = fig.add_subplot(gs[1])
    length_data = [df.loc[df["ship_type"] == t, "ship_length"].dropna().values
                   for t in sorted_types]

    bp_b = ax_b.boxplot(
        length_data, vert=False, patch_artist=True,
        showfliers=True,
        flierprops=dict(marker=".", markersize=2, alpha=0.3),
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(color="gray"),
        capprops=dict(color="gray"),
    )
    for i, patch in enumerate(bp_b["boxes"]):
        patch.set_facecolor(TYPE_COLORS[sorted_types[i]])
        patch.set_alpha(0.7)

    ax_b.set_yticks(range(1, len(sorted_types) + 1))
    ax_b.set_yticklabels([])  # shared with (a)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Ship Length (m)")
    ax_b.set_title("(b) Ship length distribution")

    # Add median annotations
    for i, data in enumerate(length_data):
        if len(data) > 0:
            med = np.median(data)
            ax_b.text(med, i + 1 + 0.35, f"{med:.0f} m",
                      ha="center", va="top", fontsize=7, color="gray")

    # ── (c) SOG distribution (actual observations) ──────────────────────────
    ax_c = fig.add_subplot(gs[2])
    speed_data = [df_sog_valid.loc[df_sog_valid["ship_type"] == t, "sog"].dropna().values
                  for t in sorted_types]

    bp_c = ax_c.boxplot(
        speed_data, vert=False, patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(color="gray"),
        capprops=dict(color="gray"),
    )
    for i, patch in enumerate(bp_c["boxes"]):
        patch.set_facecolor(TYPE_COLORS[sorted_types[i]])
        patch.set_alpha(0.7)

    ax_c.set_yticks(range(1, len(sorted_types) + 1))
    ax_c.set_yticklabels([])  # shared with (a)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("SOG (knots)")
    ax_c.set_title("(c) Speed distribution")

    # Add median annotations
    for i, data in enumerate(speed_data):
        if len(data) > 0:
            med = np.median(data)
            ax_c.text(med, i + 1 + 0.35, f"{med:.1f} kn",
                      ha="center", va="top", fontsize=7, color="gray")

    plt.tight_layout()

    for path in [FIGDIR / "fleet_overview_integrated.png", IMGDIR / "fleet_overview_integrated.png"]:
        fig.savefig(path)
    plt.close(fig)
    print(f"  [3/3] Saved: fleet_overview_integrated.png")


# ── Print summary table (for LaTeX) ──────────────────────────────────────────
def print_summary_table(df_vessel):
    """Print an enhanced Table 3.3 with median, trajectories, speed stats."""
    valid_types = [t for t in TYPE_ORDER if t in df_vessel["ship_type"].values]
    df = df_vessel[df_vessel["ship_type"].isin(valid_types)]

    print("\n── Enhanced Table 3.3 (sorted by count, with speed stats) ──")
    print(f"{'Type':<14} {'Count':>6} {'Traj':>6} {'Len Med':>8} {'Len Mean':>9} "
          f"{'SOG Med':>8} {'SOG Mean':>9} {'SOG Std':>8}")
    print("-" * 85)

    sorted_types = sorted(valid_types,
                          key=lambda t: len(df[df["ship_type"] == t]),
                          reverse=True)

    for t in sorted_types:
        sub = df[df["ship_type"] == t]
        n_vessels = sub["mmsi"].nunique()
        n_traj = len(sub)  # using largest trajectory per vessel, so = n_vessels
        # Get total trajectories from the full df
        print(f"{t:<14} {n_vessels:>6,} {n_traj:>6,} "
              f"{sub['ship_length'].median():>8.1f} {sub['ship_length'].mean():>9.1f} "
              f"{sub['mean_sog'].median():>8.1f} {sub['mean_sog'].mean():>9.1f} "
              f"{sub['mean_sog'].std():>8.2f}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Loading data...")
    df_traj = load_trajectory_summary()
    df_vessel = load_per_vessel_summary(df_traj)
    df_sog = load_sog_samples()
    print(f"  Loaded {len(df_traj)} trajectories, {len(df_vessel)} vessels, "
          f"{len(df_sog)} SOG samples\n")

    print("Generating figures...")
    plot_pipeline_funnel()
    plot_fleet_overview(df_vessel, df_sog)
    print_summary_table(df_vessel)
    print("\nDone!")
