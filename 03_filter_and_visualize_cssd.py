#!/usr/bin/env python3
"""
Step 03: Filter CSSD data to open sea regions and visualize.

This script:
  1. Loads the global CSSD data from Step 02
  2. Filters by open sea regions (only own_ship position matters)
  3. Splits by ship type and speed category
  4. Generates scatter plots and statistics for each subset
  5. Saves filtered datasets for Step 04 (alpha-domain modeling)

Outputs:
  - output/cssd_data/cssd_open_sea.parquet       (all open-sea CSSD)
  - output/cssd_data/by_type_speed/*.parquet      (per ship-type + speed)
  - output/figures/03_*.png                       (visualizations)

Usage:
  python 03_filter_and_visualize_cssd.py
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

from config import (
    OUTPUT_ROOT, CSSD_OUTPUT_DIR, FIGURES_DIR,
    OPEN_SEA_REGIONS, NUM_SECTORS, SECTOR_ANGLE_DEG,
)


# ==============================================================================
# Region filtering
# ==============================================================================

def filter_by_open_sea(cssd_df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter CSSD data to keep only records where the own ship is located
    within one of the defined open sea regions.
    """
    print("=" * 70)
    print("Filtering CSSD data to open sea regions")
    print("=" * 70)
    print(f"Input records: {len(cssd_df):,}")

    masks = []
    for name, bounds in OPEN_SEA_REGIONS.items():
        mask = (
            (cssd_df["own_lon"] >= bounds["lon_min"])
            & (cssd_df["own_lon"] <= bounds["lon_max"])
            & (cssd_df["own_lat"] >= bounds["lat_min"])
            & (cssd_df["own_lat"] <= bounds["lat_max"])
        )
        n = mask.sum()
        print(f"  {name}: {n:,} records ({bounds['description']})")
        masks.append(mask)

    combined_mask = masks[0]
    for m in masks[1:]:
        combined_mask = combined_mask | m

    filtered = cssd_df[combined_mask].copy()
    print(f"\nTotal open-sea records: {len(filtered):,} "
          f"({len(filtered) / len(cssd_df) * 100:.1f}% of all)")
    print(f"Unique ships: {filtered['own_mmsi'].nunique():,}")

    return filtered


# ==============================================================================
# Speed categorization
# ==============================================================================

SPEED_CATEGORIES = {
    "slow":   (0,  10),   # < 10 knots
    "medium": (10, 15),   # 10-15 knots
    "fast":   (15, 50),   # > 15 knots
}


def categorize_speed(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'speed_category' column based on own_speed."""
    df = df.copy()
    conditions = []
    choices = []
    for cat_name, (lo, hi) in SPEED_CATEGORIES.items():
        conditions.append((df["own_speed"] >= lo) & (df["own_speed"] < hi))
        choices.append(cat_name)
    df["speed_category"] = np.select(conditions, choices, default="other")
    return df


# ==============================================================================
# Visualization
# ==============================================================================

def plot_cssd_scatter(df: pd.DataFrame, title: str, ax=None, max_dist=2.5):
    """Plot CSSD data as scatter in Cartesian coordinates (bow = up)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))

    r = df["distance"].values
    theta = np.radians(df["relative_bearing"].values)

    # Convert: 0=bow=up, 90=starboard=right
    x = r * np.sin(theta)   # East-West (starboard = positive)
    y = r * np.cos(theta)   # North-South (bow = positive)

    ax.scatter(x, y, s=3, alpha=0.3, c="steelblue", rasterized=True)
    ax.scatter(0, 0, marker="*", s=200, c="red", zorder=5, label="Own ship")

    # Reference circles
    for radius in [0.5, 1.0, 1.5, 2.0]:
        circle = plt.Circle((0, 0), radius, fill=False, linestyle="--",
                             color="gray", alpha=0.3, linewidth=0.8)
        ax.add_patch(circle)

    ax.axhline(0, color="gray", alpha=0.3, linewidth=0.5)
    ax.axvline(0, color="gray", alpha=0.3, linewidth=0.5)

    ax.set_xlim(-max_dist, max_dist)
    ax.set_ylim(-max_dist, max_dist)
    ax.set_aspect("equal")
    ax.set_xlabel("Starboard / Port (NM)")
    ax.set_ylabel("Bow / Stern (NM)")
    ax.set_title(f"{title}\n(n={len(df):,})", fontsize=11)
    ax.legend(loc="upper right", fontsize=9)

    return ax


def plot_sector_distribution(df: pd.DataFrame, title: str, ax=None):
    """Plot the number of CSSD records per sector as a bar chart."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))

    sector_counts = df["sector_id"].value_counts().sort_index()
    all_sectors = range(NUM_SECTORS)
    counts = [sector_counts.get(s, 0) for s in all_sectors]
    labels = [f"{int(s * SECTOR_ANGLE_DEG)}" for s in all_sectors]

    ax.bar(all_sectors, counts, color="steelblue", edgecolor="white")
    ax.set_xticks(all_sectors)
    ax.set_xticklabels(labels, rotation=45, fontsize=8)
    ax.set_xlabel(f"Sector (relative bearing, {SECTOR_ANGLE_DEG:.0f} deg each)")
    ax.set_ylabel("CSSD records")
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    return ax


def plot_distance_by_sector(df: pd.DataFrame, title: str, ax=None):
    """Box plot of distances per sector."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 4))

    sector_data = []
    sector_labels = []
    for s in range(NUM_SECTORS):
        d = df[df["sector_id"] == s]["distance"].values
        if len(d) > 0:
            sector_data.append(d)
            sector_labels.append(f"{int(s * SECTOR_ANGLE_DEG)}")
        else:
            sector_data.append([])
            sector_labels.append(f"{int(s * SECTOR_ANGLE_DEG)}")

    bp = ax.boxplot(sector_data, labels=sector_labels, patch_artist=True,
                    showfliers=False, widths=0.6)
    for patch in bp["boxes"]:
        patch.set_facecolor("steelblue")
        patch.set_alpha(0.6)

    ax.set_xlabel(f"Sector (relative bearing, {SECTOR_ANGLE_DEG:.0f} deg each)")
    ax.set_ylabel("Distance (NM)")
    ax.set_title(title, fontsize=11)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.grid(axis="y", alpha=0.3)

    return ax


def generate_all_plots(open_sea_df: pd.DataFrame):
    """Generate comprehensive visualization plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # --- Plot 1: Overall open-sea CSSD scatter ---
    fig, ax = plt.subplots(figsize=(8, 8))
    plot_cssd_scatter(open_sea_df, "All open-sea CSSD data", ax=ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_cssd_scatter_all.png", dpi=150)
    plt.close(fig)

    # --- Plot 2: Scatter by ship type (top 4) ---
    type_counts = open_sea_df["own_ship_type"].value_counts()
    top_types = type_counts.head(4).index.tolist()

    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    for ax, ship_type in zip(axes.flat, top_types):
        subset = open_sea_df[open_sea_df["own_ship_type"] == ship_type]
        plot_cssd_scatter(subset, f"{ship_type}", ax=ax)
    fig.suptitle("CSSD scatter by ship type (open sea)", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_cssd_scatter_by_type.png", dpi=150)
    plt.close(fig)

    # --- Plot 3: Scatter by speed category ---
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    for ax, (cat_name, (lo, hi)) in zip(axes, SPEED_CATEGORIES.items()):
        subset = open_sea_df[open_sea_df["speed_category"] == cat_name]
        plot_cssd_scatter(subset, f"Speed: {cat_name} ({lo}-{hi} kn)", ax=ax)
    fig.suptitle("CSSD scatter by speed category (open sea)", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_cssd_scatter_by_speed.png", dpi=150)
    plt.close(fig)

    # --- Plot 4: Sector distribution ---
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    plot_sector_distribution(open_sea_df, "CSSD records per sector (all types)", ax=axes[0])
    plot_distance_by_sector(open_sea_df, "Distance distribution per sector", ax=axes[1])
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_cssd_sector_analysis.png", dpi=150)
    plt.close(fig)

    # --- Plot 5: Distance histogram ---
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(open_sea_df["distance"], bins=100, color="steelblue",
            edgecolor="white", alpha=0.8)
    ax.axvline(open_sea_df["distance"].median(), color="red", linestyle="--",
               label=f"Median: {open_sea_df['distance'].median():.3f} NM")
    ax.axvline(np.percentile(open_sea_df["distance"], 5), color="orange",
               linestyle="--",
               label=f"5th pctl: {np.percentile(open_sea_df['distance'], 5):.3f} NM")
    ax.set_xlabel("CSSD Distance (NM)")
    ax.set_ylabel("Count")
    ax.set_title("CSSD distance distribution (open sea)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_cssd_distance_hist.png", dpi=150)
    plt.close(fig)

    print(f"Plots saved to: {FIGURES_DIR}")


# ==============================================================================
# Save filtered subsets
# ==============================================================================

def save_subsets(open_sea_df: pd.DataFrame):
    """Split by ship type + speed and save individual parquet files."""
    out_dir = CSSD_OUTPUT_DIR / "by_type_speed"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Only save types with enough data
    min_records = 100
    type_counts = open_sea_df["own_ship_type"].value_counts()
    valid_types = type_counts[type_counts >= min_records].index.tolist()

    saved = 0
    for ship_type in valid_types:
        type_df = open_sea_df[open_sea_df["own_ship_type"] == ship_type]
        for speed_cat in SPEED_CATEGORIES:
            subset = type_df[type_df["speed_category"] == speed_cat]
            if len(subset) < 50:
                continue
            fname = f"{ship_type}_{speed_cat}.parquet"
            subset.to_parquet(out_dir / fname, compression="zstd", index=False)
            saved += 1
            print(f"  {fname}: {len(subset):,} records, "
                  f"{subset['own_mmsi'].nunique()} ships")

    print(f"\nSaved {saved} subset files to: {out_dir}")


# ==============================================================================
# Print statistics
# ==============================================================================

def print_statistics(df: pd.DataFrame, label: str = ""):
    """Print summary statistics for a CSSD DataFrame."""
    print(f"\n--- Statistics: {label} ---")
    print(f"  Records: {len(df):,}")
    print(f"  Unique own ships: {df['own_mmsi'].nunique():,}")
    print(f"  Records/ship: {len(df) / max(1, df['own_mmsi'].nunique()):.1f}")
    print(f"  Distance: min={df['distance'].min():.4f}, "
          f"median={df['distance'].median():.3f}, "
          f"mean={df['distance'].mean():.3f}, "
          f"max={df['distance'].max():.3f} NM")
    print(f"  5th percentile: {np.percentile(df['distance'], 5):.4f} NM")

    print(f"\n  Ship types:")
    for t, c in df["own_ship_type"].value_counts().head(8).items():
        print(f"    {t}: {c:,}")

    if "speed_category" in df.columns:
        print(f"\n  Speed categories:")
        for cat, c in df["speed_category"].value_counts().items():
            print(f"    {cat}: {c:,}")


# ==============================================================================
# Main
# ==============================================================================

def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load CSSD data
    cssd_path = CSSD_OUTPUT_DIR / "cssd_all.parquet"
    if not cssd_path.exists():
        print(f"ERROR: {cssd_path} not found. Run 02_compute_cssd.py first.")
        sys.exit(1)

    print("Loading CSSD data...")
    cssd_df = pd.read_parquet(cssd_path)
    print(f"Loaded {len(cssd_df):,} records")

    # Filter to open sea
    open_sea_df = filter_by_open_sea(cssd_df)

    # Add speed categories
    open_sea_df = categorize_speed(open_sea_df)

    # Statistics
    print_statistics(open_sea_df, "Open Sea CSSD")

    # Save open-sea CSSD
    out_path = CSSD_OUTPUT_DIR / "cssd_open_sea.parquet"
    open_sea_df.to_parquet(out_path, compression="zstd", index=False)
    print(f"\nOpen-sea CSSD saved to: {out_path}")

    # Save subsets by type + speed
    print("\nSaving subsets by ship type + speed...")
    save_subsets(open_sea_df)

    # Generate plots
    print("\nGenerating visualizations...")
    generate_all_plots(open_sea_df)

    print(f"\n{'=' * 70}")
    print("Step 03 complete!")
    print(f"  Open-sea CSSD records: {len(open_sea_df):,}")
    print(f"  Figures saved to: {FIGURES_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
