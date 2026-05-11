#!/usr/bin/env python3
"""
Step 03: Categorize CSSD data by traffic density, ship type, and speed.

No data is discarded. Instead, each CSSD record is classified into:
  - density_category: low / medium / high (based on local traffic density)
  - speed_category:   slow / medium / fast
  - ship type:        from AIS static data

Outputs:
  - output/cssd_data/cssd_categorized.parquet
  - output/figures/03_*.png

Usage:
  python 03_categorize_cssd.py
"""
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd
import contextily as ctx
from pyproj import Transformer
from collections import defaultdict

from config import (
    OUTPUT_ROOT, CSSD_OUTPUT_DIR, FIGURES_DIR,
    NUM_SECTORS, SECTOR_ANGLE_DEG,
)

# Density thresholds (unique ships per 0.05° grid cell)
CELL_SIZE = 0.05  # degrees
DENSITY_BINS = {
    "low":    (0,   50),   # open sea
    "medium": (50,  200),  # busy shipping lanes
    "high":   (200, 9999), # ports / narrow channels
}

SPEED_BINS = {
    "slow":   (0,  10),
    "medium": (10, 15),
    "fast":   (15, 50),
}


def compute_cell_density(interpolated_ships):
    """Count unique ships per grid cell across all time."""
    cell_ships = defaultdict(set)
    for mmsi, tracks in interpolated_ships.items():
        for tr in tracks:
            for lat, lon in zip(tr["lat"], tr["lon"]):
                ci = int(lat / CELL_SIZE)
                cj = int(lon / CELL_SIZE)
                cell_ships[(ci, cj)].add(int(mmsi))
    return {k: len(v) for k, v in cell_ships.items()}


def categorize(cssd_df, cell_density):
    """Add density_category and speed_category columns."""
    df = cssd_df.copy()

    # Density
    df["cell_density"] = df.apply(
        lambda r: cell_density.get(
            (int(r["own_lat"] / CELL_SIZE), int(r["own_lon"] / CELL_SIZE)), 0
        ), axis=1
    )
    conditions_d = []
    choices_d = []
    for cat, (lo, hi) in DENSITY_BINS.items():
        conditions_d.append((df["cell_density"] >= lo) & (df["cell_density"] < hi))
        choices_d.append(cat)
    df["density_category"] = np.select(conditions_d, choices_d, default="low")

    # Speed
    conditions_s = []
    choices_s = []
    for cat, (lo, hi) in SPEED_BINS.items():
        conditions_s.append((df["own_speed"] >= lo) & (df["own_speed"] < hi))
        choices_s.append(cat)
    df["speed_category"] = np.select(conditions_s, choices_s, default="other")

    return df


def print_summary(df):
    """Print categorized CSSD summary."""
    print(f"\n{'='*60}")
    print("CSSD Data Summary (ALL data, categorized)")
    print(f"{'='*60}")
    print(f"Total records:  {len(df):,}")
    print(f"Unique ships:   {df['own_mmsi'].nunique():,}")
    print(f"Distance range: {df['distance'].min():.4f} - {df['distance'].max():.4f} NM")

    print(f"\n--- By Density ---")
    for cat in ["low", "medium", "high"]:
        sub = df[df["density_category"] == cat]
        if len(sub) == 0:
            continue
        lo, hi = DENSITY_BINS[cat]
        print(f"  {cat:8s} ({lo:>3d}-{hi:>4d} ships/cell): "
              f"{len(sub):>6,} records, {sub['own_mmsi'].nunique():>5,} ships, "
              f"median dist={sub['distance'].median():.3f} NM")

    print(f"\n--- By Ship Type ---")
    for t, c in df["own_ship_type"].value_counts().head(8).items():
        print(f"  {t:16s}: {c:>6,}")

    print(f"\n--- By Speed ---")
    for cat in ["slow", "medium", "fast"]:
        sub = df[df["speed_category"] == cat]
        print(f"  {cat:8s}: {len(sub):>6,} records")


def generate_plots(df, cell_density):
    """Generate visualization plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    xmin, ymin = transformer.transform(4.85, 51.85)
    xmax, ymax = transformer.transform(14.3, 60.49)

    # --- Plot 1: Density categories on map ---
    fig, ax = plt.subplots(figsize=(14, 16))
    colors = {"low": "dodgerblue", "medium": "orange", "high": "red"}
    for cat in ["high", "medium", "low"]:  # plot low last (on top)
        sub = df[df["density_category"] == cat]
        if len(sub) == 0:
            continue
        x, y = transformer.transform(sub["own_lon"].values, sub["own_lat"].values)
        lo, hi = DENSITY_BINS[cat]
        ax.scatter(x, y, s=6, alpha=0.5, c=colors[cat],
                   label=f'{cat} ({lo}-{hi}): {len(sub):,}', zorder=3)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, zoom=7)
    ax.set_title("CSSD records by traffic density category", fontsize=14)
    ax.legend(markerscale=3, loc="upper left", fontsize=11, framealpha=0.9)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_density_categories_map.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 2: CSSD scatter by density category ---
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    for ax, cat in zip(axes, ["low", "medium", "high"]):
        sub = df[df["density_category"] == cat]
        if len(sub) == 0:
            ax.set_title(f"{cat} (n=0)")
            continue
        r = sub["distance"].values
        theta = np.radians(sub["relative_bearing"].values)
        x = r * np.sin(theta)
        y = r * np.cos(theta)
        ax.scatter(x, y, s=3, alpha=0.3, c=colors[cat], rasterized=True)
        ax.scatter(0, 0, marker="*", s=200, c="red", zorder=5)
        for radius in [0.5, 1.0, 1.5, 2.0]:
            circle = plt.Circle((0, 0), radius, fill=False, linestyle="--",
                                color="gray", alpha=0.3, linewidth=0.8)
            ax.add_patch(circle)
        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(-2.5, 2.5)
        ax.set_aspect("equal")
        ax.set_xlabel("Starboard / Port (NM)")
        ax.set_ylabel("Bow / Stern (NM)")
        lo, hi = DENSITY_BINS[cat]
        ax.set_title(f"{cat} density ({lo}-{hi})\n"
                     f"n={len(sub):,}, ships={sub['own_mmsi'].nunique():,}",
                     fontsize=11)
    fig.suptitle("CSSD scatter by traffic density", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_cssd_scatter_by_density.png", dpi=150)
    plt.close(fig)

    # --- Plot 3: Distance histogram by density ---
    fig, ax = plt.subplots(figsize=(10, 5))
    for cat, color in colors.items():
        sub = df[df["density_category"] == cat]
        if len(sub) == 0:
            continue
        ax.hist(sub["distance"], bins=80, alpha=0.5, color=color,
                label=f'{cat} (median={sub["distance"].median():.3f})', edgecolor="white")
    ax.set_xlabel("CSSD Distance (NM)")
    ax.set_ylabel("Count")
    ax.set_title("CSSD distance distribution by density category")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_cssd_distance_by_density.png", dpi=150)
    plt.close(fig)

    # --- Plot 4: Sector distribution ---
    fig, ax = plt.subplots(figsize=(12, 5))
    sector_counts = df["sector_id"].value_counts().sort_index()
    all_sectors = range(NUM_SECTORS)
    counts = [sector_counts.get(s, 0) for s in all_sectors]
    labels = [f"{int(s * SECTOR_ANGLE_DEG)}" for s in all_sectors]
    ax.bar(all_sectors, counts, color="steelblue", edgecolor="white")
    ax.set_xticks(all_sectors)
    ax.set_xticklabels(labels, rotation=45, fontsize=8)
    ax.set_xlabel(f"Sector (relative bearing, {SECTOR_ANGLE_DEG:.0f} deg each)")
    ax.set_ylabel("CSSD records")
    ax.set_title("CSSD records per sector (all categories)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_cssd_sector_distribution.png", dpi=150)
    plt.close(fig)

    print(f"Plots saved to: {FIGURES_DIR}")


def main():
    CSSD_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load CSSD data
    cssd_path = CSSD_OUTPUT_DIR / "cssd_all.parquet"
    if not cssd_path.exists():
        print(f"ERROR: {cssd_path} not found.")
        sys.exit(1)
    cssd_df = pd.read_parquet(cssd_path)
    print(f"Loaded {len(cssd_df):,} CSSD records")

    # Load interpolated ships for density computation
    interp_path = OUTPUT_ROOT / "interpolated_ships.pkl"
    print("Computing traffic density map...")
    with open(interp_path, "rb") as f:
        interp = pickle.load(f)
    cell_density = compute_cell_density(interp)
    del interp
    print(f"  Grid cells: {len(cell_density):,}")

    # Categorize
    print("Categorizing CSSD records...")
    df = categorize(cssd_df, cell_density)
    print_summary(df)

    # Save
    out_path = CSSD_OUTPUT_DIR / "cssd_categorized.parquet"
    df.to_parquet(out_path, compression="zstd", index=False)
    print(f"\nSaved: {out_path}")

    # Visualize
    print("\nGenerating plots...")
    generate_plots(df, cell_density)

    print(f"\n{'='*60}")
    print("Step 03 complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
