"""
Step 03: Load CSSD data, clean, and filter to open sea.

Open sea is defined objectively as: distance to nearest land >= 5 NM.
Land boundaries are from Natural Earth 10m land polygons, which include
coastlines, riverbanks, and lake shores — correctly excluding inland
waterways and estuaries.

Input:  Partitioned parquet files from CSSD computation
        (e.g., ./cssd_out_2day/date=.../hour=.../part-*.parquet)
        data/ne_10m_land/ne_10m_land.shp (Natural Earth 10m land polygons)
Output: output/cssd_open_sea.parquet
"""

import pandas as pd
import numpy as np
import geopandas as gpd
from shapely.geometry import Point
from shapely.ops import nearest_points
from pathlib import Path
import time

# ============================================================================
# Config
# ============================================================================

CSSD_INPUT = Path("output/cssd_data/cssd_out_2day")
LAND_SHP = Path("data/ne_10m_land/ne_10m_land.shp")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

MIN_DIST_LAND_NM = 5.0   # open sea threshold: >= 5 NM from nearest land
LAND_BBOX = (2, 50, 18, 62)  # clip land polygons to study area


# ============================================================================
# 1. Load partitioned parquet
# ============================================================================

def load_cssd_data(cssd_input: Path) -> pd.DataFrame:
    """Read CSSD data from a single parquet file or a partitioned directory."""
    if not cssd_input.exists():
        raise FileNotFoundError(f"CSSD path not found: {cssd_input}")

    if cssd_input.is_file():
        print(f"[LOAD] Reading single file: {cssd_input}")
        df = pd.read_parquet(cssd_input)
    else:
        parquet_files = [f for f in cssd_input.rglob("*.parquet")
                         if f.parent != cssd_input]
        if not parquet_files:
            raise FileNotFoundError(f"No partitioned parquet files in {cssd_input}")
        print(f"[LOAD] Found {len(parquet_files)} parquet files")
        dfs = []
        for f in parquet_files:
            try:
                dfs.append(pd.read_parquet(f))
            except Exception as e:
                print(f"  WARNING: failed to read {f}: {e}")
        df = pd.concat(dfs, ignore_index=True)

    print(f"[LOAD] Total records: {len(df):,}")
    print(f"[LOAD] Unique own ships: {df['own_mmsi'].nunique():,}")
    return df


# ============================================================================
# 2. Clean
# ============================================================================

def clean_cssd(df: pd.DataFrame) -> pd.DataFrame:
    """Remove obviously invalid rows."""
    n_before = len(df)
    df2 = df.copy()

    for col in ("own_ship_length", "own_speed", "distance"):
        if col in df2.columns:
            df2[col] = pd.to_numeric(df2[col], errors="coerce")

    if "own_ship_length" in df2.columns:
        df2 = df2[df2["own_ship_length"] > 0]
    if "distance" in df2.columns:
        df2 = df2[df2["distance"] > 0]
    if "own_speed" in df2.columns:
        df2 = df2[(df2["own_speed"] >= 0) & (df2["own_speed"] < 50)]

    df2 = df2.dropna(subset=["distance", "relative_bearing"])

    n_after = len(df2)
    print(f"[CLEAN] {n_before:,} -> {n_after:,} ({n_before - n_after:,} removed)")
    return df2.reset_index(drop=True)


# ============================================================================
# 3. Distance to land calculation
# ============================================================================

def _haversine_nm(lat1, lon1, lat2, lon2):
    """Haversine distance in nautical miles."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * 3440.065 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def compute_distance_to_land(df: pd.DataFrame, land_shp: Path) -> pd.DataFrame:
    """
    For each CSSD record, compute distance to nearest land (NM).
    Uses grid-based deduplication (0.01 deg ~1 km) for efficiency.
    Points inside land polygons get dist = -1 (inland waterway).
    """
    print(f"[LAND] Loading land polygons: {land_shp}")
    land = gpd.read_file(land_shp, bbox=LAND_BBOX)
    land_union = land.union_all()
    land_boundary = land_union.boundary
    print(f"  Land polygons: {len(land)}, boundary type: {land_boundary.geom_type}")

    # Grid-based dedup (0.01 deg ≈ 1 km)
    df["_lat_r"] = (df["own_lat"] * 100).round() / 100
    df["_lon_r"] = (df["own_lon"] * 100).round() / 100
    df["_grid"] = df["_lat_r"].astype(str) + "_" + df["_lon_r"].astype(str)
    unique_pts = df[["_lat_r", "_lon_r", "_grid"]].drop_duplicates("_grid")
    print(f"  Unique grid points: {len(unique_pts):,}")

    print(f"  Computing distances...")
    t0 = time.time()
    results = {}
    for i, (_, row) in enumerate(unique_pts.iterrows()):
        p = Point(row["_lon_r"], row["_lat_r"])
        if land_union.contains(p):
            results[row["_grid"]] = -1.0
        else:
            _, nearest = nearest_points(p, land_boundary)
            results[row["_grid"]] = _haversine_nm(
                row["_lat_r"], row["_lon_r"], nearest.y, nearest.x)
        if (i + 1) % 5000 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            remaining = (len(unique_pts) - i - 1) / rate
            print(f"    {i+1}/{len(unique_pts)} ({rate:.0f} pts/s, "
                  f"~{remaining:.0f}s remaining)")

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s ({len(unique_pts) / elapsed:.0f} pts/s)")

    df["dist_land_nm"] = df["_grid"].map(results)
    df.drop(columns=["_lat_r", "_lon_r", "_grid"], inplace=True)

    n_inland = (df["dist_land_nm"] < 0).sum()
    print(f"  Inland/on-land points: {n_inland:,} ({n_inland / len(df) * 100:.1f}%)")
    return df


def filter_open_sea(df: pd.DataFrame, min_dist: float) -> pd.DataFrame:
    """Keep only records with distance to land >= min_dist NM."""
    n_before = len(df)
    df_out = df[df["dist_land_nm"] >= min_dist].reset_index(drop=True)
    print(f"[OPEN SEA] {n_before:,} -> {len(df_out):,} "
          f"({len(df_out) / n_before * 100:.1f}% retained, "
          f"threshold: >= {min_dist} NM from land)")
    return df_out


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Step 03: Load, Clean, and Filter CSSD Data")
    print("=" * 70)

    cssd_raw = load_cssd_data(CSSD_INPUT)
    cssd_clean = clean_cssd(cssd_raw)

    # Compute distance to land
    cssd_clean = compute_distance_to_land(cssd_clean, LAND_SHP)

    # Filter: >= 5 NM from land
    cssd_open_sea = filter_open_sea(cssd_clean, MIN_DIST_LAND_NM)

    # Save
    out_path = OUTPUT_DIR / "cssd_open_sea.parquet"
    cssd_open_sea.to_parquet(out_path, compression="zstd", index=False)
    print(f"\n[SAVE] {out_path} ({len(cssd_open_sea):,} records)")

    # Summary
    print("\n[SUMMARY]")
    print(f"  Ship types: {cssd_open_sea['own_ship_type'].value_counts().to_dict()}")
    print(f"  Distance range: [{cssd_open_sea['distance'].min():.3f}, "
          f"{cssd_open_sea['distance'].max():.3f}] NM")
    print(f"  Dist to land: [{cssd_open_sea['dist_land_nm'].min():.1f}, "
          f"{cssd_open_sea['dist_land_nm'].max():.1f}] NM")
