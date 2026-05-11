#!/usr/bin/env python3
"""
02b — Per-sector CSSD computation (Zhang & Meng 2019 method)
=============================================================

At each interpolated time step, for each own ship:
  1. Find all target ships within 2.0 NM (via KD-tree + precise interpolation)
  2. Compute bearing → relative bearing → sector (24 sectors, 15° each)
  3. In each occupied sector, keep only the nearest target → SSD
  4. Aggregate: min(SSD) per (own_mmsi, sector_id, 30-min window) → CSSD

Uses interpolated_ships.pkl directly — bypasses pytsa freeze() for ~20-50x speedup.
KD-trees are cached per 300s time bucket; target positions are interpolated to the
exact own-ship timestamp using pre-computed arrays (numpy searchsorted + lerp).

Output:
  output/cssd_data/cssd_persector.parquet
  output/cssd_data/cssd_persector.csv
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import pickle
import time
import numpy as np
import pandas as pd
from pathlib import Path
from multiprocessing import Pool
from scipy.spatial import cKDTree

from config import OUTPUT_ROOT, CSSD_OUTPUT_DIR

# ======================================================================
# Parameters
# ======================================================================
QUERY_RADIUS_NM   = 2.5     # KD-tree pre-filter radius
STRICT_DISTANCE_NM = 2.0    # SSD maximum distance
MAX_INTERP_GAP_S   = 600    # Max gap (s) for target interpolation quality
SECTOR_ANGLE_DEG   = 15.0   # 360 / 24 sectors
NUM_SECTORS         = 24
CSSD_WINDOW_S       = 1800  # 30-minute aggregation window
BUCKET_SECONDS      = 300   # KD-tree cache granularity (5 min)
NUM_WORKERS         = 12
R_EARTH_NM          = 3440.065

# Expanded query radius for KD-tree to account for ship movement within bucket.
# At 30 kn max speed, 150 s max offset → ~1.25 NM position error per ship.
EXPANDED_QUERY_NM = QUERY_RADIUS_NM + 1.5   # 4.0 NM

# ======================================================================
# Module-level globals (set before fork, shared via copy-on-write)
# ======================================================================
_interp_lookup  = None   # MMSI -> {t, lat, lon, cog, sog, ship_type, ship_length}
_bucket_ships   = None   # bucket_t -> (mmsi_arr, lat_arr, lon_arr)
_own_buckets    = None   # bucket_t -> structured numpy array of own-ship points

# Structured dtype for own-ship points
_own_dtype = np.dtype([
    ("t",    np.int64),
    ("mmsi", np.int64),
    ("lat",  np.float64),
    ("lon",  np.float64),
    ("sog",  np.float64),
    ("cog",  np.float64),
])

# Structured dtype for results
_result_dtype = np.dtype([
    ("own_mmsi",     np.int64),
    ("target_mmsi",  np.int64),
    ("timestamp",    np.int64),
    ("distance",     np.float32),
    ("sector_id",    np.int32),
    ("window_id",    np.int64),
    ("own_lat",      np.float64),
    ("own_lon",      np.float64),
    ("own_course",   np.float64),
    ("own_speed",    np.float64),
    ("target_lat",   np.float64),
    ("target_lon",   np.float64),
    ("target_course", np.float64),
    ("target_speed", np.float64),
    ("bearing",      np.float32),
    ("relative_bearing", np.float32),
])


# ======================================================================
# Build lookup tables
# ======================================================================

def build_interp_lookup(interpolated_ships):
    """MMSI -> sorted numpy arrays for fast interpolation."""
    lookup = {}
    for mmsi, tracks in interpolated_ships.items():
        all_t, all_lat, all_lon, all_cog, all_sog = [], [], [], [], []
        ship_type = "UNKNOWN"
        ship_length = None
        for tr in tracks:
            all_t.extend(tr["timestamp"])
            all_lat.extend(tr["lat"])
            all_lon.extend(tr["lon"])
            all_cog.extend(tr["COG"])
            all_sog.extend(tr["SOG"])
            ship_type = tr.get("ship_type", "UNKNOWN")
            ship_length = tr.get("ship_length")
        if not all_t:
            continue
        sort_idx = np.argsort(all_t)
        lookup[int(mmsi)] = {
            "t":   np.array(all_t,   dtype=np.int64)[sort_idx],
            "lat": np.array(all_lat, dtype=np.float64)[sort_idx],
            "lon": np.array(all_lon, dtype=np.float64)[sort_idx],
            "cog": np.array(all_cog, dtype=np.float64)[sort_idx],
            "sog": np.array(all_sog, dtype=np.float64)[sort_idx],
            "ship_type":   ship_type,
            "ship_length": float(ship_length) if ship_length is not None else np.nan,
        }
    return lookup


def build_bucket_ships(interp_lookup, bucket_seconds):
    """For each time bucket, collect one representative position per ship."""
    # Vectorised: concatenate all points, assign to buckets, deduplicate per MMSI
    arrays_m, arrays_lat, arrays_lon, arrays_bt = [], [], [], []
    for mmsi, data in interp_lookup.items():
        n = len(data["t"])
        bt = (data["t"] // bucket_seconds * bucket_seconds).astype(np.int64)
        arrays_m.append(np.full(n, mmsi, dtype=np.int64))
        arrays_lat.append(data["lat"])
        arrays_lon.append(data["lon"])
        arrays_bt.append(bt)

    all_m   = np.concatenate(arrays_m)
    all_lat = np.concatenate(arrays_lat)
    all_lon = np.concatenate(arrays_lon)
    all_bt  = np.concatenate(arrays_bt)

    # Sort by bucket then MMSI for efficient dedup
    order = np.lexsort((all_m, all_bt))
    all_bt  = all_bt[order]
    all_m   = all_m[order]
    all_lat = all_lat[order]
    all_lon = all_lon[order]

    # Find bucket boundaries
    unique_bt, bt_starts = np.unique(all_bt, return_index=True)
    bt_ends = np.append(bt_starts[1:], len(all_bt))

    bucket_ships = {}
    for i, bt in enumerate(unique_bt):
        s, e = bt_starts[i], bt_ends[i]
        b_m   = all_m[s:e]
        b_lat = all_lat[s:e]
        b_lon = all_lon[s:e]
        # Keep first occurrence per MMSI (already sorted by MMSI within bucket)
        _, uid = np.unique(b_m, return_index=True)
        bucket_ships[int(bt)] = (b_m[uid], b_lat[uid], b_lon[uid])

    return bucket_ships


def build_own_buckets(interp_lookup, bucket_seconds):
    """Group all own-ship interpolated points by time bucket."""
    arrays = []
    for mmsi, data in interp_lookup.items():
        n = len(data["t"])
        arr = np.empty(n, dtype=_own_dtype)
        arr["t"]    = data["t"]
        arr["mmsi"] = mmsi
        arr["lat"]  = data["lat"]
        arr["lon"]  = data["lon"]
        arr["sog"]  = data["sog"]
        arr["cog"]  = data["cog"]
        arrays.append(arr)

    all_pts = np.concatenate(arrays)
    bt_arr  = (all_pts["t"] // bucket_seconds * bucket_seconds).astype(np.int64)

    order   = np.argsort(bt_arr)
    all_pts = all_pts[order]
    bt_arr  = bt_arr[order]

    unique_bt, bt_starts = np.unique(bt_arr, return_index=True)
    bt_ends = np.append(bt_starts[1:], len(all_pts))

    own_buckets = {}
    for i, bt in enumerate(unique_bt):
        own_buckets[int(bt)] = all_pts[bt_starts[i]:bt_ends[i]]

    return own_buckets


# ======================================================================
# Worker function (runs in forked child process)
# ======================================================================

def process_bucket(bucket_t):
    """Process one 300 s time bucket: build KD-tree, compute per-sector SSD,
    aggregate to local CSSD, return structured numpy array."""

    own_pts = _own_buckets.get(bucket_t)
    if own_pts is None or len(own_pts) == 0:
        return None

    ship_data = _bucket_ships.get(bucket_t)
    if ship_data is None or len(ship_data[0]) < 2:
        return None

    mmsis_tree, lats_tree, lons_tree = ship_data

    # ---- Build KD-tree in approximate NM coordinates ----
    mean_lat = np.mean(lats_tree)
    cos_lat  = max(np.cos(np.radians(mean_lat)), 1e-6)
    xy_tree  = np.column_stack([lons_tree * cos_lat * 60.0, lats_tree * 60.0])
    tree     = cKDTree(xy_tree)

    # ---- Iterate own-ship points ----
    local_cssd = {}   # (own_mmsi, sector_id, window_id) -> (distance, record_tuple)
    n_ssd = 0

    for p_idx in range(len(own_pts)):
        pt = own_pts[p_idx]
        t        = int(pt["t"])
        own_mmsi = int(pt["mmsi"])
        own_lat  = float(pt["lat"])
        own_lon  = float(pt["lon"])
        own_sog  = float(pt["sog"])
        own_cog  = float(pt["cog"])

        own_xy = np.array([own_lon * cos_lat * 60.0, own_lat * 60.0])
        cand_idx = tree.query_ball_point(own_xy, r=EXPANDED_QUERY_NM)
        if not cand_idx:
            continue

        # Unique target MMSIs (exclude self)
        cand_mmsis = set()
        for ci in cand_idx:
            m = int(mmsis_tree[ci])
            if m != own_mmsi:
                cand_mmsis.add(m)
        if not cand_mmsis:
            continue

        window_id = t // CSSD_WINDOW_S

        # Pre-compute own-ship radians
        lat1r = np.radians(own_lat)
        lon1r = np.radians(own_lon)
        cos_lat1 = np.cos(lat1r)
        sin_lat1 = np.sin(lat1r)

        sector_best = {}   # sector_id -> (distance, record_tuple)

        for tgt_mmsi in cand_mmsis:
            tgt = _interp_lookup.get(tgt_mmsi)
            if tgt is None:
                continue

            # ---- Interpolate target to exact time t ----
            ts_arr = tgt["t"]
            idx = np.searchsorted(ts_arr, t)
            if idx == 0 or idx >= len(ts_arr):
                continue
            t_left  = int(ts_arr[idx - 1])
            t_right = int(ts_arr[idx])
            gap = t_right - t_left
            if gap > MAX_INTERP_GAP_S or gap <= 0:
                continue
            alpha = (t - t_left) / gap

            tgt_lat = tgt["lat"][idx-1] + alpha * (tgt["lat"][idx] - tgt["lat"][idx-1])
            tgt_lon = tgt["lon"][idx-1] + alpha * (tgt["lon"][idx] - tgt["lon"][idx-1])
            tgt_sog = tgt["sog"][idx-1] + alpha * (tgt["sog"][idx] - tgt["sog"][idx-1])
            # Circular interpolation for COG
            cog_l = tgt["cog"][idx-1]
            cog_r = tgt["cog"][idx]
            dcog  = ((cog_r - cog_l + 180.0) % 360.0) - 180.0
            tgt_cog = (cog_l + alpha * dcog) % 360.0

            # ---- Haversine distance ----
            lat2r = np.radians(tgt_lat)
            lon2r = np.radians(tgt_lon)
            dlat  = lat2r - lat1r
            dlon  = lon2r - lon1r
            a = (np.sin(dlat * 0.5) ** 2 +
                 cos_lat1 * np.cos(lat2r) * np.sin(dlon * 0.5) ** 2)
            d = 2.0 * R_EARTH_NM * np.arcsin(np.sqrt(min(a, 1.0)))

            if d > STRICT_DISTANCE_NM:
                continue

            # ---- Bearing & sector ----
            sin_dlon = np.sin(dlon)
            cos_lat2 = np.cos(lat2r)
            brg = np.degrees(np.arctan2(
                sin_dlon * cos_lat2,
                cos_lat1 * np.sin(lat2r) - sin_lat1 * cos_lat2 * np.cos(dlon)
            ))
            brg = (brg + 360.0) % 360.0

            if np.isnan(own_cog):
                continue
            rel_brg   = (brg - own_cog) % 360.0
            sector_id = int(rel_brg // SECTOR_ANGLE_DEG)
            if sector_id < 0 or sector_id >= NUM_SECTORS:
                continue

            # ---- Per-sector nearest ----
            if sector_id not in sector_best or d < sector_best[sector_id][0]:
                sector_best[sector_id] = (
                    d, tgt_mmsi,
                    tgt_lat, tgt_lon, tgt_cog, tgt_sog,
                    brg, rel_brg,
                )

        # ---- Update local CSSD aggregator ----
        for sector_id, (d, tm, tla, tlo, tc, ts_val, brg, rb) in sector_best.items():
            key = (own_mmsi, sector_id, window_id)
            if key not in local_cssd or d < local_cssd[key][0]:
                local_cssd[key] = (
                    d,
                    (own_mmsi, tm, t, d, sector_id, window_id,
                     own_lat, own_lon, own_cog, own_sog,
                     tla, tlo, tc, ts_val, brg, rb),
                )
            n_ssd += 1

    # ---- Pack results into structured array ----
    if not local_cssd:
        return None

    out = np.empty(len(local_cssd), dtype=_result_dtype)
    for i, (key, (d, rec)) in enumerate(local_cssd.items()):
        out[i] = rec

    return out


# ======================================================================
# Main
# ======================================================================

def main():
    global _interp_lookup, _bucket_ships, _own_buckets

    CSSD_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    interp_path = OUTPUT_ROOT / "interpolated_ships.pkl"
    if not interp_path.exists():
        print(f"ERROR: {interp_path} not found.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Phase 0: Load & build lookup tables
    # ------------------------------------------------------------------
    print(f"{'='*70}")
    print("[Phase 0] Loading interpolated ships & building lookup tables...")
    print("=" * 70)
    t0 = time.time()

    with open(interp_path, "rb") as f:
        interpolated_ships = pickle.load(f)
    print(f"  Ships loaded: {len(interpolated_ships)}")

    _interp_lookup = build_interp_lookup(interpolated_ships)
    del interpolated_ships
    print(f"  interp_lookup entries: {len(_interp_lookup):,}")

    total_pts = sum(len(d["t"]) for d in _interp_lookup.values())
    print(f"  Total interpolated points: {total_pts:,}")
    print(f"  Elapsed: {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------
    # Phase 1: Build KD-tree bucket data & own-ship buckets
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("[Phase 1] Building time-bucket spatial index...")
    print("=" * 70)
    t0 = time.time()

    _bucket_ships = build_bucket_ships(_interp_lookup, BUCKET_SECONDS)
    _own_buckets  = build_own_buckets(_interp_lookup, BUCKET_SECONDS)

    n_buckets = len(_own_buckets)
    avg_own   = total_pts / max(n_buckets, 1)
    avg_ships = np.mean([len(v[0]) for v in _bucket_ships.values()])
    print(f"  Time buckets: {n_buckets:,}")
    print(f"  Avg own-ship points/bucket: {avg_own:.0f}")
    print(f"  Avg ships in KD-tree/bucket: {avg_ships:.0f}")
    print(f"  Expanded query radius: {EXPANDED_QUERY_NM:.1f} NM")
    print(f"  Elapsed: {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------
    # Phase 2: Per-sector SSD + CSSD aggregation (parallel)
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"[Phase 2] Per-sector CSSD computation (workers={NUM_WORKERS})...")
    print(f"  Sectors: {NUM_SECTORS} × {SECTOR_ANGLE_DEG:.0f}°")
    print(f"  CSSD window: {CSSD_WINDOW_S}s ({CSSD_WINDOW_S//60} min)")
    print(f"  Distance threshold: {STRICT_DISTANCE_NM} NM")
    print("=" * 70)
    t0 = time.time()

    bucket_list = sorted(_own_buckets.keys())

    # Global CSSD aggregator: (own_mmsi, sector_id, window_id) -> record
    cssd_best_dist = {}  # key -> float
    cssd_records   = {}  # key -> result_dtype tuple

    done = 0
    n_local_cssd = 0

    with Pool(NUM_WORKERS) as pool:
        for result in pool.imap_unordered(process_bucket, bucket_list, chunksize=20):
            done += 1
            if result is not None:
                # Merge into global aggregator
                for rec in result:
                    key = (int(rec["own_mmsi"]), int(rec["sector_id"]),
                           int(rec["window_id"]))
                    d = float(rec["distance"])
                    if key not in cssd_best_dist or d < cssd_best_dist[key]:
                        cssd_best_dist[key] = d
                        cssd_records[key] = rec
                n_local_cssd += len(result)

            if done % 500 == 0 or done == len(bucket_list):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 0.01)
                eta = (len(bucket_list) - done) / max(rate, 0.01)
                print(f"  [{done:,}/{len(bucket_list):,}] "
                      f"CSSD keys: {len(cssd_records):,}  "
                      f"elapsed: {elapsed:.0f}s  ETA: {eta:.0f}s")

    print(f"  Total CSSD records: {len(cssd_records):,}")
    print(f"  Intermediate SSD batches received: {n_local_cssd:,}")
    print(f"  Elapsed: {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------
    # Phase 3: Build DataFrame & add metadata
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("[Phase 3] Building output DataFrame...")
    print("=" * 70)
    t0 = time.time()

    records_arr = np.array(list(cssd_records.values()), dtype=_result_dtype)
    del cssd_records, cssd_best_dist

    df = pd.DataFrame({
        "own_mmsi":         records_arr["own_mmsi"],
        "target_mmsi":      records_arr["target_mmsi"],
        "timestamp":        records_arr["timestamp"],
        "distance":         records_arr["distance"],
        "sector_id":        records_arr["sector_id"],
        "own_lat":          records_arr["own_lat"],
        "own_lon":          records_arr["own_lon"],
        "own_course":       records_arr["own_course"],
        "own_speed":        records_arr["own_speed"],
        "target_lat":       records_arr["target_lat"],
        "target_lon":       records_arr["target_lon"],
        "target_course":    records_arr["target_course"],
        "target_speed":     records_arr["target_speed"],
        "bearing":          records_arr["bearing"],
        "relative_bearing": records_arr["relative_bearing"],
    })
    del records_arr

    # Add ship type & length from interp_lookup
    def get_attr(mmsi, attr, default):
        ship = _interp_lookup.get(int(mmsi))
        if ship is None:
            return default
        return ship.get(attr, default)

    df["own_ship_type"]      = df["own_mmsi"].apply(lambda m: get_attr(m, "ship_type", "UNKNOWN"))
    df["own_ship_length"]    = df["own_mmsi"].apply(lambda m: get_attr(m, "ship_length", np.nan))
    df["target_ship_type"]   = df["target_mmsi"].apply(lambda m: get_attr(m, "ship_type", "UNKNOWN"))
    df["target_ship_length"] = df["target_mmsi"].apply(lambda m: get_attr(m, "ship_length", np.nan))

    # Cast float columns to float32 for storage
    for col in ["distance", "bearing", "relative_bearing",
                "own_lat", "own_lon", "own_course", "own_speed",
                "target_lat", "target_lon", "target_course", "target_speed"]:
        df[col] = df[col].astype(np.float32)

    n_ships = df["own_mmsi"].nunique()
    print(f"  CSSD records: {len(df):,}")
    print(f"  Own ships: {n_ships:,}")
    print(f"  Avg CSSD/ship: {len(df)/max(1,n_ships):.1f}")
    print(f"  Distance range: {df['distance'].min():.4f} – {df['distance'].max():.4f} NM")
    print(f"  Sectors occupied: {df['sector_id'].nunique()}")
    print(f"  Elapsed: {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------
    # Phase 4: Save
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("[Phase 4] Saving outputs...")
    print("=" * 70)

    out_pq = CSSD_OUTPUT_DIR / "cssd_persector.parquet"
    df.to_parquet(out_pq, compression="zstd", index=False)
    print(f"  Parquet: {out_pq} ({out_pq.stat().st_size/1024/1024:.1f} MB)")

    out_csv = CSSD_OUTPUT_DIR / "cssd_persector.csv"
    df.to_csv(out_csv, index=False)
    print(f"  CSV: {out_csv}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("Done!")
    print(f"  Total CSSD records: {len(df):,}")
    print(f"  Own ships: {n_ships:,}")
    print(f"  Output: {out_pq}")
    print("=" * 70)


if __name__ == "__main__":
    main()
