"""
Shared functions for CSSD computation (used by 02_compute_cssd.py and 02b variants).
Extracted here so multiprocessing can pickle them properly.
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from config import (
    QUERY_RADIUS_NM, STRICT_DISTANCE_NM,
    INTERPOLATION_INTERVAL_S, MAX_INTERP_GAP_S,
)

R_EARTH_NM = 3440.065


def build_slices_and_lookup(interpolated_ships):
    interval = INTERPOLATION_INTERVAL_S
    interp_lookup = {}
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
        interp_lookup[int(mmsi)] = {
            "t":   np.array(all_t, dtype=np.int64)[sort_idx],
            "lat": np.array(all_lat, dtype=np.float64)[sort_idx],
            "lon": np.array(all_lon, dtype=np.float64)[sort_idx],
            "cog": np.array(all_cog, dtype=np.float64)[sort_idx],
            "sog": np.array(all_sog, dtype=np.float64)[sort_idx],
            "ship_type": ship_type,
            "ship_length": float(ship_length) if ship_length is not None else np.nan,
        }

    slice_records = {}
    for mmsi, tracks in interpolated_ships.items():
        mmsi_int = int(mmsi)
        for tr in tracks:
            for t, lat, lon, sog, cog in zip(
                tr["timestamp"], tr["lat"], tr["lon"], tr["SOG"], tr["COG"]
            ):
                original_t = int(t)
                aligned_t = (original_t // interval) * interval
                if aligned_t not in slice_records:
                    slice_records[aligned_t] = []
                slice_records[aligned_t].append((
                    mmsi_int, float(lat), float(lon),
                    float(cog), float(sog), original_t,
                ))

    slices = []
    for aligned_t in sorted(slice_records.keys()):
        records = slice_records[aligned_t]
        n = len(records)
        mmsis = np.empty(n, dtype=np.int64)
        lats = np.empty(n, dtype=np.float64)
        lons = np.empty(n, dtype=np.float64)
        cogs = np.empty(n, dtype=np.float64)
        sogs = np.empty(n, dtype=np.float64)
        orig_ts = np.empty(n, dtype=np.int64)
        for i, (m, la, lo, c, s, ot) in enumerate(records):
            mmsis[i] = m; lats[i] = la; lons[i] = lo
            cogs[i] = c; sogs[i] = s; orig_ts[i] = ot
        slices.append((aligned_t, mmsis, lats, lons, cogs, sogs, orig_ts))

    del slice_records
    return slices, interp_lookup


def process_slice_candidates(slice_data):
    aligned_t, mmsis, lats, lons, cogs, sogs, orig_ts = slice_data
    n = len(mmsis)
    if n < 2:
        return None

    mean_lat_rad = np.radians(np.mean(lats))
    cos_lat = np.cos(mean_lat_rad)
    x_nm = lons * cos_lat * 60.0
    y_nm = lats * 60.0

    tree = cKDTree(np.column_stack([x_nm, y_nm]))
    pair_set = tree.query_pairs(r=QUERY_RADIUS_NM)
    if not pair_set:
        return None

    pairs = np.array(list(pair_set))
    ii, jj = pairs[:, 0], pairs[:, 1]
    diff = mmsis[ii] != mmsis[jj]
    ii, jj = ii[diff], jj[diff]
    if len(ii) == 0:
        return None

    N = len(ii)
    result = np.empty(2 * N, dtype=[
        ("own", np.int64), ("tgt", np.int64),
        ("own_t", np.int64),
        ("own_lat", np.float64), ("own_lon", np.float64),
        ("own_cog", np.float64), ("own_sog", np.float64),
    ])
    result["own"][:N]     = mmsis[ii]; result["tgt"][:N]     = mmsis[jj]
    result["own_t"][:N]   = orig_ts[ii]
    result["own_lat"][:N] = lats[ii]; result["own_lon"][:N] = lons[ii]
    result["own_cog"][:N] = cogs[ii]; result["own_sog"][:N] = sogs[ii]
    result["own"][N:]     = mmsis[jj]; result["tgt"][N:]     = mmsis[ii]
    result["own_t"][N:]   = orig_ts[jj]
    result["own_lat"][N:] = lats[jj]; result["own_lon"][N:] = lons[jj]
    result["own_cog"][N:] = cogs[jj]; result["own_sog"][N:] = sogs[jj]
    return result


def refine_with_interpolation(candidates, interp_lookup):
    own_mmsis  = candidates["own"]
    tgt_mmsis  = candidates["tgt"]
    own_ts     = candidates["own_t"]
    own_lats   = candidates["own_lat"]
    own_lons   = candidates["own_lon"]
    own_cogs   = candidates["own_cog"]
    own_sogs   = candidates["own_sog"]

    total = len(candidates)
    buf_own      = np.empty(total, dtype=np.int64)
    buf_tgt      = np.empty(total, dtype=np.int64)
    buf_ts       = np.empty(total, dtype=np.int64)
    buf_dist     = np.empty(total, dtype=np.float32)
    buf_own_lat  = np.empty(total, dtype=np.float64)
    buf_own_lon  = np.empty(total, dtype=np.float64)
    buf_own_cog  = np.empty(total, dtype=np.float64)
    buf_own_sog  = np.empty(total, dtype=np.float64)
    buf_tgt_lat  = np.empty(total, dtype=np.float64)
    buf_tgt_lon  = np.empty(total, dtype=np.float64)
    buf_tgt_cog  = np.empty(total, dtype=np.float64)
    buf_tgt_sog  = np.empty(total, dtype=np.float64)
    count = 0

    stats = {"skip_no_lookup": 0, "skip_out_of_range": 0,
             "skip_gap_too_large": 0, "skip_too_far": 0, "kept": 0}

    for tgt_mmsi_val in np.unique(tgt_mmsis):
        tgt_mmsi_int = int(tgt_mmsi_val)
        if tgt_mmsi_int not in interp_lookup:
            stats["skip_no_lookup"] += 1
            continue
        ship = interp_lookup[tgt_mmsi_int]
        ship_t = ship["t"]; ship_lat = ship["lat"]; ship_lon = ship["lon"]
        ship_cog = ship["cog"]; ship_sog = ship["sog"]

        mask = tgt_mmsis == tgt_mmsi_val
        idx_all = np.where(mask)[0]
        query_ts = own_ts[mask]
        insert_idx = np.searchsorted(ship_t, query_ts)
        in_range = (insert_idx > 0) & (insert_idx < len(ship_t))
        if not np.any(in_range):
            stats["skip_out_of_range"] += np.sum(~in_range)
            continue

        ins = insert_idx[in_range]; qts = query_ts[in_range]
        idx_valid = idx_all[in_range]
        stats["skip_out_of_range"] += np.sum(~in_range)

        t_left = ship_t[ins - 1]; t_right = ship_t[ins]
        gap = t_right - t_left
        good_gap = gap <= MAX_INTERP_GAP_S
        if not np.any(good_gap):
            stats["skip_gap_too_large"] += len(ins)
            continue
        stats["skip_gap_too_large"] += np.sum(~good_gap)

        ins_g = ins[good_gap]; qts_g = qts[good_gap]
        idx_g = idx_valid[good_gap]; tl = t_left[good_gap]
        g = gap[good_gap].astype(np.float64)
        alpha = np.where(g > 0, (qts_g - tl) / g, 0.0)

        tgt_lat_interp = ship_lat[ins_g - 1] + alpha * (ship_lat[ins_g] - ship_lat[ins_g - 1])
        tgt_lon_interp = ship_lon[ins_g - 1] + alpha * (ship_lon[ins_g] - ship_lon[ins_g - 1])
        tgt_sog_interp = ship_sog[ins_g - 1] + alpha * (ship_sog[ins_g] - ship_sog[ins_g - 1])
        cog_left = ship_cog[ins_g - 1]; cog_right = ship_cog[ins_g]
        dcog = ((cog_right - cog_left + 180.0) % 360.0) - 180.0
        tgt_cog_interp = (cog_left + alpha * dcog) % 360.0

        lat1_r = np.radians(own_lats[idx_g]); lon1_r = np.radians(own_lons[idx_g])
        lat2_r = np.radians(tgt_lat_interp); lon2_r = np.radians(tgt_lon_interp)
        dlat = lat2_r - lat1_r; dlon = lon2_r - lon1_r
        a = (np.sin(dlat / 2) ** 2 +
             np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2)
        dist = 2.0 * R_EARTH_NM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

        close = dist <= STRICT_DISTANCE_NM
        stats["skip_too_far"] += np.sum(~close)
        if not np.any(close):
            continue
        stats["kept"] += int(np.sum(close))

        nc = int(np.sum(close)); c_idx = idx_g[close]
        s = count; e = count + nc
        buf_own[s:e] = own_mmsis[c_idx]; buf_tgt[s:e] = tgt_mmsi_val
        buf_ts[s:e] = own_ts[c_idx]; buf_dist[s:e] = dist[close].astype(np.float32)
        buf_own_lat[s:e] = own_lats[c_idx]; buf_own_lon[s:e] = own_lons[c_idx]
        buf_own_cog[s:e] = own_cogs[c_idx]; buf_own_sog[s:e] = own_sogs[c_idx]
        buf_tgt_lat[s:e] = tgt_lat_interp[close]
        buf_tgt_lon[s:e] = tgt_lon_interp[close]
        buf_tgt_cog[s:e] = tgt_cog_interp[close]
        buf_tgt_sog[s:e] = tgt_sog_interp[close]
        count = e

    print(f"  Interpolation stats:")
    print(f"    Total candidates: {total:,}")
    print(f"    Kept (≤2.0NM):   {stats['kept']:,}")
    print(f"    Skip (no lookup): {stats['skip_no_lookup']:,}")
    print(f"    Skip (out range): {stats['skip_out_of_range']:,}")
    print(f"    Skip (gap):       {stats['skip_gap_too_large']:,}")
    print(f"    Skip (>2NM):      {stats['skip_too_far']:,}")

    if count == 0:
        return None

    return pd.DataFrame({
        "own_mmsi": buf_own[:count], "target_mmsi": buf_tgt[:count],
        "timestamp": buf_ts[:count], "distance": buf_dist[:count],
        "own_lat": buf_own_lat[:count], "own_lon": buf_own_lon[:count],
        "own_cog": buf_own_cog[:count], "own_sog": buf_own_sog[:count],
        "tgt_lat": buf_tgt_lat[:count], "tgt_lon": buf_tgt_lon[:count],
        "tgt_cog": buf_tgt_cog[:count], "tgt_sog": buf_tgt_sog[:count],
    })


def prepare_outputs(cssd_df):
    df = cssd_df.copy()
    float_cols = [
        "distance", "relative_bearing", "bearing",
        "own_lat", "own_lon", "own_course", "own_speed",
        "target_lat", "target_lon", "target_course", "target_speed",
    ]
    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].astype("float32")
    return df
