#!/usr/bin/env python3
"""
Step 02 — 基于 SSD → CSSD 方法计算船舶安全距离
=====================================================

算法说明（与 notebook 中 compute_cssd_method_b_optimized 逻辑一致）：
  在每个时间步 t，找到全局最近的邻船（SSD），
  然后按 (本船, 扇区, 1小时时间窗) 分组聚合，取最小值得到 CSSD。

与 CPA 方法的区别：
  旧版：按会遇（encounter）分组，每次会遇取最小距离 = CPA
  新版：每个时间步取全局最近邻 = SSD，然后按时间窗聚合 = CSSD

算法流程（6 个阶段）：
  Phase 0:   构建时间切片（KD-tree 用）+ 每艘船的插值查找表
  Phase 1:   多进程 KD-tree 搜索候选船对（宽松阈值 2.5NM，仅预筛选）
  Phase 1.5: 实时插值目标船位置到本船时间戳，计算精确同时刻距离，过滤 ≤ 2.0NM
  Phase 2:   提取 SSD（每个时间步取全局最近邻）
  Phase 3:   补全船舶属性，计算方位角和扇区
  Phase 4:   CSSD 聚合 — 按 (本船, 扇区, 1h窗口) 分组取最小 SSD
  Phase 5:   准备输出

输出文件：
  - output/cssd_data/cssd_all.parquet     全部 CSSD 记录（主输出，用于领域建模）
  - output/cssd_data/cssd_all.csv         同上的 CSV 格式
  - output/cssd_data/ssd_all.parquet      全部 SSD 记录（聚合前，可选参考）

用法：
  python 02_compute_cssd.py
"""

# ---------------------------------------------------------------------------
# 限制 numpy 底层线程数为 1，避免多进程 × 多线程导致 CPU 过载
# 必须在 import numpy 之前设置
# ---------------------------------------------------------------------------
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import pickle
import time
import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count
from scipy.spatial import cKDTree

from config import (
    OUTPUT_ROOT, CSSD_OUTPUT_DIR,
    STRICT_DISTANCE_NM, QUERY_RADIUS_NM,
    NUM_SECTORS, SECTOR_ANGLE_DEG,
    INTERPOLATION_INTERVAL_S, MAX_INTERP_GAP_S,
    CSSD_WINDOW_S,
)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
# 地球半径（海里），用于 Haversine 公式
R_EARTH_NM = 3440.065


# ==============================================================================
# Phase 0: 构建时间切片（KD-tree 用）和插值查找表
# ==============================================================================

def build_slices_and_lookup(interpolated_ships):
    """
    将 Step 01 输出的轨迹字典展平为两种数据结构：

    1. slices — 按 30s 对齐的时间切片列表
       每个切片包含该对齐时刻所有在场船舶的位置和运动参数。
       用于 Phase 1 的 KD-tree 空间搜索。

    2. interp_lookup — 每艘船的完整时间序列，用于实时插值
       {mmsi: {
           "t":    np.array (排序后的所有时间戳),
           "lat":  np.array,
           "lon":  np.array,
           "cog":  np.array,
           "sog":  np.array,
           "ship_type": str,
           "ship_length": float | NaN,
       }}
    """
    interval = INTERPOLATION_INTERVAL_S  # 30 秒

    # 第一步：构建插值查找表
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

    # 第二步：构建时间切片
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
            mmsis[i] = m
            lats[i] = la
            lons[i] = lo
            cogs[i] = c
            sogs[i] = s
            orig_ts[i] = ot
        slices.append((aligned_t, mmsis, lats, lons, cogs, sogs, orig_ts))

    del slice_records
    return slices, interp_lookup


# ==============================================================================
# Phase 1: KD-tree 搜索候选船对（多进程并行，宽松阈值）
# ==============================================================================

def process_slice_candidates(slice_data):
    """
    对单个时间切片，用 KD-tree 找出空间距离 ≤ QUERY_RADIUS_NM (2.5NM) 的候选船对。
    这一步只是快速空间预筛选，不计算精确距离。
    """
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

    # 构建双向候选记录
    N = len(ii)
    result = np.empty(2 * N, dtype=[
        ("own", np.int64), ("tgt", np.int64),
        ("own_t", np.int64),
        ("own_lat", np.float64), ("own_lon", np.float64),
        ("own_cog", np.float64), ("own_sog", np.float64),
    ])
    result["own"][:N]     = mmsis[ii]
    result["tgt"][:N]     = mmsis[jj]
    result["own_t"][:N]   = orig_ts[ii]
    result["own_lat"][:N] = lats[ii]
    result["own_lon"][:N] = lons[ii]
    result["own_cog"][:N] = cogs[ii]
    result["own_sog"][:N] = sogs[ii]
    result["own"][N:]     = mmsis[jj]
    result["tgt"][N:]     = mmsis[ii]
    result["own_t"][N:]   = orig_ts[jj]
    result["own_lat"][N:] = lats[jj]
    result["own_lon"][N:] = lons[jj]
    result["own_cog"][N:] = cogs[jj]
    result["own_sog"][N:] = sogs[jj]

    return result


# ==============================================================================
# Phase 1.5: 实时插值 + 精确同时刻距离计算
# ==============================================================================

def refine_with_interpolation(candidates, interp_lookup):
    """
    对 Phase 1 找到的候选船对，将目标船实时插值到本船的精确时间戳，
    计算同一时刻下的真实 Haversine 距离，并严格过滤 ≤ 2.0NM。
    """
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

    tgt_unique = np.unique(tgt_mmsis)

    for tgt_mmsi_val in tgt_unique:
        tgt_mmsi_int = int(tgt_mmsi_val)

        if tgt_mmsi_int not in interp_lookup:
            stats["skip_no_lookup"] += 1
            continue

        ship = interp_lookup[tgt_mmsi_int]
        ship_t   = ship["t"]
        ship_lat = ship["lat"]
        ship_lon = ship["lon"]
        ship_cog = ship["cog"]
        ship_sog = ship["sog"]

        mask = tgt_mmsis == tgt_mmsi_val
        idx_all = np.where(mask)[0]
        query_ts = own_ts[mask]

        insert_idx = np.searchsorted(ship_t, query_ts)

        in_range = (insert_idx > 0) & (insert_idx < len(ship_t))
        if not np.any(in_range):
            stats["skip_out_of_range"] += np.sum(~in_range)
            continue

        ins = insert_idx[in_range]
        qts = query_ts[in_range]
        idx_valid = idx_all[in_range]
        n_out = np.sum(~in_range)
        if n_out > 0:
            stats["skip_out_of_range"] += n_out

        t_left  = ship_t[ins - 1]
        t_right = ship_t[ins]
        gap = t_right - t_left

        good_gap = gap <= MAX_INTERP_GAP_S
        if not np.any(good_gap):
            stats["skip_gap_too_large"] += len(ins)
            continue

        n_bad_gap = np.sum(~good_gap)
        if n_bad_gap > 0:
            stats["skip_gap_too_large"] += n_bad_gap

        ins_g   = ins[good_gap]
        qts_g   = qts[good_gap]
        idx_g   = idx_valid[good_gap]
        tl      = t_left[good_gap]
        g       = gap[good_gap].astype(np.float64)

        alpha = np.where(g > 0, (qts_g - tl) / g, 0.0)

        tgt_lat_interp = ship_lat[ins_g - 1] + alpha * (ship_lat[ins_g] - ship_lat[ins_g - 1])
        tgt_lon_interp = ship_lon[ins_g - 1] + alpha * (ship_lon[ins_g] - ship_lon[ins_g - 1])
        tgt_sog_interp = ship_sog[ins_g - 1] + alpha * (ship_sog[ins_g] - ship_sog[ins_g - 1])

        cog_left  = ship_cog[ins_g - 1]
        cog_right = ship_cog[ins_g]
        dcog = ((cog_right - cog_left + 180.0) % 360.0) - 180.0
        tgt_cog_interp = (cog_left + alpha * dcog) % 360.0

        lat1_r = np.radians(own_lats[idx_g])
        lon1_r = np.radians(own_lons[idx_g])
        lat2_r = np.radians(tgt_lat_interp)
        lon2_r = np.radians(tgt_lon_interp)
        dlat = lat2_r - lat1_r
        dlon = lon2_r - lon1_r
        a = (np.sin(dlat / 2) ** 2 +
             np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2)
        dist = 2.0 * R_EARTH_NM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

        close = dist <= STRICT_DISTANCE_NM
        n_far = np.sum(~close)
        if n_far > 0:
            stats["skip_too_far"] += n_far
        if not np.any(close):
            continue

        nc = int(np.sum(close))
        c_idx = idx_g[close]
        s = count
        e = count + nc
        buf_own[s:e]     = own_mmsis[c_idx]
        buf_tgt[s:e]     = tgt_mmsi_val
        buf_ts[s:e]      = own_ts[c_idx]
        buf_dist[s:e]    = dist[close].astype(np.float32)
        buf_own_lat[s:e] = own_lats[c_idx]
        buf_own_lon[s:e] = own_lons[c_idx]
        buf_own_cog[s:e] = own_cogs[c_idx]
        buf_own_sog[s:e] = own_sogs[c_idx]
        buf_tgt_lat[s:e] = tgt_lat_interp[close]
        buf_tgt_lon[s:e] = tgt_lon_interp[close]
        buf_tgt_cog[s:e] = tgt_cog_interp[close]
        buf_tgt_sog[s:e] = tgt_sog_interp[close]
        count = e
        stats["kept"] += nc

    print(f"  插值统计:")
    print(f"    候选总数:       {total:,}")
    print(f"    保留 (≤2.0NM):  {stats['kept']:,}")
    print(f"    跳过 (无查找表): {stats['skip_no_lookup']:,}")
    print(f"    跳过 (超出时间范围): {stats['skip_out_of_range']:,}")
    print(f"    跳过 (插值间隔过大): {stats['skip_gap_too_large']:,}")
    print(f"    跳过 (距离>2NM):    {stats['skip_too_far']:,}")

    if count == 0:
        return None

    df = pd.DataFrame({
        "own_mmsi":     buf_own[:count],
        "target_mmsi":  buf_tgt[:count],
        "timestamp":    buf_ts[:count],
        "distance":     buf_dist[:count],
        "own_lat":      buf_own_lat[:count],
        "own_lon":      buf_own_lon[:count],
        "own_cog":      buf_own_cog[:count],
        "own_sog":      buf_own_sog[:count],
        "tgt_lat":      buf_tgt_lat[:count],
        "tgt_lon":      buf_tgt_lon[:count],
        "tgt_cog":      buf_tgt_cog[:count],
        "tgt_sog":      buf_tgt_sog[:count],
    })

    return df


# ==============================================================================
# Phase 2: 提取 SSD（每个时间步取全局最近邻）
# ==============================================================================

def find_ssd(pair_df):
    """
    从 Phase 1.5 产出的所有 (own, target, t, distance) 记录中，
    对每个 (own_mmsi, timestamp) 只保留距离最小的那一条记录。

    这就是 SSD（Ship Safety Distance）：在时刻 t，距本船最近的邻船的距离。

    与旧版 CPA 方法的区别：
      CPA：按会遇分组，每次会遇取最小距离
      SSD：每个时间步取全局最近邻（不做会遇分组）
    """
    # 每个 (own_mmsi, timestamp) 取距离最小的记录
    ssd_idx = pair_df.groupby(["own_mmsi", "timestamp"])["distance"].idxmin()
    ssd_df = pair_df.loc[ssd_idx].copy()
    ssd_df.reset_index(drop=True, inplace=True)

    return ssd_df


# ==============================================================================
# Phase 3: 补全船舶属性，计算方位角和扇区
# ==============================================================================

def enrich_ssd(ssd_df, interp_lookup):
    """
    为 SSD 记录补全船舶类型/长度，计算方位角和扇区。
    """
    df = ssd_df.copy()

    # --- 查找船舶类型和长度 ---
    def get_ship_attr(mmsi, attr, default):
        ship = interp_lookup.get(int(mmsi))
        if ship is None:
            return default
        return ship.get(attr, default)

    df["own_ship_type"] = df["own_mmsi"].apply(
        lambda m: get_ship_attr(m, "ship_type", "UNKNOWN"))
    df["own_ship_length"] = df["own_mmsi"].apply(
        lambda m: get_ship_attr(m, "ship_length", np.nan))
    df["target_ship_type"] = df["target_mmsi"].apply(
        lambda m: get_ship_attr(m, "ship_type", "UNKNOWN"))
    df["target_ship_length"] = df["target_mmsi"].apply(
        lambda m: get_ship_attr(m, "ship_length", np.nan))

    # --- 重命名列以匹配下游脚本的期望 ---
    df.rename(columns={
        "own_cog": "own_course",
        "own_sog": "own_speed",
        "tgt_lat": "target_lat",
        "tgt_lon": "target_lon",
        "tgt_cog": "target_course",
        "tgt_sog": "target_speed",
    }, inplace=True)

    # --- 计算真方位角 (True Bearing) ---
    lat1_r = np.radians(df["own_lat"].values)
    lon1_r = np.radians(df["own_lon"].values)
    lat2_r = np.radians(df["target_lat"].values)
    lon2_r = np.radians(df["target_lon"].values)
    dlon = lon2_r - lon1_r

    df["bearing"] = (np.degrees(np.arctan2(
        np.sin(dlon) * np.cos(lat2_r),
        np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
    )) + 360) % 360

    # --- 计算相对方位角和扇区 ---
    df["relative_bearing"] = (df["bearing"] - df["own_course"]) % 360
    df["sector_id"] = (df["relative_bearing"] // SECTOR_ANGLE_DEG).astype(int)

    df.reset_index(drop=True, inplace=True)
    return df


# ==============================================================================
# Phase 4: CSSD 聚合 — 按 (本船, 扇区, 1h时间窗) 分组取最小 SSD
# ==============================================================================

def aggregate_cssd(enriched_ssd):
    """
    将 SSD 记录聚合为 CSSD 记录。

    CSSD(i, s, w) = min_{t ∈ W_w} SSD_i(t, s)

    其中 i 为本船，s 为方位扇区，W_w 为第 w 个时间窗。
    时间窗长度为 CSSD_WINDOW_S (默认 3600 秒 = 1 小时)。

    每条 CSSD 记录保留距离最小的那个时间步的完整信息（位置、航向、速度等）。
    """
    df = enriched_ssd.copy()

    # 计算时间窗 ID
    df["window_id"] = df["timestamp"] // CSSD_WINDOW_S

    # 在每个 (own_mmsi, sector_id, window_id) 组内取距离最小的记录
    cssd_idx = df.groupby(["own_mmsi", "sector_id", "window_id"])["distance"].idxmin()
    cssd_df = df.loc[cssd_idx].drop(columns=["window_id"]).copy()
    cssd_df.reset_index(drop=True, inplace=True)

    return cssd_df


# ==============================================================================
# Phase 5: 准备输出
# ==============================================================================

def prepare_outputs(cssd_df):
    """
    准备输出数据，将浮点列降为 float32 以节省存储。
    """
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


# ==============================================================================
# 主流程
# ==============================================================================

def main():
    CSSD_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------
    # 加载 Step 01 的输出：插值后的船舶轨迹
    # ---------------------------------------------------------------
    interp_path = OUTPUT_ROOT / "interpolated_ships.pkl"
    if not interp_path.exists():
        print(f"ERROR: {interp_path} not found. Run 01_extract_and_interpolate.py first.")
        sys.exit(1)

    print("加载插值后的船舶轨迹...")
    with open(interp_path, "rb") as f:
        interpolated_ships = pickle.load(f)
    print(f"  船舶数: {len(interpolated_ships)}")

    # ---------------------------------------------------------------
    # Phase 0: 构建时间切片 + 插值查找表
    # ---------------------------------------------------------------
    print(f"\n{'='*70}")
    print("[Phase 0] 构建时间切片（KD-tree 用）和插值查找表...")
    print("=" * 70)
    t0 = time.time()

    slices, interp_lookup = build_slices_and_lookup(interpolated_ships)
    del interpolated_ships

    ships_per_slice = [len(s[1]) for s in slices]
    print(f"  时间切片数: {len(slices):,}")
    print(f"  每切片船舶数: 平均={np.mean(ships_per_slice):.0f}, "
          f"最大={np.max(ships_per_slice)}, 最小={np.min(ships_per_slice)}")
    print(f"  插值查找表: {len(interp_lookup):,} 艘船")
    print(f"  耗时: {time.time()-t0:.1f}s")

    # ---------------------------------------------------------------
    # Phase 1: 多进程 KD-tree 搜索候选船对（宽松阈值 2.5NM）
    # ---------------------------------------------------------------
    n_workers = min(cpu_count(), 12)
    print(f"\n{'='*70}")
    print(f"[Phase 1] KD-tree 搜索候选船对 (≤{QUERY_RADIUS_NM}NM, "
          f"workers={n_workers})...")
    print("=" * 70)
    print(f"  注意: 这只是快速预筛选，精确距离在 Phase 1.5 计算")
    t0 = time.time()

    results = []
    done = 0
    with Pool(n_workers) as pool:
        for result in pool.imap_unordered(
            process_slice_candidates, slices, chunksize=50
        ):
            if result is not None:
                results.append(result)
            done += 1
            if done % 5000 == 0 or done == len(slices):
                n_rec = sum(len(r) for r in results)
                print(f"  [{done:,}/{len(slices):,}] "
                      f"候选记录: {n_rec:,}")

    del slices
    if not results:
        print("ERROR: 没有找到任何候选船对!")
        return

    candidates = np.concatenate(results)
    del results
    print(f"  候选总数: {len(candidates):,}")
    print(f"  耗时: {time.time()-t0:.1f}s")

    # ---------------------------------------------------------------
    # Phase 1.5: 实时插值 + 精确同时刻距离计算
    # ---------------------------------------------------------------
    print(f"\n{'='*70}")
    print("[Phase 1.5] 实时插值目标船位置，计算精确同时刻距离...")
    print("=" * 70)
    print(f"  将目标船插值到本船的精确时间戳")
    print(f"  插值质量阈值: 间隔 ≤ {MAX_INTERP_GAP_S}s")
    print(f"  距离阈值: ≤ {STRICT_DISTANCE_NM} NM")
    t0 = time.time()

    pair_df = refine_with_interpolation(candidates, interp_lookup)
    del candidates

    if pair_df is None or len(pair_df) == 0:
        print("ERROR: 没有满足条件的同时刻距离记录!")
        return

    print(f"  精确距离记录: {len(pair_df):,}")
    print(f"  耗时: {time.time()-t0:.1f}s")

    # ---------------------------------------------------------------
    # Phase 2: 提取 SSD（每个时间步取全局最近邻）
    # ---------------------------------------------------------------
    print(f"\n{'='*70}")
    print("[Phase 2] 提取 SSD（每个时间步取全局最近邻）...")
    print("=" * 70)
    t0 = time.time()

    ssd_df = find_ssd(pair_df)
    del pair_df

    n_own_ships = ssd_df['own_mmsi'].nunique()
    print(f"  SSD 记录数: {len(ssd_df):,}")
    print(f"  涉及本船数: {n_own_ships:,}")
    print(f"  每船平均 SSD 记录: {len(ssd_df)/max(1,n_own_ships):.1f}")
    print(f"  耗时: {time.time()-t0:.1f}s")

    # ---------------------------------------------------------------
    # Phase 3: 补全属性，计算方位角和扇区
    # ---------------------------------------------------------------
    print(f"\n{'='*70}")
    print("[Phase 3] 补全船舶属性，计算方位角和扇区...")
    print("=" * 70)
    t0 = time.time()

    enriched_ssd = enrich_ssd(ssd_df, interp_lookup)
    del ssd_df

    print(f"  完整 SSD 记录: {len(enriched_ssd):,}")
    print(f"  耗时: {time.time()-t0:.1f}s")

    # ---------------------------------------------------------------
    # Phase 4: CSSD 聚合
    # ---------------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"[Phase 4] CSSD 聚合（按 本船×扇区×{CSSD_WINDOW_S//3600}h 时间窗取最小 SSD）...")
    print("=" * 70)
    t0 = time.time()

    cssd_df = aggregate_cssd(enriched_ssd)

    n_cssd_ships = cssd_df['own_mmsi'].nunique()
    print(f"  CSSD 记录数: {len(cssd_df):,}")
    print(f"  涉及本船数: {n_cssd_ships:,}")
    print(f"  每船平均 CSSD 记录: {len(cssd_df)/max(1,n_cssd_ships):.1f}")
    print(f"  距离范围: "
          f"{cssd_df['distance'].min():.4f} - {cssd_df['distance'].max():.4f} NM")
    print(f"  耗时: {time.time()-t0:.1f}s")

    # ---------------------------------------------------------------
    # Phase 5: 准备输出
    # ---------------------------------------------------------------
    print(f"\n{'='*70}")
    print("[Phase 5] 准备输出...")
    print("=" * 70)
    t0 = time.time()

    cssd_out = prepare_outputs(cssd_df)
    del cssd_df

    print(f"  耗时: {time.time()-t0:.1f}s")

    # ---------------------------------------------------------------
    # 保存输出文件
    # ---------------------------------------------------------------
    print(f"\n{'='*70}")
    print("保存输出文件...")
    print("=" * 70)

    # 主输出：全部 CSSD 记录
    out_path = CSSD_OUTPUT_DIR / "cssd_all.parquet"
    cssd_out.to_parquet(out_path, compression="zstd", index=False)
    print(f"  CSSD (主输出): {out_path} ({out_path.stat().st_size/1024/1024:.1f} MB)")

    csv_path = CSSD_OUTPUT_DIR / "cssd_all.csv"
    cssd_out.to_csv(csv_path, index=False)
    print(f"  CSV: {csv_path}")

    # 可选输出：聚合前的 SSD 记录
    ssd_path = CSSD_OUTPUT_DIR / "ssd_all.parquet"
    ssd_out = prepare_outputs(enriched_ssd)
    ssd_out.to_parquet(ssd_path, compression="zstd", index=False)
    print(f"  SSD (聚合前): {ssd_path} ({ssd_path.stat().st_size/1024/1024:.1f} MB)")
    del enriched_ssd, ssd_out

    # ---------------------------------------------------------------
    # 完成
    # ---------------------------------------------------------------
    n_ships = cssd_out['own_mmsi'].nunique()
    print(f"\n{'='*70}")
    print("Step 02 完成!")
    print(f"  CSSD 记录: {len(cssd_out):,} (用于领域建模)")
    print(f"  独立船舶数: {n_ships:,}")
    print(f"  CSSD 聚合方式: min(SSD) per (own_ship, sector, {CSSD_WINDOW_S//3600}h window)")
    print("=" * 70)


if __name__ == "__main__":
    main()
