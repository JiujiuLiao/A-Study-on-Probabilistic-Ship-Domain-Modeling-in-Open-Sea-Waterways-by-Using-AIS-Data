"""
Search interpolated AIS data for visually appealing overtaking encounters.

Criteria:
  - Own ship is CARGO type
  - Target approaches from behind at a slight angle (COG within 30° but not <3°)
  - CPA between 0.15 and 0.5 NM
  - Speed difference >= 2 kts (faster ship overtakes)
  - Good lateral separation so tracks look distinct on a map
  - Prefer open-sea locations
"""

import pickle
import numpy as np
from collections import defaultdict
import time

DATA = "/home/jiujiu/ship_domain/ship_domain_final_version/output/interpolated_ships.pkl"

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def haversine_nm(lat1, lon1, lat2, lon2):
    """Haversine distance in nautical miles."""
    R_nm = 3440.065  # Earth radius in NM
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return 2 * R_nm * np.arcsin(np.sqrt(a))


def angle_diff(a, b):
    """Smallest signed angular difference, result in [-180, 180]."""
    d = (a - b + 180) % 360 - 180
    return d


def abs_angle_diff(a, b):
    return np.abs(angle_diff(a, b))


# ---------------------------------------------------------------------------
# load data
# ---------------------------------------------------------------------------
print("Loading data …")
t0 = time.time()
with open(DATA, "rb") as f:
    ships = pickle.load(f)
print(f"  Loaded {len(ships)} MMSIs in {time.time()-t0:.1f}s")

# ---------------------------------------------------------------------------
# Build a spatial-temporal index: bucket tracks by (time-band, lat-band, lon-band)
# to avoid O(n^2) comparisons over all tracks.
# ---------------------------------------------------------------------------
print("Indexing tracks …")

# We only keep tracks with enough points and reasonable speed
MIN_POINTS = 30  # ~15 min at 30s

cargo_tracks = {}   # mmsi -> list of (track_idx, track_dict, mean_lat, mean_lon, mean_cog, mean_sog, t_start, t_end)
all_tracks = {}     # same but for all types

for mmsi, track_list in ships.items():
    for tidx, trk in enumerate(track_list):
        n = len(trk["lat"])
        if n < MIN_POINTS:
            continue
        mlat = float(np.mean(trk["lat"]))
        mlon = float(np.mean(trk["lon"]))
        mcog = float(np.nanmean(trk["COG"]))
        msog = float(np.nanmean(trk["SOG"]))
        ts = int(trk["timestamp"][0])
        te = int(trk["timestamp"][-1])
        rec = (tidx, trk, mlat, mlon, mcog, msog, ts, te)

        if trk["ship_type"] == "CARGO":
            cargo_tracks.setdefault(mmsi, []).append(rec)
        all_tracks.setdefault(mmsi, []).append(rec)

print(f"  CARGO ships with valid tracks: {len(cargo_tracks)}")
print(f"  All ships with valid tracks:   {len(all_tracks)}")

# Spatial-temporal buckets (0.5° lat/lon, 6-hour time windows)
LAT_BIN = 0.5
LON_BIN = 0.5
T_BIN = 6 * 3600  # 6 hours

bucket = defaultdict(list)  # (lat_bin, lon_bin, t_bin) -> list of (mmsi, rec)

for mmsi, recs in all_tracks.items():
    for rec in recs:
        tidx, trk, mlat, mlon, mcog, msog, ts, te = rec
        lb = int(mlat / LAT_BIN)
        ob = int(mlon / LON_BIN)
        tb = int(ts / T_BIN)
        bucket[(lb, ob, tb)].append((mmsi, rec))

print(f"  Buckets: {len(bucket)}")

# ---------------------------------------------------------------------------
# Search for overtaking encounters
# ---------------------------------------------------------------------------
print("Searching for overtaking encounters …")

candidates = []
checked = 0
pairs_checked = set()

for cargo_mmsi, cargo_recs in cargo_tracks.items():
    for crec in cargo_recs:
        c_tidx, c_trk, c_mlat, c_mlon, c_mcog, c_msog, c_ts, c_te = crec

        # skip very slow "own ships" — want meaningful movement
        if c_msog < 5:
            continue

        # find bucket neighbors
        lb = int(c_mlat / LAT_BIN)
        ob = int(c_mlon / LON_BIN)
        tb = int(c_ts / T_BIN)

        neighbors = []
        for dlat in (-1, 0, 1):
            for dlon in (-1, 0, 1):
                for dt in (-1, 0, 1):
                    neighbors.extend(bucket.get((lb + dlat, ob + dlon, tb + dt), []))

        for tgt_mmsi, trec in neighbors:
            if tgt_mmsi == cargo_mmsi:
                continue

            t_tidx, t_trk, t_mlat, t_mlon, t_mcog, t_msog, t_ts, t_te = trec

            # unique pair key
            pkey = (min(cargo_mmsi, tgt_mmsi), max(cargo_mmsi, tgt_mmsi),
                    c_tidx, t_tidx)
            if pkey in pairs_checked:
                continue
            pairs_checked.add(pkey)

            # ---- Quick filters ----

            # 1. Time overlap check
            overlap_start = max(c_ts, t_ts)
            overlap_end = min(c_te, t_te)
            if overlap_end - overlap_start < 600:  # at least 10 min overlap
                continue

            # 2. Similar COG (overtaking = same general direction)
            cog_diff = abs_angle_diff(c_mcog, t_mcog)
            if cog_diff > 30 or cog_diff < 3:
                # >30° too different; <3° too parallel (boring visually)
                continue

            # 3. Speed difference (one must be faster)
            sog_diff = abs(c_msog - t_msog)
            if sog_diff < 2:
                continue

            checked += 1

            # ---- Detailed CPA computation over overlapping time ----
            # Interpolate both tracks to common timestamps
            c_ts_arr = np.asarray(c_trk["timestamp"], dtype=float)
            t_ts_arr = np.asarray(t_trk["timestamp"], dtype=float)
            # Also ensure lat/lon/COG/SOG are numpy arrays
            c_lat_arr = np.asarray(c_trk["lat"], dtype=float)
            c_lon_arr = np.asarray(c_trk["lon"], dtype=float)
            c_cog_arr = np.asarray(c_trk["COG"], dtype=float)
            t_lat_arr = np.asarray(t_trk["lat"], dtype=float)
            t_lon_arr = np.asarray(t_trk["lon"], dtype=float)
            t_cog_arr = np.asarray(t_trk["COG"], dtype=float)

            # Find overlapping indices
            c_mask = (c_ts_arr >= overlap_start) & (c_ts_arr <= overlap_end)
            t_mask = (t_ts_arr >= overlap_start) & (t_ts_arr <= overlap_end)

            c_times = c_ts_arr[c_mask]
            t_times = t_ts_arr[t_mask]

            if len(c_times) < 10 or len(t_times) < 10:
                continue

            # Use common time grid (the one with fewer points)
            common_times = c_times if len(c_times) <= len(t_times) else t_times

            # Interpolate positions
            c_lat_i = np.interp(common_times, c_ts_arr, c_lat_arr)
            c_lon_i = np.interp(common_times, c_ts_arr, c_lon_arr)
            t_lat_i = np.interp(common_times, t_ts_arr, t_lat_arr)
            t_lon_i = np.interp(common_times, t_ts_arr, t_lon_arr)

            # Distances
            dists = haversine_nm(c_lat_i, c_lon_i, t_lat_i, t_lon_i)
            cpa = float(np.min(dists))
            cpa_idx = int(np.argmin(dists))

            if cpa < 0.15 or cpa > 0.5:
                continue

            # ---- Check that faster ship actually starts behind and ends ahead ----
            # Project positions onto the direction of travel (own ship COG)
            cog_rad = np.radians(c_mcog)
            # Along-track displacement of target relative to own ship
            dlat = t_lat_i - c_lat_i
            dlon = (t_lon_i - c_lon_i) * np.cos(np.radians(c_mlat))
            along = dlat * np.cos(cog_rad) + dlon * np.sin(cog_rad)

            # For a genuine overtaking: the faster ship should go from behind to ahead
            if c_msog > t_msog:
                # Own ship is faster — own ship overtakes target
                # Target goes from ahead to behind relative to own ship
                # i.e., along should decrease (target falls behind)
                if along[-1] > along[0]:
                    continue
                faster_mmsi = cargo_mmsi
                slower_mmsi = tgt_mmsi
                faster_sog = c_msog
                slower_sog = t_msog
            else:
                # Target is faster — target overtakes own ship
                # along should increase (target moves ahead)
                if along[-1] < along[0]:
                    continue
                faster_mmsi = tgt_mmsi
                slower_mmsi = cargo_mmsi
                faster_sog = t_msog
                slower_sog = c_msog

            # ---- Visual quality metrics ----
            # Lateral separation at CPA
            cross = -dlat * np.sin(cog_rad) + dlon * np.cos(cog_rad)
            lateral_at_cpa = abs(float(cross[cpa_idx])) * 60  # rough NM

            # Track angle difference: use the reliable mean-COG values
            # (not point-by-point interpolated COG which wraps badly near 0/360)
            mean_cog_diff = float(abs_angle_diff(c_mcog, t_mcog))

            # Duration of overlap in minutes
            duration_min = (overlap_end - overlap_start) / 60

            cpa_lat = float(c_lat_i[cpa_idx])
            cpa_lon = float(c_lon_i[cpa_idx])

            # Track length (total movement) for visual extent
            c_track_len = haversine_nm(c_lat_i[0], c_lon_i[0], c_lat_i[-1], c_lon_i[-1])
            t_track_len = haversine_nm(t_lat_i[0], t_lon_i[0], t_lat_i[-1], t_lon_i[-1])
            min_track_len = min(c_track_len, t_track_len)

            # Skip very short tracks (visually uninteresting)
            if min_track_len < 3:
                continue

            # Visual score: prefer moderate COG diff (5-20°), moderate CPA,
            # longer tracks, longer encounters, good lateral separation
            # Ideal COG diff for visual: ~10-15° gives clear angle without
            # looking like a crossing situation
            cog_visual = 10 - abs(mean_cog_diff - 12)  # peaks at 12°, range ~[-18, 10]
            cog_visual = max(cog_visual, 0)

            visual_score = (
                cog_visual * 5             # reward ~8-20° COG diff
                + min_track_len * 1.0      # reward longer tracks
                + duration_min * 0.2       # reward longer encounters
                - abs(cpa - 0.3) * 20      # prefer CPA near 0.3 NM
                + lateral_at_cpa * 10      # reward visible lateral separation
                + sog_diff * 2             # reward clear speed difference
            )

            candidates.append({
                "cargo_mmsi": cargo_mmsi,
                "target_mmsi": tgt_mmsi,
                "cargo_type": c_trk["ship_type"],
                "target_type": t_trk["ship_type"],
                "cargo_length": c_trk["ship_length"],
                "target_length": t_trk["ship_length"],
                "cpa_nm": cpa,
                "cpa_lat": cpa_lat,
                "cpa_lon": cpa_lon,
                "cargo_mean_cog": c_mcog,
                "target_mean_cog": t_mcog,
                "cog_diff": mean_cog_diff,
                "cargo_mean_sog": c_msog,
                "target_mean_sog": t_msog,
                "sog_diff": sog_diff,
                "faster_mmsi": faster_mmsi,
                "slower_mmsi": slower_mmsi,
                "faster_sog": faster_sog,
                "slower_sog": slower_sog,
                "duration_min": duration_min,
                "min_track_len_nm": min_track_len,
                "lateral_at_cpa": lateral_at_cpa,
                "visual_score": visual_score,
                "cargo_tidx": c_tidx,
                "target_tidx": t_tidx,
                "overlap_points": len(common_times),
            })

print(f"  Pairs checked in detail: {checked}")
print(f"  Candidates found: {len(candidates)}")

# ---------------------------------------------------------------------------
# Sort by visual score and print top results
# ---------------------------------------------------------------------------
candidates.sort(key=lambda x: -x["visual_score"])

print("\n" + "=" * 100)
print("TOP 10 OVERTAKING ENCOUNTER CANDIDATES (sorted by visual score)")
print("=" * 100)

for i, c in enumerate(candidates[:10]):
    print(f"\n--- Candidate #{i+1}  (visual score: {c['visual_score']:.1f}) ---")
    print(f"  Own ship (CARGO): MMSI {c['cargo_mmsi']}, length={c['cargo_length']:.0f}m, "
          f"mean COG={c['cargo_mean_cog']:.1f}°, mean SOG={c['cargo_mean_sog']:.1f} kts")
    print(f"  Target ship:      MMSI {c['target_mmsi']} ({c['target_type']}), length={c['target_length']:.0f}m, "
          f"mean COG={c['target_mean_cog']:.1f}°, mean SOG={c['target_mean_sog']:.1f} kts")
    print(f"  Faster ship: MMSI {c['faster_mmsi']} ({c['faster_sog']:.1f} kts) overtakes "
          f"MMSI {c['slower_mmsi']} ({c['slower_sog']:.1f} kts)")
    print(f"  COG difference: {c['cog_diff']:.1f}°")
    print(f"  Speed difference: {c['sog_diff']:.1f} kts")
    print(f"  CPA: {c['cpa_nm']:.3f} NM  at ({c['cpa_lat']:.4f}°N, {c['cpa_lon']:.4f}°E)")
    print(f"  Lateral sep at CPA: {c['lateral_at_cpa']:.3f} NM")
    print(f"  Overlap duration: {c['duration_min']:.0f} min, {c['overlap_points']} points")
    print(f"  Min track length: {c['min_track_len_nm']:.1f} NM")
    print(f"  Track indices: cargo_tidx={c['cargo_tidx']}, target_tidx={c['target_tidx']}")
