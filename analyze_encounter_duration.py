"""
Analyze encounter duration distribution from interpolated AIS trajectories.

For each ship pair found in the CSSD data, recompute their distance time series
from interpolated trajectories and measure how long they stay within 2.0 NM.

This helps verify whether the 3600s CSSD aggregation window is appropriate.

Output: output/figures/encounter_duration_analysis.png
        output/encounter_duration_stats.csv
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from collections import defaultdict
import time

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Liberation Sans", "Arial", "DejaVu Sans"]

INTERP_PKL = Path("output/interpolated_ships.pkl")
CSSD_FILE = Path("output/cssd_open_sea.parquet")
FIGURE_DIR = Path("output/figures")
OUTPUT_DIR = Path("output")
ENCOUNTER_THRESHOLD_NM = 2.0   # same as strict_distance_nm in CSSD computation
ENCOUNTER_GAP_S = 1800         # gap > 30 min = separate encounters
MAX_PAIRS = 3000               # sample size for analysis


def haversine_vec(lat1, lon1, lat2, lon2):
    """Vectorized haversine distance in NM."""
    R = 3440.065
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def load_ship_time_index(ships):
    """
    Build a dict: mmsi -> list of (t_start, t_end, track_idx)
    for quick overlap checking.
    """
    index = {}
    for mmsi, tracks in ships.items():
        intervals = []
        for i, tr in enumerate(tracks):
            ts = tr["timestamp"]
            if len(ts) >= 2:
                intervals.append((ts[0], ts[-1], i))
        if intervals:
            index[int(mmsi)] = intervals
    return index


def find_overlapping_tracks(intervals_a, intervals_b):
    """Find pairs of track indices that overlap in time."""
    pairs = []
    for (a_start, a_end, a_idx) in intervals_a:
        for (b_start, b_end, b_idx) in intervals_b:
            if a_start <= b_end and b_start <= a_end:
                pairs.append((a_idx, b_idx))
    return pairs


def compute_encounter_durations(ships, ship_index, own_mmsi, tgt_mmsi, threshold_nm):
    """
    Compute all encounter durations between two ships.
    Returns list of dicts: {duration_s, min_distance, cpa_time, n_points}
    """
    if own_mmsi not in ship_index or tgt_mmsi not in ship_index:
        return []

    own_tracks = ships[own_mmsi]
    tgt_tracks = ships[tgt_mmsi]
    overlaps = find_overlapping_tracks(ship_index[own_mmsi], ship_index[tgt_mmsi])

    encounters = []

    for own_idx, tgt_idx in overlaps:
        own_tr = own_tracks[own_idx]
        tgt_tr = tgt_tracks[tgt_idx]

        own_ts = np.array(own_tr["timestamp"])
        tgt_ts = np.array(tgt_tr["timestamp"])

        # Find common time range
        t_start = max(own_ts[0], tgt_ts[0])
        t_end = min(own_ts[-1], tgt_ts[-1])
        if t_end <= t_start:
            continue

        # Interpolate target onto own's timestamps within overlap
        own_mask = (own_ts >= t_start) & (own_ts <= t_end)
        common_ts = own_ts[own_mask]
        if len(common_ts) < 2:
            continue

        own_lat = np.array(own_tr["lat"])[own_mask]
        own_lon = np.array(own_tr["lon"])[own_mask]

        # Interpolate target positions at own's timestamps
        tgt_lat = np.interp(common_ts, tgt_ts, tgt_tr["lat"])
        tgt_lon = np.interp(common_ts, tgt_ts, tgt_tr["lon"])

        # Compute distance at each time step
        dist = haversine_vec(own_lat, own_lon, tgt_lat, tgt_lon)

        # Find periods where distance < threshold
        within = dist < threshold_nm
        if not np.any(within):
            continue

        # Split into separate encounter segments (gap > ENCOUNTER_GAP_S)
        indices = np.where(within)[0]
        segments = []
        seg_start = indices[0]
        prev = indices[0]

        for idx in indices[1:]:
            if common_ts[idx] - common_ts[prev] > ENCOUNTER_GAP_S:
                segments.append((seg_start, prev))
                seg_start = idx
            prev = idx
        segments.append((seg_start, prev))

        for s_start, s_end in segments:
            seg_ts = common_ts[s_start:s_end + 1]
            seg_dist = dist[s_start:s_end + 1]
            duration = seg_ts[-1] - seg_ts[0]
            min_d = seg_dist.min()
            cpa_idx = seg_dist.argmin()

            # Also compute relative speed to classify encounter type
            own_cog = np.array(own_tr["COG"])[own_mask][s_start]
            own_sog = np.array(own_tr["SOG"])[own_mask][s_start]
            tgt_cog_arr = np.interp(common_ts, tgt_ts, tgt_tr["COG"])
            tgt_sog_arr = np.interp(common_ts, tgt_ts, tgt_tr["SOG"])
            tgt_cog = tgt_cog_arr[s_start]
            tgt_sog = tgt_sog_arr[s_start]

            # Classify encounter type by relative heading
            heading_diff = abs(own_cog - tgt_cog) % 360
            if heading_diff > 180:
                heading_diff = 360 - heading_diff

            if heading_diff > 135:
                enc_type = "Head-on"
            elif heading_diff < 45:
                enc_type = "Overtaking"
            else:
                enc_type = "Crossing"

            encounters.append({
                "duration_s": int(duration),
                "duration_min": duration / 60,
                "min_distance_nm": float(min_d),
                "cpa_timestamp": int(seg_ts[cpa_idx]),
                "n_points": len(seg_ts),
                "own_sog": float(own_sog),
                "tgt_sog": float(tgt_sog),
                "heading_diff": float(heading_diff),
                "encounter_type": enc_type,
            })

    return encounters


def main():
    t_total = time.time()

    print("=" * 70)
    print("Encounter Duration Analysis")
    print("=" * 70)

    # Load data
    print("\n[1] Loading data...")
    cssd = pd.read_parquet(CSSD_FILE)
    print(f"  CSSD records: {len(cssd):,}")

    with open(INTERP_PKL, "rb") as f:
        ships = pickle.load(f)
    print(f"  Interpolated ships: {len(ships)}")

    # Build time index
    print("\n[2] Building time index...")
    ship_index = load_ship_time_index(ships)
    print(f"  Ships with valid tracks: {len(ship_index)}")

    # Get unique ship pairs from CSSD
    print("\n[3] Extracting ship pairs from CSSD...")
    pairs = cssd[["own_mmsi", "target_mmsi"]].drop_duplicates()
    # Remove pairs where own == target (shouldn't exist but just in case)
    pairs = pairs[pairs["own_mmsi"] != pairs["target_mmsi"]]
    # Normalize to avoid (A,B) and (B,A) duplicates
    pairs["pair_key"] = pairs.apply(
        lambda r: (min(r["own_mmsi"], r["target_mmsi"]),
                   max(r["own_mmsi"], r["target_mmsi"])),
        axis=1
    )
    pairs = pairs.drop_duplicates("pair_key")
    print(f"  Unique ship pairs: {len(pairs):,}")

    # Sample if too many
    if len(pairs) > MAX_PAIRS:
        pairs = pairs.sample(MAX_PAIRS, random_state=42)
        print(f"  Sampled: {MAX_PAIRS}")

    # Compute encounter durations
    print("\n[4] Computing encounter durations...")
    all_encounters = []
    t0 = time.time()
    n_pairs_with_enc = 0

    for i, (_, row) in enumerate(pairs.iterrows()):
        own = int(row["own_mmsi"])
        tgt = int(row["target_mmsi"])
        encs = compute_encounter_durations(ships, ship_index, own, tgt, ENCOUNTER_THRESHOLD_NM)
        if encs:
            n_pairs_with_enc += 1
            for e in encs:
                e["own_mmsi"] = own
                e["target_mmsi"] = tgt
            all_encounters.extend(encs)

        if (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            print(f"    {i+1}/{len(pairs)} pairs ({rate:.0f} pairs/s), "
                  f"encounters found: {len(all_encounters)}")

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")
    print(f"  Pairs with encounters: {n_pairs_with_enc}")
    print(f"  Total encounters found: {len(all_encounters)}")

    if not all_encounters:
        print("  No encounters found!")
        return

    enc_df = pd.DataFrame(all_encounters)

    # Statistics
    print("\n[5] Encounter Duration Statistics")
    print("=" * 50)
    print(f"  Total encounters: {len(enc_df):,}")
    print(f"  Duration (minutes):")
    print(f"    Mean:   {enc_df['duration_min'].mean():.1f}")
    print(f"    Median: {enc_df['duration_min'].median():.1f}")
    print(f"    Std:    {enc_df['duration_min'].std():.1f}")
    print(f"    Min:    {enc_df['duration_min'].min():.1f}")
    print(f"    Max:    {enc_df['duration_min'].max():.1f}")

    for pct in [25, 50, 75, 90, 95, 99]:
        val = enc_df["duration_min"].quantile(pct / 100)
        print(f"    P{pct}: {val:.1f} min")

    # By encounter type
    print(f"\n  By encounter type:")
    for etype in ["Head-on", "Crossing", "Overtaking"]:
        sub = enc_df[enc_df["encounter_type"] == etype]
        if len(sub) > 0:
            print(f"    {etype}: n={len(sub)}, "
                  f"median={sub['duration_min'].median():.1f} min, "
                  f"mean={sub['duration_min'].mean():.1f} min, "
                  f"P90={sub['duration_min'].quantile(0.9):.1f} min, "
                  f"P99={sub['duration_min'].quantile(0.99):.1f} min")

    # What fraction fits within different window sizes?
    print(f"\n  Window coverage analysis:")
    for window_min in [10, 20, 30, 60, 90, 120]:
        frac = (enc_df["duration_min"] <= window_min).mean() * 100
        print(f"    <= {window_min:3d} min: {frac:5.1f}% of encounters")

    # Save stats
    enc_df.to_csv(OUTPUT_DIR / "encounter_duration_stats.csv", index=False)
    print(f"\n  Saved: {OUTPUT_DIR / 'encounter_duration_stats.csv'}")

    # ── Plot ──
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Encounter Duration Analysis (dist < 2.0 NM)", fontsize=16, fontweight="bold")

    # (a) Duration histogram
    ax = axes[0, 0]
    bins = np.arange(0, min(enc_df["duration_min"].max() + 5, 180), 2)
    ax.hist(enc_df["duration_min"], bins=bins, color="#4A90D9", edgecolor="white", alpha=0.85)
    # Mark window sizes
    for wmin, color, ls in [(60, "red", "--"), (30, "orange", ":"), (90, "green", "-.")]:
        ax.axvline(wmin, color=color, ls=ls, lw=2, label=f"{wmin} min window")
    ax.set_xlabel("Encounter Duration (min)")
    ax.set_ylabel("Count")
    ax.set_title("(a) Duration Distribution")
    ax.legend(fontsize=9)

    # (b) Duration by encounter type (box plot with count + percentage labels)
    ax = axes[0, 1]
    types_present = [t for t in ["Head-on", "Crossing", "Overtaking"]
                     if t in enc_df["encounter_type"].values]
    type_data = [enc_df[enc_df["encounter_type"] == t]["duration_min"].values
                 for t in types_present]
    total = len(enc_df)
    colors = {"Head-on": "#E74C3C", "Crossing": "#3498DB", "Overtaking": "#2ECC71"}
    # Build labels with count and percentage
    xlabels = []
    for t in types_present:
        cnt = len(enc_df[enc_df["encounter_type"] == t])
        pct = cnt / total * 100
        xlabels.append(f"{t}\nn={cnt} ({pct:.1f}%)")
    bp = ax.boxplot(type_data, labels=xlabels, patch_artist=True,
                    showfliers=False, widths=0.6)
    for patch, t in zip(bp["boxes"], types_present):
        patch.set_facecolor(colors.get(t, "#999999"))
        patch.set_alpha(0.7)
    ax.axhline(60, color="red", ls="--", lw=1.5, alpha=0.7, label="60 min window")
    ax.set_ylabel("Duration (min)")
    ax.set_title("(b) Duration by Encounter Type")
    ax.legend(fontsize=9)

    # (c) CDF
    ax = axes[1, 0]
    sorted_dur = np.sort(enc_df["duration_min"].values)
    cdf = np.arange(1, len(sorted_dur) + 1) / len(sorted_dur)
    ax.plot(sorted_dur, cdf, color="#4A90D9", lw=2)
    for wmin, color, ls in [(60, "red", "--"), (30, "orange", ":"), (90, "green", "-.")]:
        frac = (enc_df["duration_min"] <= wmin).mean()
        ax.axvline(wmin, color=color, ls=ls, lw=1.5, alpha=0.7)
        ax.annotate(f"{wmin}min: {frac*100:.1f}%",
                    xy=(wmin, frac), xytext=(wmin + 5, frac - 0.08),
                    fontsize=9, color=color,
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.2))
    ax.set_xlabel("Encounter Duration (min)")
    ax.set_ylabel("Cumulative Fraction")
    ax.set_title("(c) CDF — Window Coverage")
    ax.set_xlim(0, min(sorted_dur[-1], 180))
    ax.grid(True, alpha=0.3)

    # (d) Duration vs min distance (scatter)
    ax = axes[1, 1]
    for etype, marker, color in [("Head-on", "o", "#E74C3C"),
                                  ("Crossing", "s", "#3498DB"),
                                  ("Overtaking", "^", "#2ECC71")]:
        sub = enc_df[enc_df["encounter_type"] == etype]
        if len(sub) > 0:
            ax.scatter(sub["min_distance_nm"], sub["duration_min"],
                       c=color, marker=marker, s=15, alpha=0.4, label=etype)
    ax.set_xlabel("CPA Distance (NM)")
    ax.set_ylabel("Encounter Duration (min)")
    ax.set_title("(d) Duration vs CPA Distance")
    ax.legend(fontsize=9)
    ax.set_ylim(0, min(enc_df["duration_min"].max(), 180))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = FIGURE_DIR / "encounter_duration_analysis.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {save_path}")
    plt.close(fig)

    print(f"\nTotal time: {time.time() - t_total:.1f}s")


if __name__ == "__main__":
    main()
