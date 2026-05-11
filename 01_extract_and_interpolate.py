#!/usr/bin/env python3
"""
Step 01: Load decoded AIS data, extract trajectories, filter, and interpolate.

Outputs:
  - output/accepted_ships.pkl    (filtered TargetShip objects, for CSSD metadata)
  - output/interpolated_ships.pkl (interpolated trajectory data)
  - output/figures/trajectory_summary.png

Usage:
  python 01_extract_and_interpolate.py
"""
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Any
from collections import Counter

import pytsa
from pytsa.structs import Track
from pytsa.trajectories.rules import Recipe
from pytsa import Inspector

from config import (
    DYNAMIC_DATA_FILES, STATIC_DATA_FILES, BOUNDING_BOX,
    MIN_SPEED_KNOTS, MAX_SPEED_KNOTS, TREX_NJOBS,
    MIN_TRACK_POINTS, MIN_CONVEX_HULL_AREA, MIN_LAT_LON_SPAN,
    MIN_SHIP_LENGTH_M,
    INTERPOLATION_MODE, INTERPOLATION_INTERVAL_S,
    OUTPUT_ROOT, FIGURES_DIR,
)


# ==============================================================================
# Step 1: Load data and extract trajectories
# ==============================================================================

def load_and_extract():
    """Load AIS data and extract trajectories using pytsa."""
    print("=" * 70)
    print("STEP 1: Loading AIS data and extracting trajectories")
    print("=" * 70)

    # Verify data files exist
    for f in DYNAMIC_DATA_FILES + STATIC_DATA_FILES:
        if not f.exists():
            print(f"ERROR: Data file not found: {f}")
            sys.exit(1)

    frame = pytsa.BoundingBox(**BOUNDING_BOX)

    def msg_preprocessor(df: pd.DataFrame) -> pd.DataFrame:
        valid_mmsi = df["MMSI"].astype(str).str.len() == 9
        valid_motion = (
            (df["speed"] > MIN_SPEED_KNOTS)
            & (df["course"] >= 0)
            & (df["course"] <= 360)
            & (df["speed"] != MAX_SPEED_KNOTS)
        )
        return df[valid_motion & valid_mmsi]

    search_agent = pytsa.SearchAgent(
        dynamic_paths=DYNAMIC_DATA_FILES,
        static_paths=STATIC_DATA_FILES,
        frame=frame,
        preprocessor=msg_preprocessor,
    )

    ships = search_agent.extract_trajectories(
        method=pytsa.TREXMethod.PAULIG,
        njobs=TREX_NJOBS,
        skip_tsplit=False,
    )

    print(f"\nExtracted {len(ships)} ships")
    total_tracks = sum(len(s.tracks) for s in ships.values())
    print(f"Total tracks: {total_tracks}")

    return search_agent, ships


# ==============================================================================
# Step 2: Filter trajectories
# ==============================================================================

def filter_trajectories(ships):
    """Apply quality filters to remove low-quality trajectories."""
    print("\n" + "=" * 70)
    print("STEP 2: Filtering trajectories")
    print("=" * 70)

    def quality_filter(track: Track) -> bool:
        """Return True to REJECT the track."""
        if len(track) < MIN_TRACK_POINTS:
            return True
        try:
            import utm
            from scipy.spatial import ConvexHull

            lats = [p.lat for p in track]
            lons = [p.lon for p in track]
            lat_span = np.ptp(lats)
            lon_span = np.ptp(lons)

            # If spatial span is large enough, keep regardless of hull area
            if max(lat_span, lon_span) > MIN_LAT_LON_SPAN:
                return False

            # Check convex hull area
            res = utm.from_latlon(np.array(lats), np.array(lons))
            points = np.array([res[0], res[1]]).T
            area = ConvexHull(points).area
            return area < MIN_CONVEX_HULL_AREA
        except Exception:
            return True

    recipe = Recipe(quality_filter)
    inspector = Inspector(data=ships, recipe=recipe)
    accepted, rejected = inspector.inspect()

    # Filter out ships with invalid ship length (0, negative, or None)
    invalid_length_mmsis = [
        mmsi for mmsi, s in accepted.items()
        if (getattr(s, "ship_length", None) is None
            or getattr(s, "ship_length", 0) <= MIN_SHIP_LENGTH_M)
    ]
    for mmsi in invalid_length_mmsis:
        rejected[mmsi] = accepted.pop(mmsi)

    n_accepted_tracks = sum(len(s.tracks) for s in accepted.values())
    n_rejected_tracks = sum(len(s.tracks) for s in rejected.values())

    print(f"Accepted: {len(accepted)} ships, {n_accepted_tracks} tracks")
    print(f"Rejected: {len(rejected)} ships, {n_rejected_tracks} tracks")
    if invalid_length_mmsis:
        print(f"  (including {len(invalid_length_mmsis)} ships removed "
              f"for ship_length <= {MIN_SHIP_LENGTH_M} m)")

    # Ship type summary
    type_counter = Counter()
    for s in accepted.values():
        st = getattr(getattr(s, "ship_type", None), "name", "UNKNOWN")
        type_counter[st] += 1
    print("\nAccepted ships by type:")
    for t, c in type_counter.most_common():
        print(f"  {t}: {c}")

    return accepted


# ==============================================================================
# Step 3: Interpolate trajectories
# ==============================================================================

def interpolate_all_ships(
    ships: Dict[int, "pytsa.TargetShip"],
    mode: str = "linear",
    interval: int = 30,
) -> Dict[int, List[Dict[str, Any]]]:
    """
    Interpolate all tracks at a fixed time interval.

    Returns:
        {mmsi: [{"timestamp": [...], "lat": [...], "lon": [...],
                  "COG": [...], "SOG": [...], "ship_type": str,
                  "ship_length": float|None}, ...]}
    """
    print(f"\n{'=' * 70}")
    print(f"STEP 3: Interpolating trajectories (mode={mode}, interval={interval}s)")
    print("=" * 70)

    result: Dict[int, List[Dict[str, Any]]] = {}
    stats = {"ships_in": len(ships), "tracks_in": 0, "tracks_out": 0,
             "too_few": 0, "interp_fail": 0, "no_interp": 0}

    for mmsi, ship in ships.items():
        tracks = getattr(ship, "tracks", None) or []
        if not tracks:
            continue

        try:
            ship.interpolate(mode)
        except Exception:
            continue

        stats["tracks_in"] += len(tracks)
        ship_out = []

        for track in tracks:
            if len(track) < 2:
                stats["too_few"] += 1
                continue
            if getattr(track, "_interpolation_failed", False):
                stats["interp_fail"] += 1
                continue
            if getattr(track, "_interpolation", None) is None:
                stats["no_interp"] += 1
                continue

            t0 = int(track[0].timestamp)
            t1 = int(track[-1].timestamp)
            if t1 <= t0:
                continue

            sample_ts = np.arange(t0, t1 + 1, max(1, interval), dtype=int)
            if sample_ts.size == 0:
                sample_ts = np.array([t0], dtype=int)

            try:
                pred = np.asarray(track.interpolate_at(sample_ts))
            except Exception:
                continue

            if pred.ndim == 1:
                pred = pred.reshape(4, 1)
            if pred.shape[0] != 4:
                continue

            lat = np.asarray(pred[0], dtype=float)
            lon = np.asarray(pred[1], dtype=float)
            cog = np.mod(np.asarray(pred[2], dtype=float), 360.0)
            sog = np.asarray(pred[3], dtype=float)

            mask = ~(np.isnan(lat) | np.isnan(lon) | np.isnan(cog) | np.isnan(sog))
            if not np.any(mask):
                continue

            ship_type = getattr(getattr(ship, "ship_type", None), "name", "UNKNOWN")
            ship_length = getattr(ship, "ship_length", None)

            ship_out.append({
                "timestamp": sample_ts[mask].tolist(),
                "lat": lat[mask].tolist(),
                "lon": lon[mask].tolist(),
                "COG": cog[mask].tolist(),
                "SOG": sog[mask].tolist(),
                "ship_type": ship_type,
                "ship_length": float(ship_length) if ship_length is not None else None,
            })

        if ship_out:
            result[mmsi] = ship_out
            stats["tracks_out"] += len(ship_out)

    print(f"Ships: {stats['ships_in']} -> {len(result)}")
    print(f"Tracks: {stats['tracks_in']} -> {stats['tracks_out']}")
    print(f"  Skipped: too_few={stats['too_few']}, interp_fail={stats['interp_fail']}, "
          f"no_interp={stats['no_interp']}")

    return result


# ==============================================================================
# Step 4: Summary visualization
# ==============================================================================

def plot_summary(accepted, interpolated_ships):
    """Generate summary statistics plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Ship type distribution
    type_counter = Counter()
    for s in accepted.values():
        st = getattr(getattr(s, "ship_type", None), "name", "UNKNOWN")
        type_counter[st] += 1
    types, counts = zip(*type_counter.most_common(10))
    axes[0].barh(range(len(types)), counts, color="steelblue")
    axes[0].set_yticks(range(len(types)))
    axes[0].set_yticklabels(types, fontsize=9)
    axes[0].set_xlabel("Number of ships")
    axes[0].set_title("Ship type distribution (accepted)")
    axes[0].invert_yaxis()

    # 2. Track length distribution
    track_lengths = []
    for ship_tracks in interpolated_ships.values():
        for tr in ship_tracks:
            track_lengths.append(len(tr["timestamp"]))
    axes[1].hist(track_lengths, bins=50, color="steelblue", edgecolor="white")
    axes[1].set_xlabel("Number of interpolated points per track")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"Track length distribution (n={len(track_lengths)})")

    # 3. Speed distribution
    all_speeds = []
    for ship_tracks in interpolated_ships.values():
        for tr in ship_tracks:
            all_speeds.extend(tr["SOG"])
    all_speeds = np.array(all_speeds)
    axes[2].hist(all_speeds[all_speeds < 30], bins=60, color="steelblue", edgecolor="white")
    axes[2].set_xlabel("Speed over ground (knots)")
    axes[2].set_ylabel("Count")
    axes[2].set_title(f"SOG distribution (n={len(all_speeds)})")

    plt.tight_layout()
    out_path = FIGURES_DIR / "01_trajectory_summary.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nSummary plot saved to: {out_path}")


# ==============================================================================
# Main
# ==============================================================================

def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Extract
    search_agent, ships = load_and_extract()

    # Step 2: Filter
    accepted = filter_trajectories(ships)

    # Step 3: Interpolate
    interpolated_ships = interpolate_all_ships(
        accepted,
        mode=INTERPOLATION_MODE,
        interval=INTERPOLATION_INTERVAL_S,
    )

    # Step 4: Save
    print(f"\n{'=' * 70}")
    print("Saving outputs...")
    print("=" * 70)

    accepted_path = OUTPUT_ROOT / "accepted_ships.pkl"
    interp_path = OUTPUT_ROOT / "interpolated_ships.pkl"

    with open(accepted_path, "wb") as f:
        pickle.dump(accepted, f)
    print(f"Saved accepted ships -> {accepted_path}")

    with open(interp_path, "wb") as f:
        pickle.dump(interpolated_ships, f)
    print(f"Saved interpolated ships -> {interp_path}")

    # Step 5: Visualize
    plot_summary(accepted, interpolated_ships)

    print(f"\n{'=' * 70}")
    print("Step 01 complete!")
    print(f"  Accepted ships: {len(accepted)}")
    print(f"  Interpolated ships: {len(interpolated_ships)}")
    print(f"  Total interpolated tracks: {sum(len(v) for v in interpolated_ships.values())}")
    print("=" * 70)


if __name__ == "__main__":
    main()
