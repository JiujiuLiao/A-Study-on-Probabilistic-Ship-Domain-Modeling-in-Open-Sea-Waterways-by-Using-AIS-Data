"""
Shared utility functions for the ship domain pipeline.
"""
import numpy as np
from math import radians, sin, cos, degrees, atan2
from bisect import bisect_left


def compute_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    True bearing from (lat1, lon1) to (lat2, lon2) in degrees [0, 360).
    Measured clockwise from true North.
    """
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = sin(dlon) * cos(lat2)
    y = cos(lat1) * sin(lat2) - sin(lat1) * cos(lat2) * cos(dlon)
    return (degrees(atan2(x, y)) + 360) % 360


def haversine_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Great-circle distance in nautical miles using the Haversine formula.
    """
    R = 3440.065  # Earth radius in nautical miles
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return float(R * c)


def nearest_gap_seconds(t: int, ship) -> int | None:
    """
    Smallest time gap (seconds) between timestamp t and the nearest original
    AIS message across all tracks of a pytsa TargetShip.
    Returns None if t is outside all tracks.
    """
    best = None
    for tr in ship.tracks:
        if not tr:
            continue
        if t < tr[0].timestamp or t > tr[-1].timestamp:
            continue
        ts = [m.timestamp for m in tr]
        i = bisect_left(ts, t)
        cand = []
        if i > 0:
            cand.append(t - ts[i - 1])
        if i < len(ts):
            cand.append(ts[i] - t)
        if cand:
            gap = min(abs(x) for x in cand)
            best = gap if best is None else min(best, gap)
    return best


def relative_bearing(absolute_bearing: float, own_cog: float) -> float:
    """
    Convert absolute bearing to relative bearing (relative to ship heading).
    0 = bow, 90 = starboard, 180 = stern, 270 = port.
    Returns NaN if own_cog is NaN.
    """
    if np.isnan(own_cog):
        return float("nan")
    return (absolute_bearing - own_cog) % 360


def bearing_to_sector(rel_bearing: float, sector_angle_deg: float) -> int:
    """
    Map a relative bearing (0-360) to a sector index.
    E.g., with 15-degree sectors: 0->sector 0, 15->sector 1, ..., 345->sector 23.
    """
    if np.isnan(rel_bearing):
        return -1
    return int(rel_bearing // sector_angle_deg)
