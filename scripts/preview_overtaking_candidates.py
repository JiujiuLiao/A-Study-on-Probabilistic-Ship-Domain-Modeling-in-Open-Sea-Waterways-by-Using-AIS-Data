"""
Quick preview plots for top overtaking encounter candidates.
Produces a 2x3 grid of geographic track plots.
"""

import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "/home/jiujiu/ship_domain/ship_domain_final_version/output/interpolated_ships.pkl"
OUTDIR = "/home/jiujiu/ship_domain/ship_domain_final_version/output"

def haversine_nm(lat1, lon1, lat2, lon2):
    R_nm = 3440.065
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return 2 * R_nm * np.arcsin(np.sqrt(a))

# Top candidates from the search (manually selected for visual diversity)
# Format: (cargo_mmsi, cargo_tidx, target_mmsi, target_tidx, label)
TOP = [
    (210434000, 1, 244180240, 1, "CARGO 210434000 vs OTHER 244180240\nCOG diff 7.8°, SOG diff 5.0 kts, CPA 0.293 NM"),
    (355390000, 9, 231836000, 0, "CARGO 355390000 vs CARGO 231836000\nCOG diff 12.7°, SOG diff 2.7 kts, CPA 0.478 NM"),
    (212018000, 2, 356086000, 1, "CARGO 212018000 vs OTHER 356086000\nCOG diff 8.7°, SOG diff 7.9 kts, CPA 0.349 NM"),
    (257207000, 2, 255806119, 6, "CARGO 257207000 vs CARGO 255806119\nCOG diff 4.3°, SOG diff 4.2 kts, CPA 0.436 NM"),
    (235050837, 0, 341604000, 6, "CARGO 235050837 vs NOTAVAIL 341604000\nCOG diff 26.3°, SOG diff 3.4 kts, CPA 0.263 NM"),
    (255806119, 6, 266258000, 8, "CARGO 255806119 vs TANKER 266258000\nCOG diff 7.7°, SOG diff 2.8 kts, CPA 0.389 NM"),
]

print("Loading data …")
with open(DATA, "rb") as f:
    ships = pickle.load(f)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

for idx, (c_mmsi, c_tidx, t_mmsi, t_tidx, label) in enumerate(TOP):
    ax = axes[idx]

    c_trk = ships[c_mmsi][c_tidx]
    t_trk = ships[t_mmsi][t_tidx]

    c_lat = np.asarray(c_trk["lat"])
    c_lon = np.asarray(c_trk["lon"])
    c_ts = np.asarray(c_trk["timestamp"])
    c_sog = np.mean(c_trk["SOG"])

    t_lat = np.asarray(t_trk["lat"])
    t_lon = np.asarray(t_trk["lon"])
    t_ts = np.asarray(t_trk["timestamp"])
    t_sog = np.mean(t_trk["SOG"])

    # Find overlap period
    overlap_start = max(c_ts[0], t_ts[0])
    overlap_end = min(c_ts[-1], t_ts[-1])

    c_mask = (c_ts >= overlap_start) & (c_ts <= overlap_end)
    t_mask = (t_ts >= overlap_start) & (t_ts <= overlap_end)

    # Plot full tracks
    ax.plot(c_lon, c_lat, "b-", alpha=0.3, lw=0.5, label=f"Own {c_mmsi}")
    ax.plot(t_lon, t_lat, "r-", alpha=0.3, lw=0.5, label=f"Tgt {t_mmsi}")

    # Plot overlap portions with emphasis
    ax.plot(c_lon[c_mask], c_lat[c_mask], "b-", lw=2, alpha=0.8)
    ax.plot(t_lon[t_mask], t_lat[t_mask], "r-", lw=2, alpha=0.8)

    # Mark start/end of overlap
    ax.plot(c_lon[c_mask][0], c_lat[c_mask][0], "bs", ms=8)
    ax.plot(c_lon[c_mask][-1], c_lat[c_mask][-1], "b^", ms=8)
    ax.plot(t_lon[t_mask][0], t_lat[t_mask][0], "rs", ms=8)
    ax.plot(t_lon[t_mask][-1], t_lat[t_mask][-1], "r^", ms=8)

    # CPA point
    common_t = c_ts[c_mask] if np.sum(c_mask) <= np.sum(t_mask) else t_ts[t_mask]
    ci_lat = np.interp(common_t, c_ts, c_lat)
    ci_lon = np.interp(common_t, c_ts, c_lon)
    ti_lat = np.interp(common_t, t_ts, t_lat)
    ti_lon = np.interp(common_t, t_ts, t_lon)
    dists = haversine_nm(ci_lat, ci_lon, ti_lat, ti_lon)
    cpa_idx = np.argmin(dists)
    ax.plot([ci_lon[cpa_idx], ti_lon[cpa_idx]], [ci_lat[cpa_idx], ti_lat[cpa_idx]], "k--", lw=1.5)
    ax.plot(ci_lon[cpa_idx], ci_lat[cpa_idx], "ko", ms=6)
    ax.plot(ti_lon[cpa_idx], ti_lat[cpa_idx], "ko", ms=6)

    ax.set_title(f"#{idx+1}: {label}", fontsize=9)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(fontsize=7, loc="best")
    ax.set_aspect(1 / np.cos(np.radians(np.mean(c_lat))))
    ax.grid(True, alpha=0.3)

plt.tight_layout()
outpath = f"{OUTDIR}/overtaking_candidates_preview.png"
plt.savefig(outpath, dpi=150)
print(f"Saved to {outpath}")
