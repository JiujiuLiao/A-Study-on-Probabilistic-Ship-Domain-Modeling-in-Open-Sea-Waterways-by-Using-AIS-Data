"""
Zoomed preview of top 3 overtaking candidates, showing just the encounter region.
Also prints detailed info about each encounter.
"""

import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime, timezone

DATA = "/home/jiujiu/ship_domain/ship_domain_final_version/output/interpolated_ships.pkl"
OUTDIR = "/home/jiujiu/ship_domain/ship_domain_final_version/output"

def haversine_nm(lat1, lon1, lat2, lon2):
    R_nm = 3440.065
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return 2 * R_nm * np.arcsin(np.sqrt(a))

# Best candidates
TOP = [
    (210434000, 1, 244180240, 1, "#1: CARGO vs OTHER, COG 7.8°, SPD 5.0kts, CPA 0.29"),
    (355390000, 9, 231836000, 0, "#2: CARGO vs CARGO, COG 12.7°, SPD 2.7kts, CPA 0.48"),
    (212018000, 2, 356086000, 1, "#3: CARGO vs OTHER, COG 8.7°, SPD 7.9kts, CPA 0.35"),
]

print("Loading data …")
with open(DATA, "rb") as f:
    ships = pickle.load(f)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for idx, (c_mmsi, c_tidx, t_mmsi, t_tidx, label) in enumerate(TOP):
    ax = axes[idx]

    c_trk = ships[c_mmsi][c_tidx]
    t_trk = ships[t_mmsi][t_tidx]

    c_lat = np.asarray(c_trk["lat"])
    c_lon = np.asarray(c_trk["lon"])
    c_ts = np.asarray(c_trk["timestamp"])
    c_cog = np.asarray(c_trk["COG"])
    c_sog = np.asarray(c_trk["SOG"])

    t_lat = np.asarray(t_trk["lat"])
    t_lon = np.asarray(t_trk["lon"])
    t_ts = np.asarray(t_trk["timestamp"])
    t_cog = np.asarray(t_trk["COG"])
    t_sog = np.asarray(t_trk["SOG"])

    # Find overlap period
    overlap_start = max(c_ts[0], t_ts[0])
    overlap_end = min(c_ts[-1], t_ts[-1])

    c_mask = (c_ts >= overlap_start) & (c_ts <= overlap_end)
    t_mask = (t_ts >= overlap_start) & (t_ts <= overlap_end)

    # Overlap tracks
    c_lat_o = c_lat[c_mask]
    c_lon_o = c_lon[c_mask]
    t_lat_o = t_lat[t_mask]
    t_lon_o = t_lon[t_mask]

    # CPA
    common_t = c_ts[c_mask] if np.sum(c_mask) <= np.sum(t_mask) else t_ts[t_mask]
    ci_lat = np.interp(common_t, c_ts, c_lat)
    ci_lon = np.interp(common_t, c_ts, c_lon)
    ti_lat = np.interp(common_t, t_ts, t_lat)
    ti_lon = np.interp(common_t, t_ts, t_lon)
    dists = haversine_nm(ci_lat, ci_lon, ti_lat, ti_lon)
    cpa_idx = np.argmin(dists)

    # Print detailed info
    print(f"\n{'='*60}")
    print(f"Candidate {label}")
    print(f"{'='*60}")
    print(f"  Own ship:  MMSI {c_mmsi}, type={c_trk['ship_type']}, length={c_trk['ship_length']:.0f}m")
    print(f"             mean COG={np.mean(c_cog[c_mask]):.1f}°, mean SOG={np.mean(c_sog[c_mask]):.1f} kts")
    print(f"  Target:    MMSI {t_mmsi}, type={t_trk['ship_type']}, length={t_trk['ship_length']:.0f}m")
    print(f"             mean COG={np.mean(t_cog[t_mask]):.1f}°, mean SOG={np.mean(t_sog[t_mask]):.1f} kts")
    print(f"  CPA: {dists[cpa_idx]:.3f} NM at ({ci_lat[cpa_idx]:.4f}°N, {ci_lon[cpa_idx]:.4f}°E)")
    ts_cpa = common_t[cpa_idx]
    print(f"  CPA time: {datetime.fromtimestamp(ts_cpa, tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"  Overlap: {datetime.fromtimestamp(overlap_start, tz=timezone.utc).strftime('%Y-%m-%d %H:%M')} - "
          f"{datetime.fromtimestamp(overlap_end, tz=timezone.utc).strftime('%H:%M UTC')} "
          f"({(overlap_end-overlap_start)/60:.0f} min)")

    # Plot
    # Add some context beyond just the overlap
    margin = 0.02  # degrees margin
    all_lat = np.concatenate([c_lat_o, t_lat_o])
    all_lon = np.concatenate([c_lon_o, t_lon_o])

    ax.plot(c_lon_o, c_lat_o, "b-", lw=2.5, alpha=0.8, label=f"Own {c_mmsi}\n({c_trk['ship_type']}, {np.mean(c_sog[c_mask]):.1f}kts)")
    ax.plot(t_lon_o, t_lat_o, "r-", lw=2.5, alpha=0.8, label=f"Tgt {t_mmsi}\n({t_trk['ship_type']}, {np.mean(t_sog[t_mask]):.1f}kts)")

    # Start markers
    ax.plot(c_lon_o[0], c_lat_o[0], "bs", ms=10, zorder=5)
    ax.plot(t_lon_o[0], t_lat_o[0], "rs", ms=10, zorder=5)
    # End markers
    ax.plot(c_lon_o[-1], c_lat_o[-1], "b^", ms=10, zorder=5)
    ax.plot(t_lon_o[-1], t_lat_o[-1], "r^", ms=10, zorder=5)

    # CPA line
    ax.plot([ci_lon[cpa_idx], ti_lon[cpa_idx]], [ci_lat[cpa_idx], ti_lat[cpa_idx]],
            "k--", lw=2, zorder=4)
    ax.annotate(f"CPA={dists[cpa_idx]:.2f} NM",
                xy=((ci_lon[cpa_idx]+ti_lon[cpa_idx])/2, (ci_lat[cpa_idx]+ti_lat[cpa_idx])/2),
                fontsize=9, ha="center", va="bottom", fontweight="bold")

    # Add time stamps every ~30 min
    step = max(1, len(common_t) // 8)
    for j in range(0, len(common_t), step):
        t_str = datetime.fromtimestamp(common_t[j], tz=timezone.utc).strftime("%H:%M")
        ax.annotate(t_str, xy=(ci_lon[j], ci_lat[j]), fontsize=6, color="blue", alpha=0.6,
                   xytext=(5, 5), textcoords="offset points")
        ax.annotate(t_str, xy=(ti_lon[j], ti_lat[j]), fontsize=6, color="red", alpha=0.6,
                   xytext=(5, -10), textcoords="offset points")

    ax.set_xlim(all_lon.min() - margin, all_lon.max() + margin)
    ax.set_ylim(all_lat.min() - margin, all_lat.max() + margin)
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.legend(fontsize=7, loc="best")
    ax.set_aspect(1 / np.cos(np.radians(np.mean(all_lat))))
    ax.grid(True, alpha=0.3)

plt.tight_layout()
outpath = f"{OUTDIR}/overtaking_candidates_zoomed.png"
plt.savefig(outpath, dpi=200)
print(f"\nSaved to {outpath}")
