"""
Final zoomed preview of top 5 unique CARGO/TANKER overtaking encounters.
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

# Top 5 unique encounters (picking one side from each pair)
CANDIDATES = [
    # (own_mmsi, own_tidx, tgt_mmsi, tgt_tidx, short_label)
    (355390000, 9, 231836000, 0,
     "A: CARGO 100m vs CARGO 179m\nCOG 12.7°, dSOG 2.7kts, CPA 0.48NM"),
    (265413000, 3, 255806130, 1,
     "B: CARGO 170m vs CARGO 116m\nCOG 12.5°, dSOG 4.9kts, CPA 0.39NM"),
    (255806119, 6, 266258000, 8,
     "C: CARGO 100m vs TANKER 177m\nCOG 7.7°, dSOG 2.8kts, CPA 0.39NM"),
    (311000977, 0, 636016478, 0,
     "D: CARGO 144m vs CARGO 180m\nCOG 8.9°, dSOG 4.3kts, CPA 0.34NM"),
    (376532000, 11, 305299000, 10,
     "E: CARGO 81m vs CARGO 134m\nCOG 9.5°, dSOG 5.5kts, CPA 0.23NM"),
]

print("Loading data …")
with open(DATA, "rb") as f:
    ships = pickle.load(f)

fig, axes = plt.subplots(1, 5, figsize=(25, 5.5))

for idx, (c_mmsi, c_tidx, t_mmsi, t_tidx, label) in enumerate(CANDIDATES):
    ax = axes[idx]
    c_trk = ships[c_mmsi][c_tidx]
    t_trk = ships[t_mmsi][t_tidx]

    c_lat = np.asarray(c_trk["lat"])
    c_lon = np.asarray(c_trk["lon"])
    c_ts = np.asarray(c_trk["timestamp"])
    c_sog = np.asarray(c_trk["SOG"])
    c_cog = np.asarray(c_trk["COG"])

    t_lat = np.asarray(t_trk["lat"])
    t_lon = np.asarray(t_trk["lon"])
    t_ts = np.asarray(t_trk["timestamp"])
    t_sog = np.asarray(t_trk["SOG"])
    t_cog = np.asarray(t_trk["COG"])

    overlap_start = max(c_ts[0], t_ts[0])
    overlap_end = min(c_ts[-1], t_ts[-1])

    c_mask = (c_ts >= overlap_start) & (c_ts <= overlap_end)
    t_mask = (t_ts >= overlap_start) & (t_ts <= overlap_end)

    c_lat_o, c_lon_o = c_lat[c_mask], c_lon[c_mask]
    t_lat_o, t_lon_o = t_lat[t_mask], t_lon[t_mask]

    common_t = c_ts[c_mask] if np.sum(c_mask) <= np.sum(t_mask) else t_ts[t_mask]
    ci_lat = np.interp(common_t, c_ts, c_lat)
    ci_lon = np.interp(common_t, c_ts, c_lon)
    ti_lat = np.interp(common_t, t_ts, t_lat)
    ti_lon = np.interp(common_t, t_ts, t_lon)
    dists = haversine_nm(ci_lat, ci_lon, ti_lat, ti_lon)
    cpa_idx = np.argmin(dists)

    # Print details
    print(f"\n{'='*60}")
    print(f"Candidate {label.split(chr(10))[0]}")
    print(f"  Own: MMSI {c_mmsi} ({c_trk['ship_type']}, {c_trk['ship_length']:.0f}m)")
    print(f"       COG={np.mean(c_cog[c_mask]):.1f}°  SOG={np.mean(c_sog[c_mask]):.1f}kts")
    print(f"  Tgt: MMSI {t_mmsi} ({t_trk['ship_type']}, {t_trk['ship_length']:.0f}m)")
    print(f"       COG={np.mean(t_cog[t_mask]):.1f}°  SOG={np.mean(t_sog[t_mask]):.1f}kts")
    print(f"  CPA={dists[cpa_idx]:.3f} NM at ({ci_lat[cpa_idx]:.4f}N, {ci_lon[cpa_idx]:.4f}E)")
    print(f"  CPA time: {datetime.fromtimestamp(common_t[cpa_idx], tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"  Overlap: {(overlap_end-overlap_start)/60:.0f} min, {len(common_t)} pts")

    # Determine faster ship
    c_mean_sog = float(np.mean(c_sog[c_mask]))
    t_mean_sog = float(np.mean(t_sog[t_mask]))
    if c_mean_sog > t_mean_sog:
        print(f"  -> Own ship faster ({c_mean_sog:.1f} vs {t_mean_sog:.1f} kts)")
    else:
        print(f"  -> Target faster ({t_mean_sog:.1f} vs {c_mean_sog:.1f} kts)")

    # Plot overlap tracks
    ax.plot(c_lon_o, c_lat_o, "b-", lw=2.5, alpha=0.8,
            label=f"Own {c_mmsi}\n{c_trk['ship_type']} {c_trk['ship_length']:.0f}m, {c_mean_sog:.1f}kts")
    ax.plot(t_lon_o, t_lat_o, "r-", lw=2.5, alpha=0.8,
            label=f"Tgt {t_mmsi}\n{t_trk['ship_type']} {t_trk['ship_length']:.0f}m, {t_mean_sog:.1f}kts")

    # Start/end markers
    ax.plot(c_lon_o[0], c_lat_o[0], "bs", ms=9, zorder=5)
    ax.plot(c_lon_o[-1], c_lat_o[-1], "b^", ms=9, zorder=5)
    ax.plot(t_lon_o[0], t_lat_o[0], "rs", ms=9, zorder=5)
    ax.plot(t_lon_o[-1], t_lat_o[-1], "r^", ms=9, zorder=5)

    # CPA line
    ax.plot([ci_lon[cpa_idx], ti_lon[cpa_idx]], [ci_lat[cpa_idx], ti_lat[cpa_idx]],
            "k--", lw=2, zorder=4)
    ax.annotate(f"CPA\n{dists[cpa_idx]:.2f}NM",
                xy=((ci_lon[cpa_idx]+ti_lon[cpa_idx])/2,
                    (ci_lat[cpa_idx]+ti_lat[cpa_idx])/2),
                fontsize=8, ha="center", va="bottom", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8))

    margin = 0.02
    all_lat = np.concatenate([c_lat_o, t_lat_o])
    all_lon = np.concatenate([c_lon_o, t_lon_o])
    ax.set_xlim(all_lon.min() - margin, all_lon.max() + margin)
    ax.set_ylim(all_lat.min() - margin, all_lat.max() + margin)
    ax.set_title(label, fontsize=9)
    ax.set_xlabel("Lon (°E)")
    ax.set_ylabel("Lat (°N)")
    ax.legend(fontsize=6, loc="best")
    ax.set_aspect(1 / np.cos(np.radians(np.mean(all_lat))))
    ax.grid(True, alpha=0.3)

plt.tight_layout()
outpath = f"{OUTDIR}/overtaking_final_5candidates.png"
plt.savefig(outpath, dpi=200)
print(f"\nSaved to {outpath}")
