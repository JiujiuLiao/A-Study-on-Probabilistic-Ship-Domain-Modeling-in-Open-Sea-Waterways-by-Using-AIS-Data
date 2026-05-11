"""
Generate an improved interpolation process demonstration figure for Chapter 3.

Shows a CARGO vessel track segment with irregular AIS reports (top row)
and the corresponding 30-second linearly interpolated result (bottom row).
Three panels: (a) Spatial trajectory, (b) COG over time, (c) SOG over time.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timezone
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────────
PROJ   = Path("/home/jiujiu/ship_domain/ship_domain_final_version")
OUTPUT = PROJ / "output"
FIGDIR = OUTPUT / "figures"
IMGDIR = PROJ / "paper" / "img"

# ── style (consistent with other paper figures) ───────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif":  ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# ── colors (matching SSD/CSSD definition figure style) ────────────────────────
C_ORIG  = "#1A3A6B"   # dark navy blue for original points
C_INTERP = "#B0B0B0"  # medium gray for interpolated points
C_LINE  = "#9E9E9E"   # lighter gray for interpolated line


def unix_to_dt(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def angular_interp(cog0, cog1, frac):
    """Interpolate COG handling 0/360 wraparound."""
    diff = (cog1 - cog0 + 540) % 360 - 180
    return (cog0 + frac * diff) % 360


def main():
    # ── Load data ──────────────────────────────────────────────────────────
    with open(OUTPUT / "accepted_ships.pkl", "rb") as f:
        accepted = pickle.load(f)

    ship = accepted[209014000]  # CARGO vessel
    track = ship.tracks[1]
    msgs = track.messages[:12]  # 12 original points, ~18 min

    # Original data
    orig_ts  = np.array([m.timestamp for m in msgs], dtype=float)
    orig_lat = np.array([m.lat for m in msgs])
    orig_lon = np.array([m.lon for m in msgs])
    orig_cog = np.array([m.COG for m in msgs])
    orig_sog = np.array([m.SOG for m in msgs])
    orig_dt  = [unix_to_dt(t) for t in orig_ts]

    # Interpolated data (30s intervals)
    t0, t1 = int(orig_ts[0]), int(orig_ts[-1])
    interp_ts = np.arange(t0, t1 + 1, 30, dtype=float)
    interp_lat = np.interp(interp_ts, orig_ts, orig_lat)
    interp_lon = np.interp(interp_ts, orig_ts, orig_lon)
    interp_sog = np.interp(interp_ts, orig_ts, orig_sog)

    # COG needs angular interpolation
    interp_cog = np.empty_like(interp_ts)
    for i, t in enumerate(interp_ts):
        idx = np.searchsorted(orig_ts, t, side="right") - 1
        idx = np.clip(idx, 0, len(orig_ts) - 2)
        frac = (t - orig_ts[idx]) / (orig_ts[idx + 1] - orig_ts[idx])
        frac = np.clip(frac, 0, 1)
        interp_cog[i] = angular_interp(orig_cog[idx], orig_cog[idx + 1], frac)

    interp_dt = [unix_to_dt(t) for t in interp_ts]

    n_orig = len(orig_ts)
    n_interp = len(interp_ts)

    # ── Plot ───────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5),
                             facecolor="white")

    # ── (a) Spatial trajectory ─────────────────────────────────────────────
    ax = axes[0]
    ax.set_facecolor("white")
    ax.plot(interp_lon, interp_lat, '-', color=C_LINE, linewidth=1.0,
            zorder=1)
    ax.scatter(interp_lon, interp_lat, c=C_INTERP, s=15, zorder=2,
               edgecolors="white", linewidths=0.3,
               label=f"Interpolated (n={n_interp}, 30 s)")
    ax.scatter(orig_lon, orig_lat, c=C_ORIG, s=40, zorder=3,
               edgecolors="white", linewidths=0.5,
               label=f"Original (n={n_orig})")

    # Mark start and end (same shape, different color)
    ax.scatter(orig_lon[0], orig_lat[0], c="#2E7D32", s=70, zorder=4,
               edgecolors="white", linewidths=0.5, label="Start")
    ax.scatter(orig_lon[-1], orig_lat[-1], c="#C62828", s=70, zorder=4,
               edgecolors="white", linewidths=0.5, label="End")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("(a) Spatial trajectory")
    ax.legend(loc="upper right", fontsize=7, framealpha=0.9)
    ax.ticklabel_format(useOffset=False)
    ax.grid(True, alpha=0.15)

    # ── (b) COG over time ─────────────────────────────────────────────────
    ax = axes[1]
    ax.set_facecolor("white")
    ax.plot(interp_dt, interp_cog, '-', color=C_LINE, linewidth=1.0,
            zorder=1)
    ax.scatter(interp_dt, interp_cog, c=C_INTERP, s=12, zorder=2,
               edgecolors="white", linewidths=0.3,
               label="Interpolated (30 s)")
    ax.scatter(orig_dt, orig_cog, c=C_ORIG, s=40, zorder=3,
               edgecolors="white", linewidths=0.5,
               label="Original")
    ax.scatter(orig_dt[0], orig_cog[0], c="#2E7D32", s=70, zorder=4,
               edgecolors="white", linewidths=0.5, label="Start")
    ax.scatter(orig_dt[-1], orig_cog[-1], c="#C62828", s=70, zorder=4,
               edgecolors="white", linewidths=0.5, label="End")

    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("COG (degrees)")
    ax.set_facecolor("white")
    ax.set_title("(b) Course over ground")
    ax.legend(loc="lower left", fontsize=7)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(True, alpha=0.15)

    # ── (c) SOG over time ─────────────────────────────────────────────────
    ax = axes[2]
    ax.set_facecolor("white")
    ax.plot(interp_dt, interp_sog, '-', color=C_LINE, linewidth=1.0,
            zorder=1)
    ax.scatter(interp_dt, interp_sog, c=C_INTERP, s=12, zorder=2,
               edgecolors="white", linewidths=0.3,
               label="Interpolated (30 s)")
    ax.scatter(orig_dt, orig_sog, c=C_ORIG, s=40, zorder=3,
               edgecolors="white", linewidths=0.5,
               label="Original")
    ax.scatter(orig_dt[0], orig_sog[0], c="#2E7D32", s=70, zorder=4,
               edgecolors="white", linewidths=0.5, label="Start")
    ax.scatter(orig_dt[-1], orig_sog[-1], c="#C62828", s=70, zorder=4,
               edgecolors="white", linewidths=0.5, label="End")

    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("SOG (knots)")
    ax.set_title("(c) Speed over ground")
    ax.legend(loc="lower right", fontsize=7)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(True, alpha=0.15)

    plt.tight_layout()

    for path in [FIGDIR / "interpolation_demo.png",
                 IMGDIR / "interpolation_demo.png"]:
        fig.savefig(path)
    plt.close(fig)
    print(f"Saved: interpolation_demo.png")
    print(f"  Original points: {n_orig}, Interpolated points: {n_interp}")


if __name__ == "__main__":
    main()
