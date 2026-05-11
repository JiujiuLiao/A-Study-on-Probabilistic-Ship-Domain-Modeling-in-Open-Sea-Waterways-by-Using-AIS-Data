"""
Step 06: Case Study — Ship Domain Risk Assessment with Real AIS Encounters.

Uses interpolated AIS trajectories from the Baltic Sea to demonstrate
domain-based risk assessment on three real COLREGS encounter scenarios
(head-on, crossing, overtaking).

Input:  output/domain_params/domain_CARGO_150-200m.csv
        output/interpolated_ships.pkl
Output: output/figures/06_case_*.png
"""

import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
from math import radians, sin, cos, sqrt, atan2, degrees

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Liberation Sans", "Arial", "DejaVu Sans"]

# ============================================================================
# Config
# ============================================================================

OUTPUT_DIR = Path("output")
FIGURE_DIR = OUTPUT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

DOMAIN_CSV = OUTPUT_DIR / "domain_params" / "domain_CARGO_150-200m.csv"
INTERP_PKL = OUTPUT_DIR / "interpolated_ships.pkl"

# Encounter definitions (from CSSD analysis)
# Each: (own_mmsi, target_mmsi, cpa_timestamp, window_min_before, window_min_after)
ENCOUNTERS = {
    "headon": {
        "own_mmsi": 209339000,   # CARGO 170m
        "tgt_mmsi": 257182000,   # PASSENGER 224m
        "cpa_t": 1626147547,
        "window_before": 5,      # minutes before CPA (fast closing ~30kts)
        "window_after": 5,
        "label": "Head-on Encounter",
        "colregs": "COLREGS Rule 14: both vessels alter course to starboard",
    },
    "crossing": {
        "own_mmsi": 210195000,   # CARGO 170m
        "tgt_mmsi": 265874000,   # PASSENGER 177m
        "cpa_t": 1626076905,
        "window_before": 8,
        "window_after": 8,
        "label": "Crossing Encounter",
        "colregs": "COLREGS Rule 15: give-way vessel must keep out of the way",
    },
    "overtaking": {
        "own_mmsi": 205795000,   # CARGO 171m
        "tgt_mmsi": 636018136,   # CARGO 149m
        "cpa_t": 1626236590,
        "window_before": 12,
        "window_after": 12,
        "label": "Overtaking Encounter",
        "colregs": "COLREGS Rule 13: overtaking vessel must keep clear",
    },
}


# ============================================================================
# Geodesic utilities
# ============================================================================

def haversine_nm(lat1, lon1, lat2, lon2):
    """Haversine distance in nautical miles."""
    R_NM = 3440.065  # Earth radius in NM
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * R_NM * atan2(sqrt(a), sqrt(1 - a))


def true_bearing_deg(lat1, lon1, lat2, lon2):
    """True bearing from point 1 to point 2 in degrees [0, 360)."""
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = sin(dlon) * cos(lat2)
    y = cos(lat1) * sin(lat2) - sin(lat1) * cos(lat2) * cos(dlon)
    brg = degrees(atan2(x, y))
    return brg % 360


# ============================================================================
# Load and smooth domain boundaries
# ============================================================================

def load_domain(csv_path):
    """Load domain CSV and return smoothed boundary curves."""
    df = pd.read_csv(csv_path)
    thetas = df["theta_rad"].values
    boundaries = {
        "forbidden": df["r_min"].values,
        "desired": df["desired"].values,
        "alpha_0.5": df["alpha_0.5"].values,
        "alpha_0.9": df["alpha_0.9"].values,
    }
    smoothed = {}
    for name, radii in boundaries.items():
        radii_s = gaussian_filter1d(radii, sigma=0.8, mode='wrap')
        thetas_ext = np.concatenate([thetas - 2 * np.pi, thetas, thetas + 2 * np.pi])
        radii_ext = np.concatenate([radii_s, radii_s, radii_s])
        cs = CubicSpline(thetas_ext, radii_ext)
        smoothed[name] = cs
    return df, smoothed


def eval_boundary(spline, theta):
    """Evaluate a smoothed boundary at given angle(s)."""
    return np.clip(spline(theta), 0, None)


def classify_risk(distance, theta, smoothed):
    """Classify risk level given distance and relative bearing."""
    r_forb = eval_boundary(smoothed["forbidden"], theta)
    r_des = eval_boundary(smoothed["desired"], theta)
    r_a05 = eval_boundary(smoothed["alpha_0.5"], theta)

    if distance <= r_forb:
        return "CRITICAL", "#C62828"
    elif distance <= r_des:
        return "WARNING", "#FF6F00"
    elif distance <= r_a05:
        return "CAUTION", "#FBC02D"
    else:
        return "SAFE", "#4CAF50"


# ============================================================================
# Extract real encounter trajectory
# ============================================================================

def find_track_at_time(tracks, t):
    """Find the track that contains timestamp t."""
    for track in tracks:
        ts = track["timestamp"]
        if ts[0] <= t <= ts[-1]:
            return track
    return None


def extract_encounter(interp_data, enc_cfg):
    """
    Extract time-synchronized trajectory data for an encounter.
    Returns: times_min, distances, rel_bearings_deg, own_info, tgt_info
    """
    own_mmsi = enc_cfg["own_mmsi"]
    tgt_mmsi = enc_cfg["tgt_mmsi"]
    cpa_t = enc_cfg["cpa_t"]
    win_before = enc_cfg["window_before"] * 60  # seconds
    win_after = enc_cfg["window_after"] * 60

    # Find tracks
    own_track = find_track_at_time(interp_data[own_mmsi], cpa_t)
    tgt_track = find_track_at_time(interp_data[tgt_mmsi], cpa_t)

    if own_track is None or tgt_track is None:
        raise ValueError(f"Track not found for encounter at t={cpa_t}")

    # Determine overlapping time window
    t_start = max(own_track["timestamp"][0], tgt_track["timestamp"][0],
                  cpa_t - win_before)
    t_end = min(own_track["timestamp"][-1], tgt_track["timestamp"][-1],
                cpa_t + win_after)

    # Build common time grid (30-second intervals)
    common_ts = np.arange(t_start, t_end + 1, 30)

    # Interpolate own ship positions
    own_ts = np.array(own_track["timestamp"])
    own_lat = np.interp(common_ts, own_ts, own_track["lat"])
    own_lon = np.interp(common_ts, own_ts, own_track["lon"])
    own_cog = np.interp(common_ts, own_ts, own_track["COG"])
    own_sog = np.interp(common_ts, own_ts, own_track["SOG"])

    # Interpolate target ship positions
    tgt_ts = np.array(tgt_track["timestamp"])
    tgt_lat = np.interp(common_ts, tgt_ts, tgt_track["lat"])
    tgt_lon = np.interp(common_ts, tgt_ts, tgt_track["lon"])
    tgt_cog = np.interp(common_ts, tgt_ts, tgt_track["COG"])
    tgt_sog = np.interp(common_ts, tgt_ts, tgt_track["SOG"])

    # Compute distances and relative bearings
    distances = np.array([haversine_nm(own_lat[i], own_lon[i], tgt_lat[i], tgt_lon[i])
                          for i in range(len(common_ts))])
    true_bearings = np.array([true_bearing_deg(own_lat[i], own_lon[i],
                                               tgt_lat[i], tgt_lon[i])
                              for i in range(len(common_ts))])
    rel_bearings = (true_bearings - own_cog) % 360

    # Time in minutes relative to start
    times_min = (common_ts - common_ts[0]) / 60.0

    # Ship info for description
    own_info = {
        "mmsi": own_mmsi,
        "type": own_track["ship_type"],
        "length": own_track["ship_length"],
        "mean_sog": np.mean(own_sog),
        "mean_cog": np.mean(own_cog),
    }
    tgt_info = {
        "mmsi": tgt_mmsi,
        "type": tgt_track["ship_type"],
        "length": tgt_track["ship_length"],
        "mean_sog": np.mean(tgt_sog),
        "mean_cog": np.mean(tgt_cog),
    }

    # Geographic data for track plot
    geo = {
        "common_ts": common_ts,
        "own_lat": own_lat, "own_lon": own_lon,
        "own_cog": own_cog, "own_sog": own_sog,
        "tgt_lat": tgt_lat, "tgt_lon": tgt_lon,
        "tgt_cog": tgt_cog, "tgt_sog": tgt_sog,
    }

    return times_min, distances, rel_bearings, own_info, tgt_info, geo


# ============================================================================
# Geographic track visualization
# ============================================================================

def plot_geographic_tracks(scenario_name, times_min, distances, geo,
                           own_info, tgt_info, save_path):
    """
    Plot both ships' geographic tracks with connecting lines at equal time
    intervals, showing how the encounter unfolds in real space.
    """
    own_lat = geo["own_lat"]
    own_lon = geo["own_lon"]
    own_cog = geo["own_cog"]
    tgt_lat = geo["tgt_lat"]
    tgt_lon = geo["tgt_lon"]
    tgt_cog = geo["tgt_cog"]

    # Convert to relative NM from centroid
    mid_lat = np.mean(np.concatenate([own_lat, tgt_lat]))
    mid_lon = np.mean(np.concatenate([own_lon, tgt_lon]))
    nm_per_deg_lat = 60.0
    nm_per_deg_lon = 60.0 * cos(radians(mid_lat))

    own_x = (own_lon - mid_lon) * nm_per_deg_lon
    own_y = (own_lat - mid_lat) * nm_per_deg_lat
    tgt_x = (tgt_lon - mid_lon) * nm_per_deg_lon
    tgt_y = (tgt_lat - mid_lat) * nm_per_deg_lat

    cpa_idx = np.argmin(distances)

    # Pad the ranges so tracks don't touch the edges
    pad = 0.3  # NM
    x_range = max(np.ptp(np.concatenate([own_x, tgt_x])) + 2 * pad, 0.8)
    y_range = max(np.ptp(np.concatenate([own_y, tgt_y])) + 2 * pad, 0.8)
    aspect = x_range / y_range
    # Keep figure proportional to data aspect but within reasonable bounds
    if aspect > 2.0:
        fig_w, fig_h = 14, max(6, 14 / aspect)
    elif aspect < 0.5:
        fig_w, fig_h = max(6, 14 * aspect), 14
    else:
        fig_w, fig_h = 10, 10

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_facecolor("#F5F5F5")

    # Ship tracks
    ax.plot(own_x, own_y, "-o", color="#1565C0", linewidth=2.5, markersize=3,
            markevery=max(1, len(own_x) // 15), alpha=0.9,
            label=f"Own: {own_info['type']} (L={own_info['length']:.0f}m)",
            zorder=5)
    ax.plot(tgt_x, tgt_y, "-o", color="#C62828", linewidth=2.5, markersize=3,
            markevery=max(1, len(tgt_x) // 15), alpha=0.9,
            label=f"Target: {tgt_info['type']} (L={tgt_info['length']:.0f}m)",
            zorder=5)

    # Connecting lines — draw all but only label a few key ones
    n_pts = len(times_min)
    line_interval = max(1, n_pts // 15)       # thin connecting lines
    label_interval = max(1, n_pts // 5)       # text labels (fewer)

    for i in range(0, n_pts, line_interval):
        ax.plot([own_x[i], tgt_x[i]], [own_y[i], tgt_y[i]],
                "-", color="#9E9E9E", linewidth=0.7, alpha=0.5, zorder=3)

    # Text labels on a few connecting lines only (not CPA — separate)
    for i in range(0, n_pts, label_interval):
        if abs(i - cpa_idx) < label_interval // 2:
            continue  # skip near CPA, handled separately
        mx = (own_x[i] + tgt_x[i]) / 2
        my = (own_y[i] + tgt_y[i]) / 2
        ax.annotate(f"t={times_min[i]:.0f}m",
                    (mx, my), fontsize=7, color="#757575",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white",
                              ec="#BDBDBD", alpha=0.8), zorder=4)

    # CPA connecting line (highlighted)
    ax.plot([own_x[cpa_idx], tgt_x[cpa_idx]],
            [own_y[cpa_idx], tgt_y[cpa_idx]],
            "-", color="#E91E63", linewidth=2.5, zorder=7)
    mx_cpa = (own_x[cpa_idx] + tgt_x[cpa_idx]) / 2
    my_cpa = (own_y[cpa_idx] + tgt_y[cpa_idx]) / 2
    # Place CPA label below if near the top of the plot
    all_y = np.concatenate([own_y, tgt_y])
    cpa_y_frac = (my_cpa - all_y.min()) / (all_y.max() - all_y.min() + 1e-9)
    cpa_offset = (25, -35) if cpa_y_frac > 0.6 else (25, 25)
    ax.annotate(f"CPA = {distances[cpa_idx]:.2f} NM\n"
                f"t = {times_min[cpa_idx]:.0f} min",
                (mx_cpa, my_cpa), fontsize=10, fontweight="bold",
                color="#E91E63",
                textcoords="offset points", xytext=cpa_offset,
                arrowprops=dict(arrowstyle="->", color="#E91E63", lw=1.5),
                bbox=dict(boxstyle="round,pad=0.3", fc="#FCE4EC",
                          ec="#E91E63"),
                zorder=9)

    # Start markers (triangle up)
    ax.scatter([own_x[0]], [own_y[0]], s=140, color="#1565C0", marker="^",
               edgecolor="white", linewidth=2, zorder=8)
    ax.scatter([tgt_x[0]], [tgt_y[0]], s=140, color="#C62828", marker="^",
               edgecolor="white", linewidth=2, zorder=8)

    # End markers (square)
    ax.scatter([own_x[-1]], [own_y[-1]], s=140, color="#1565C0", marker="s",
               edgecolor="white", linewidth=2, zorder=8)
    ax.scatter([tgt_x[-1]], [tgt_y[-1]], s=140, color="#C62828", marker="s",
               edgecolor="white", linewidth=2, zorder=8)

    # CPA position markers (star)
    ax.scatter([own_x[cpa_idx]], [own_y[cpa_idx]], s=220, color="#E91E63",
               marker="*", edgecolor="white", linewidth=1.5, zorder=8)
    ax.scatter([tgt_x[cpa_idx]], [tgt_y[cpa_idx]], s=220, color="#E91E63",
               marker="*", edgecolor="white", linewidth=1.5, zorder=8)

    # COG arrows at start, CPA, end
    arrow_scale = max(x_range, y_range) * 0.06
    for i in [0, cpa_idx, n_pts - 1]:
        for xx, yy, cog_arr, clr in [
            (own_x, own_y, own_cog, "#1565C0"),
            (tgt_x, tgt_y, tgt_cog, "#C62828"),
        ]:
            cog_r = radians(cog_arr[i])
            ax.annotate("",
                        xy=(xx[i] + arrow_scale * sin(cog_r),
                            yy[i] + arrow_scale * cos(cog_r)),
                        xytext=(xx[i], yy[i]),
                        arrowprops=dict(arrowstyle="-|>", color=clr, lw=2),
                        zorder=6)

    # Set axis limits with padding
    all_x = np.concatenate([own_x, tgt_x])
    ax.set_xlim(all_x.min() - pad, all_x.max() + pad)
    ax.set_ylim(all_y.min() - pad, all_y.max() + pad)

    ax.set_xlabel("East-West (NM)", fontsize=12)
    ax.set_ylabel("North-South (NM)", fontsize=12)
    ax.set_title(f"Geographic Tracks \u2014 {scenario_name}",
                 fontsize=14, fontweight="bold")
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax.legend(loc="best", fontsize=10, framealpha=0.95)

    # Info box
    info = (f"Own: MMSI {own_info['mmsi']}, "
            f"{own_info['mean_sog']:.1f} kts, "
            f"COG {own_info['mean_cog']:.0f}\u00b0\n"
            f"Target: MMSI {tgt_info['mmsi']}, "
            f"{tgt_info['mean_sog']:.1f} kts, "
            f"COG {tgt_info['mean_cog']:.0f}\u00b0")
    ax.text(0.02, 0.02, info, transform=ax.transAxes, fontsize=9,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#1565C0",
                      alpha=0.9))

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {save_path}")
    plt.close(fig)


# ============================================================================
# Domain risk visualization
# ============================================================================

def plot_case_study(scenario_name, times, distances, rel_bearings_deg,
                    smoothed, domain_df, save_path, description=""):
    """Plot polar domain with target trajectory + timeline subplot."""

    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1], wspace=0.35)

    # ── Left: Polar domain plot with trajectory ──
    ax_polar = fig.add_subplot(gs[0], projection="polar")
    ax_polar.set_theta_zero_location("N")
    ax_polar.set_theta_direction(-1)
    ax_polar.set_facecolor("white")

    # Draw domain zones (filled bands)
    theta_fine = np.linspace(0, 2 * np.pi, 300)
    theta_close = np.append(theta_fine, theta_fine[0])

    r_forb = np.append(eval_boundary(smoothed["forbidden"], theta_fine),
                       eval_boundary(smoothed["forbidden"], theta_fine[0]))
    r_des = np.append(eval_boundary(smoothed["desired"], theta_fine),
                      eval_boundary(smoothed["desired"], theta_fine[0]))
    r_a05 = np.append(eval_boundary(smoothed["alpha_0.5"], theta_fine),
                      eval_boundary(smoothed["alpha_0.5"], theta_fine[0]))
    r_a09 = np.append(eval_boundary(smoothed["alpha_0.9"], theta_fine),
                      eval_boundary(smoothed["alpha_0.9"], theta_fine[0]))

    # Fill zones
    ax_polar.fill(theta_close, r_a09, color="#E8F5E9", alpha=0.4, zorder=1)
    ax_polar.fill(theta_close, r_a05, color="#FFF9C4", alpha=0.5, zorder=2)
    ax_polar.fill(theta_close, r_des, color="#FFE0B2", alpha=0.5, zorder=3)
    ax_polar.fill(theta_close, r_forb, color="#FFCDD2", alpha=0.6, zorder=4)

    # Boundary lines
    ax_polar.plot(theta_close, r_forb, "-", color="#C62828", linewidth=2.5,
                  label=r"Forbidden ($r_{min}$)", zorder=6)
    ax_polar.plot(theta_close, r_des, "-", color="#FF6F00", linewidth=2,
                  label=r"Desired ($r^*$)", zorder=6)
    ax_polar.plot(theta_close, r_a05, "--", color="#FBC02D", linewidth=1.5,
                  label=r"$\alpha$=0.5", zorder=6)
    ax_polar.plot(theta_close, r_a09, ":", color="#4CAF50", linewidth=1.5,
                  label=r"$\alpha$=0.9", zorder=6)

    # Target trajectory colored by risk
    rb_rad = np.radians(rel_bearings_deg)
    for i in range(len(times) - 1):
        risk, color = classify_risk(distances[i], rb_rad[i], smoothed)
        ax_polar.plot(rb_rad[i:i + 2], distances[i:i + 2], "-", color=color,
                      linewidth=3, alpha=0.8, zorder=8)

    # Start and end markers
    ax_polar.scatter([rb_rad[0]], [distances[0]], s=150, color="#1565C0",
                     marker="^", zorder=10, edgecolor="white", linewidth=2,
                     label="Target start")
    ax_polar.scatter([rb_rad[-1]], [distances[-1]], s=150, color="#424242",
                     marker="v", zorder=10, edgecolor="white", linewidth=2,
                     label="Target end")

    # CPA marker (closest point)
    cpa_idx = np.argmin(distances)
    ax_polar.scatter([rb_rad[cpa_idx]], [distances[cpa_idx]], s=200,
                     color="#E91E63", marker="*", zorder=11,
                     edgecolor="white", linewidth=1.5,
                     label=f"CPA = {distances[cpa_idx]:.2f} NM")

    # Time annotations along trajectory
    step = max(1, len(times) // 8)
    for i in range(0, len(times), step):
        ax_polar.annotate(f"{times[i]:.0f}m", (rb_rad[i], distances[i]),
                          fontsize=7, color="#616161",
                          textcoords="offset points", xytext=(5, 5))

    # Own ship
    ax_polar.plot(0, 0, marker="*", color="#E64B35", markersize=16,
                  linestyle="None", label="Own Ship", zorder=12,
                  markeredgecolor="black", markeredgewidth=1.5)

    # Direction labels
    for deg, lbl in [(0, "BOW\n0\u00b0"), (90, "STBD\n90\u00b0"),
                     (180, "STERN\n180\u00b0"), (270, "PORT\n270\u00b0")]:
        ax_polar.text(np.deg2rad(deg), 2.3, lbl,
                      fontsize=11, fontweight="bold", ha="center", va="center",
                      bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1))

    # Dynamic y-limit: cap at 3.0 NM so the domain zones remain visible
    max_r = min(max(distances.max(), r_a09.max()) * 1.1, 3.0)
    max_r = max(max_r, 2.5)
    ax_polar.set_ylim(0, max_r)
    ax_polar.set_rticks(np.arange(0.5, max_r, 0.5))
    ax_polar.set_rlabel_position(35)
    ax_polar.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax_polar.set_title(f"Domain Risk Assessment\n{scenario_name}",
                       fontsize=14, fontweight="bold", pad=20)

    ax_polar.legend(loc="upper left", bbox_to_anchor=(1.05, 0.5),
                    fontsize=9, frameon=True, fancybox=False,
                    edgecolor="black", framealpha=0.95)

    # ── Right: Distance timeline ──
    ax_time = fig.add_subplot(gs[1])

    # Boundary bands at CPA direction
    cpa_theta = rb_rad[cpa_idx]
    r_f = eval_boundary(smoothed["forbidden"], cpa_theta)
    r_d = eval_boundary(smoothed["desired"], cpa_theta)
    r_5 = eval_boundary(smoothed["alpha_0.5"], cpa_theta)
    r_9 = eval_boundary(smoothed["alpha_0.9"], cpa_theta)

    ax_time.axhspan(0, r_f, color="#FFCDD2", alpha=0.5, label="CRITICAL")
    ax_time.axhspan(r_f, r_d, color="#FFE0B2", alpha=0.5, label="WARNING")
    ax_time.axhspan(r_d, r_5, color="#FFF9C4", alpha=0.5, label="CAUTION")
    ax_time.axhspan(r_5, r_9, color="#E8F5E9", alpha=0.5, label="SAFE")

    ax_time.axhline(r_f, color="#C62828", linewidth=1.5, linestyle="-")
    ax_time.axhline(r_d, color="#FF6F00", linewidth=1.5, linestyle="-")
    ax_time.axhline(r_5, color="#FBC02D", linewidth=1.5, linestyle="--")
    ax_time.axhline(r_9, color="#4CAF50", linewidth=1.5, linestyle=":")

    # Distance curve colored by risk
    for i in range(len(times) - 1):
        risk, color = classify_risk(distances[i], rb_rad[i], smoothed)
        ax_time.plot(times[i:i + 2], distances[i:i + 2], "-", color=color,
                     linewidth=3, zorder=5)

    # CPA marker
    ax_time.scatter([times[cpa_idx]], [distances[cpa_idx]], s=200,
                    color="#E91E63", marker="*", zorder=10, edgecolor="white",
                    linewidth=1.5)
    ax_time.annotate(f"CPA = {distances[cpa_idx]:.2f} NM\nt = {times[cpa_idx]:.0f} min",
                     (times[cpa_idx], distances[cpa_idx]),
                     textcoords="offset points", xytext=(15, 15),
                     fontsize=10, fontweight="bold", color="#E91E63",
                     arrowprops=dict(arrowstyle="->", color="#E91E63", lw=1.5),
                     bbox=dict(boxstyle="round,pad=0.3", fc="#FCE4EC", ec="#E91E63"))

    # Boundary labels
    ax_time.text(times[-1] + 0.5, r_f, r"$r_{min}$", fontsize=9,
                 va="center", color="#C62828", fontweight="bold")
    ax_time.text(times[-1] + 0.5, r_d, r"$r^*$", fontsize=9,
                 va="center", color="#FF6F00", fontweight="bold")
    ax_time.text(times[-1] + 0.5, r_5, r"$\alpha$=0.5", fontsize=8,
                 va="center", color="#FBC02D")

    ax_time.set_xlabel("Time (minutes)", fontsize=12)
    ax_time.set_ylabel("Distance to Target (NM)", fontsize=12)
    ax_time.set_title(f"Distance Timeline \u2014 {scenario_name}",
                      fontsize=14, fontweight="bold")
    ax_time.set_xlim(times[0], times[-1])
    ax_time.set_ylim(0, max(distances.max(), r_9) * 1.1)
    ax_time.grid(axis="both", alpha=0.3)
    ax_time.legend(loc="upper right", fontsize=9, framealpha=0.9)

    # Description box
    if description:
        fig.text(0.5, -0.02, description, fontsize=10, ha="center",
                 bbox=dict(boxstyle="round,pad=0.5", fc="#E3F2FD", ec="#1565C0",
                           alpha=0.95))

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {save_path}")
    plt.close(fig)


# ============================================================================
# Validation: forbidden boundary penetration rate
# ============================================================================

CSSD_PARQUET = Path("output/cssd_open_sea.parquet")
VALIDATION_WINDOW = 600  # ±10 minutes around CPA in seconds
VALIDATION_DT = 30       # seconds between trajectory samples


def validate_forbidden_boundary(interp_data, smoothed, cssd=None,
                                ship_type=None, len_min=None, len_max=None):
    """
    For encounters matching the given type/length filter, extract the
    full trajectory (±10 min around CPA) and check whether it crosses the
    smoothed forbidden boundary at any point.

    Parameters
    ----------
    interp_data : dict  — interpolated trajectories keyed by MMSI
    smoothed    : dict  — smoothed domain splines (from load_domain)
    cssd        : DataFrame — full CSSD dataset (loaded once, passed in)
    ship_type   : str — e.g. "CARGO", "TANKER", "PASSENGER"
    len_min     : float — minimum own_ship_length (inclusive)
    len_max     : float — maximum own_ship_length (exclusive), None for no upper bound
                          Matches domain building convention (>=min, <max)

    Returns
    -------
    res_df : DataFrame with one row per encounter
    """
    if cssd is None:
        cssd = pd.read_parquet(CSSD_PARQUET)
    avail = set(interp_data.keys())

    mask = pd.Series(True, index=cssd.index)
    if ship_type is not None:
        mask &= cssd["own_ship_type"] == ship_type
    if len_min is not None:
        mask &= cssd["own_ship_length"] >= len_min
    if len_max is not None:
        mask &= cssd["own_ship_length"] < len_max
    subset = cssd[mask]
    subset = subset[
        subset["own_mmsi"].isin(avail) & subset["target_mmsi"].isin(avail)
    ]
    print(f"  Encounters to validate: {len(subset)}")

    results = []
    for _, row in subset.iterrows():
        own_mmsi = int(row["own_mmsi"])
        tgt_mmsi = int(row["target_mmsi"])
        cpa_t = int(row["timestamp"])

        own_track = find_track_at_time(interp_data[own_mmsi], cpa_t)
        tgt_track = find_track_at_time(interp_data[tgt_mmsi], cpa_t)
        if own_track is None or tgt_track is None:
            continue

        t_start = max(own_track["timestamp"][0], tgt_track["timestamp"][0],
                      cpa_t - VALIDATION_WINDOW)
        t_end = min(own_track["timestamp"][-1], tgt_track["timestamp"][-1],
                    cpa_t + VALIDATION_WINDOW)
        if t_end <= t_start:
            continue
        cts = np.arange(t_start, t_end + 1, VALIDATION_DT)
        if len(cts) < 3:
            continue

        own_ts = np.array(own_track["timestamp"])
        tgt_ts = np.array(tgt_track["timestamp"])
        own_lat = np.interp(cts, own_ts, own_track["lat"])
        own_lon = np.interp(cts, own_ts, own_track["lon"])
        own_cog = np.interp(cts, own_ts, own_track["COG"])
        tgt_lat = np.interp(cts, tgt_ts, tgt_track["lat"])
        tgt_lon = np.interp(cts, tgt_ts, tgt_track["lon"])

        n_critical = 0
        for i in range(len(cts)):
            d = haversine_nm(own_lat[i], own_lon[i], tgt_lat[i], tgt_lon[i])
            tb = true_bearing_deg(own_lat[i], own_lon[i],
                                  tgt_lat[i], tgt_lon[i])
            rb_rad = np.radians((tb - own_cog[i]) % 360)
            r_f = max(0, float(eval_boundary(smoothed["forbidden"], rb_rad)))
            if d < r_f:
                n_critical += 1

        results.append({
            "cpa_dist": row["distance"],
            "n_total": len(cts),
            "n_critical": n_critical,
            "pct_critical": n_critical / len(cts) * 100,
        })

    res_df = pd.DataFrame(results)
    res_df["crossed"] = res_df["n_critical"] > 0
    return res_df


def plot_validation(res_df, domain_df, save_path, case_results=None):
    """Three-panel validation figure."""
    n_clean = (~res_df["crossed"]).sum()
    n_cross = res_df["crossed"].sum()
    clean = res_df[~res_df["crossed"]]
    cross = res_df[res_df["crossed"]]

    fig = plt.figure(figsize=(18, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.2, 1], wspace=0.35)

    # ── (a) Pie chart ──
    ax1 = fig.add_subplot(gs[0])
    wedges, texts, autotexts = ax1.pie(
        [n_clean, n_cross],
        labels=[f"Outside forbidden\n({n_clean})",
                f"Crossed forbidden\n({n_cross})"],
        colors=["#4CAF50", "#C62828"],
        autopct="%1.1f%%", startangle=90,
        textprops={"fontsize": 11},
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        pctdistance=0.55,
    )
    for at in autotexts:
        at.set_fontsize(13)
        at.set_fontweight("bold")
    ax1.set_title(
        f"(a) Trajectory-Level Validation\n(n = {len(res_df)} encounters)",
        fontsize=13, fontweight="bold",
    )

    # ── (b) Scatter: CPA dist vs % critical ──
    ax2 = fig.add_subplot(gs[1])
    ax2.scatter(clean["cpa_dist"], clean["pct_critical"], s=8, alpha=0.3,
                color="#4CAF50",
                label=f"Outside forbidden (n={n_clean})", zorder=3)
    ax2.scatter(cross["cpa_dist"], cross["pct_critical"], s=25, alpha=0.7,
                color="#C62828", edgecolor="black", linewidth=0.3,
                label=f"Crossed forbidden (n={n_cross})", zorder=5)

    if case_results:
        for lbl, cpa, pct in case_results:
            ax2.scatter([cpa], [pct], s=150, marker="*", color="#FF6F00",
                        edgecolor="black", linewidth=1, zorder=10)
            ax2.annotate(lbl, (cpa, pct), fontsize=9, fontweight="bold",
                         textcoords="offset points", xytext=(8, 5),
                         color="#FF6F00")

    median_rmin = np.median(domain_df["r_min"].values)
    ax2.axvline(median_rmin, color="#C62828", linestyle="--",
                linewidth=1, alpha=0.5)
    ax2.text(median_rmin + 0.03, 95,
             f"Median $r_{{min}}$\n={median_rmin:.2f} NM",
             fontsize=8, color="#C62828", va="top")
    ax2.set_xlabel("CPA Distance (NM)", fontsize=12)
    ax2.set_ylabel("Trajectory in Forbidden Zone (%)", fontsize=12)
    ax2.set_title("(b) CPA Distance vs Forbidden Zone Penetration",
                   fontsize=13, fontweight="bold")
    ax2.set_xlim(-0.05, 3.0)
    ax2.set_ylim(-3, 105)
    ax2.legend(fontsize=9, loc="upper right", framealpha=0.95)
    ax2.grid(True, alpha=0.3)

    # ── (c) Histogram ──
    ax3 = fig.add_subplot(gs[2])
    bins = np.arange(0, 3.1, 0.1)
    ax3.hist(clean["cpa_dist"], bins=bins, color="#4CAF50", alpha=0.7,
             label="Outside forbidden", edgecolor="white", linewidth=0.5)
    ax3.hist(cross["cpa_dist"], bins=bins, color="#C62828", alpha=0.8,
             label="Crossed forbidden", edgecolor="white", linewidth=0.5)
    ax3.set_xlabel("CPA Distance (NM)", fontsize=12)
    ax3.set_ylabel("Number of Encounters", fontsize=12)
    ax3.set_title("(c) CPA Distance Distribution", fontsize=13,
                   fontweight="bold")
    ax3.legend(fontsize=9, framealpha=0.95)
    ax3.grid(axis="y", alpha=0.3)

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {save_path}")
    plt.close(fig)


# ============================================================================
# Multi-group validation
# ============================================================================

DOMAIN_GROUPS = [
    # (label, csv_filename, ship_type, len_min, len_max)
    # Only groups with >= 9,500 CSSD records (stable modeling)
    ("CARGO 50-100m",     "domain_CARGO_50-100m.csv",      "CARGO",     50,  100),
    ("CARGO 100-150m",    "domain_CARGO_100-150m.csv",     "CARGO",    100,  150),
    ("CARGO 150-200m",    "domain_CARGO_150-200m.csv",     "CARGO",    150,  200),
    ("CARGO >200m",       "domain_CARGO_gt200m.csv",       "CARGO",    200, None),
    ("TANKER 100-150m",   "domain_TANKER_100-150m.csv",    "TANKER",   100,  150),
    ("TANKER 150-200m",   "domain_TANKER_150-200m.csv",    "TANKER",   150,  200),
]


def validate_all_groups(interp_data):
    """Run forbidden-boundary validation for all ship type/length groups."""
    cssd = pd.read_parquet(CSSD_PARQUET)
    domain_dir = OUTPUT_DIR / "domain_params"
    summary_rows = []

    for label, csv_fn, stype, lmin, lmax in DOMAIN_GROUPS:
        csv_path = domain_dir / csv_fn
        if not csv_path.exists():
            print(f"  SKIP {label}: domain CSV not found")
            continue

        print(f"\n  --- {label} ---")
        _, sm = load_domain(csv_path)
        res_df = validate_forbidden_boundary(
            interp_data, sm, cssd=cssd,
            ship_type=stype, len_min=lmin, len_max=lmax,
        )
        if len(res_df) == 0:
            print(f"    No valid encounters")
            continue

        n_total = len(res_df)
        n_clean = (~res_df["crossed"]).sum()
        pct_clean = n_clean / n_total * 100
        print(f"    Result: {n_clean}/{n_total} ({pct_clean:.1f}%) outside forbidden")

        summary_rows.append({
            "group": label,
            "n_encounters": n_total,
            "n_clean": int(n_clean),
            "n_crossed": int(n_total - n_clean),
            "pct_clean": pct_clean,
        })

    summary_df = pd.DataFrame(summary_rows)
    return summary_df


def plot_validation_summary(summary_df, save_path):
    """Bar chart showing forbidden-boundary validation across all groups."""
    fig, ax = plt.subplots(figsize=(12, 6))

    groups = summary_df["group"]
    x = np.arange(len(groups))
    w = 0.6

    bars = ax.bar(x, summary_df["pct_clean"], w,
                  color="#4CAF50", edgecolor="white", linewidth=0.5)

    # Add percentage labels on bars
    for i, bar in enumerate(bars):
        h = bar.get_height()
        n = summary_df.iloc[i]["n_encounters"]
        ax.text(bar.get_x() + w / 2, h + 0.5,
                f"{h:.1f}%\n(n={n})",
                ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Reference line at 95%
    ax.axhline(95, color="#C62828", linestyle="--", linewidth=1, alpha=0.6)
    ax.text(len(groups) - 0.5, 95.3, "95% reference", fontsize=9,
            color="#C62828", ha="right", va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Trajectories Outside Forbidden (%)", fontsize=12)
    ax.set_title("Forbidden Boundary Validation Across Ship Groups",
                 fontsize=14, fontweight="bold")
    y_min = max(0, summary_df["pct_clean"].min() - 5)
    ax.set_ylim(y_min, 102)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {save_path}")
    plt.close(fig)


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Step 06: Case Study — Real AIS Encounter Risk Assessment")
    print("=" * 70)

    # Load domain
    domain_df, smoothed = load_domain(DOMAIN_CSV)
    print("  Loaded domain: CARGO 150-200m")

    # Load interpolated trajectories
    with open(INTERP_PKL, "rb") as f:
        interp_data = pickle.load(f)
    print(f"  Loaded {len(interp_data)} interpolated ships")

    # Process each encounter
    case_results = []
    for key, enc_cfg in ENCOUNTERS.items():
        print(f"\n  Scenario: {enc_cfg['label']}")
        try:
            times, dists, rb_deg, own_info, tgt_info, geo = extract_encounter(
                interp_data, enc_cfg)
        except Exception as e:
            print(f"    ERROR: {e}")
            continue

        cpa_idx = np.argmin(dists)
        print(f"    Own: MMSI {own_info['mmsi']} ({own_info['type']}, "
              f"L={own_info['length']:.0f}m, "
              f"SOG={own_info['mean_sog']:.1f} kts, "
              f"COG={own_info['mean_cog']:.0f} deg)")
        print(f"    Tgt: MMSI {tgt_info['mmsi']} ({tgt_info['type']}, "
              f"L={tgt_info['length']:.0f}m, "
              f"SOG={tgt_info['mean_sog']:.1f} kts, "
              f"COG={tgt_info['mean_cog']:.0f} deg)")
        print(f"    CPA: {dists[cpa_idx]:.3f} NM at t={times[cpa_idx]:.1f} min")
        print(f"    Duration: {times[-1]:.1f} min, {len(times)} points")

        # Compute % critical for this case (for validation scatter markers)
        n_crit = sum(
            1 for i in range(len(dists))
            if dists[i] < max(0, float(eval_boundary(
                smoothed["forbidden"], np.radians(rb_deg[i]))))
        )
        pct_crit = n_crit / len(dists) * 100
        case_results.append((enc_cfg["label"], dists[cpa_idx], pct_crit))
        print(f"    Forbidden penetration: {n_crit}/{len(dists)} points "
              f"({pct_crit:.1f}%)")

        desc = (
            f"Own: {own_info['type']} L={own_info['length']:.0f}m, "
            f"{own_info['mean_sog']:.1f} kts, COG {own_info['mean_cog']:.0f} deg  |  "
            f"Target: {tgt_info['type']} L={tgt_info['length']:.0f}m, "
            f"{tgt_info['mean_sog']:.1f} kts, COG {tgt_info['mean_cog']:.0f} deg  |  "
            f"{enc_cfg['colregs']}"
        )

        # Domain risk polar + timeline plot
        plot_case_study(
            enc_cfg["label"], times, dists, rb_deg, smoothed, domain_df,
            FIGURE_DIR / f"06_case_{key}.png",
            description=desc,
        )

        # Geographic track plot
        plot_geographic_tracks(
            enc_cfg["label"], times, dists, geo, own_info, tgt_info,
            FIGURE_DIR / f"06_geo_{key}.png",
        )

    # ── Validation: forbidden boundary penetration ──
    print("\n" + "=" * 70)
    print("Validation: Forbidden Boundary Penetration Analysis")
    print("=" * 70)
    res_df = validate_forbidden_boundary(interp_data, smoothed,
                                         ship_type="CARGO", len_min=150, len_max=200)
    n_total = len(res_df)
    n_clean = (~res_df["crossed"]).sum()
    n_cross = res_df["crossed"].sum()
    print(f"  Results: {n_clean}/{n_total} ({n_clean/n_total*100:.1f}%) "
          f"trajectories never cross forbidden boundary")
    print(f"  Crossed: {n_cross}/{n_total} ({n_cross/n_total*100:.1f}%)")

    plot_validation(res_df, domain_df,
                    FIGURE_DIR / "06_validation_forbidden.png",
                    case_results=case_results)

    # ── Multi-group validation ──
    print("\n" + "=" * 70)
    print("Multi-Group Validation: All Ship Type/Length Groups")
    print("=" * 70)
    summary_df = validate_all_groups(interp_data)
    print(f"\n  Summary table:")
    print(summary_df.to_string(index=False))
    summary_df.to_csv(OUTPUT_DIR / "validation_summary.csv", index=False)
    print(f"  Saved: {OUTPUT_DIR / 'validation_summary.csv'}")
    plot_validation_summary(summary_df,
                            FIGURE_DIR / "06_validation_all_groups.png")

    print("\nDone.")
