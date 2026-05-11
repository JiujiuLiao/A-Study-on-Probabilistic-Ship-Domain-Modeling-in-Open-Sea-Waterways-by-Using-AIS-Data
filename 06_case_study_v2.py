"""
Step 06 v2: Case Study — Ship Domain Risk Assessment.

Generates one figure per encounter (head-on, crossing, overtaking).
Each figure has four panels:
  (a) Geographic tracks with time-sync lines
  (b) Polar domain + target trajectory
  (c) Distance & Collision Risk over time
  (d) DCPA and TCPA over time

Styling aim: simplicity comparable to Zhang & Meng (2020) Fig. 2-4.
"""

import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from matplotlib.transforms import Affine2D
from scipy.interpolate import CubicSpline
from pathlib import Path
from math import radians, sin, cos, sqrt, atan2, degrees

import cartopy.crs as ccrs
import cartopy.feature as cfeature

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 13
plt.rcParams["legend.fontsize"] = 11
plt.rcParams["xtick.labelsize"] = 11
plt.rcParams["ytick.labelsize"] = 11

# ============================================================================
# Config
# ============================================================================

OUTPUT_DIR = Path("/home/jiujiu/ship_domain/ship_domain_final_version/output")
FIGURE_DIR = OUTPUT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

DOMAIN_CSV = OUTPUT_DIR / "domain_params" / "domain_type_CARGO.csv"
INTERP_PKL = OUTPUT_DIR / "interpolated_ships.pkl"

ENCOUNTERS = {
    "headon": {
        "own_mmsi": 209339000, "tgt_mmsi": 257182000,
        "cpa_t": 1626147547, "window_before": 5, "window_after": 5,
        "label": "Head-on Encounter",
        "colregs": "COLREGS Rule 14: both vessels alter course to starboard",
        "fig_name": "06_case_headon_v2.png",
    },
    "crossing": {
        "own_mmsi": 210195000, "tgt_mmsi": 265874000,
        "cpa_t": 1626076905, "window_before": 8, "window_after": 8,
        "label": "Crossing Encounter",
        "colregs": "COLREGS Rule 15: give-way vessel must keep out of the way",
        "fig_name": "06_case_crossing_v2.png",
    },
    "overtaking": {
        "own_mmsi": 231836000, "tgt_mmsi": 355390000,
        "cpa_t": 1626631624, "window_before": 10, "window_after": 10,
        "label": "Overtaking Encounter",
        "colregs": "COLREGS Rule 13: overtaking vessel must keep clear",
        "fig_name": "06_case_overtaking_v2.png",
    },
}

# Ship marker path (same as 05_results_viz.py)
_SHIP_VERTS = [
    (0.0,  0.50), (0.15, 0.20), (0.15, -0.30),
    (0.10, -0.45), (-0.10, -0.45), (-0.15, -0.30),
    (-0.15, 0.20), (0.0,  0.50),
]
_SHIP_CODES = [MplPath.MOVETO] + [MplPath.LINETO] * 6 + [MplPath.CLOSEPOLY]
_SHIP_PATH = MplPath(_SHIP_VERTS, _SHIP_CODES)


def draw_ship_marker(ax, color="#1A237E", size=0.06):
    """Draw ship icon at centre of polar axis (matches §5 figures)."""
    patch = PathPatch(
        _SHIP_PATH.transformed(Affine2D().scale(size).translate(0.5, 0.5)),
        facecolor=color, edgecolor="black", linewidth=0.8,
        transform=ax.transAxes, zorder=10,
    )
    ax.add_patch(patch)


# Colour palette — refined, less saturated
COLOR_OWN = "#2C3E50"   # dark slate-blue
COLOR_TGT = "#E67E22"   # warm orange

# alpha-contour styling (matches 05_results_viz.py)
ALPHA_STYLE = [
    ("R_alpha_0.50", r"$\alpha = 0.50$", "#8FAFC4", "-",            1.0),
    ("R_alpha_0.75", r"$\alpha = 0.75$", "#A8C4D4", (0, (5, 2)),    0.8),
    ("R_alpha_0.90", r"$\alpha = 0.90$", "#BFD5E2", (0, (5,1,1,1)), 0.8),
    ("R_alpha_0.95", r"$\alpha = 0.95$", "#D4E3EE", (0, (1, 1)),    0.7),
]


# ============================================================================
# Utilities
# ============================================================================

def haversine_nm(lat1, lon1, lat2, lon2):
    R_NM = 3440.065
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1; dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2 * R_NM * atan2(sqrt(a), sqrt(1-a))


def true_bearing_deg(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = sin(dlon) * cos(lat2)
    y = cos(lat1)*sin(lat2) - sin(lat1)*cos(lat2)*cos(dlon)
    return degrees(atan2(x, y)) % 360


def smooth_boundary(values, sector_centers_deg, num_points=360):
    valid = ~np.isnan(values)
    if valid.sum() < 4:
        return None, None
    angles = sector_centers_deg[valid]
    vals = values[valid]
    wrapped_a = np.concatenate([angles - 360, angles, angles + 360])
    wrapped_v = np.concatenate([vals, vals, vals])
    cs = CubicSpline(wrapped_a, wrapped_v)
    fine_a = np.linspace(0, 360, num_points, endpoint=False)
    fine_v = np.maximum(cs(fine_a), 0)
    return np.radians(fine_a), fine_v


def eval_boundary_at_angle(df, column, angle_deg):
    sector_centers = df["bearing_center"].values
    values = df[column].values
    valid = ~np.isnan(values)
    if valid.sum() < 4:
        return 0.0
    angles = sector_centers[valid]
    vals = values[valid]
    wrapped_a = np.concatenate([angles - 360, angles, angles + 360])
    wrapped_v = np.concatenate([vals, vals, vals])
    cs = CubicSpline(wrapped_a, wrapped_v)
    return max(float(cs(float(angle_deg) % 360)), 0.0)


def compute_cr(distance, angle_deg, df):
    r_min = eval_boundary_at_angle(df, "r_min",        angle_deg)
    r_a50 = eval_boundary_at_angle(df, "R_alpha_0.50", angle_deg)
    r_a75 = eval_boundary_at_angle(df, "R_alpha_0.75", angle_deg)
    r_a90 = eval_boundary_at_angle(df, "R_alpha_0.90", angle_deg)
    r_a95 = eval_boundary_at_angle(df, "R_alpha_0.95", angle_deg)
    r_safe = r_a95 * 1.5
    xs = [0.0, r_min, r_a50, r_a75, r_a90, r_a95, r_safe]
    ys = [1.0, 1.00,  0.50,  0.25,  0.10,  0.05,  0.00]
    for i in range(1, len(xs)):
        if xs[i] <= xs[i-1]:
            xs[i] = xs[i-1] + 1e-6
    return max(0.0, min(1.0, float(np.interp(distance, xs, ys))))


def compute_dcpa_tcpa(own_lat, own_lon, own_cog, own_sog,
                      tgt_lat, tgt_lon, tgt_cog, tgt_sog):
    """Compute DCPA (NM) and TCPA (minutes) at each time step.

    Uses local Cartesian approximation:
      - x (East), y (North) in NM relative to own ship
      - Velocity from COG/SOG in knots (NM/h)
      - TCPA = -(dx*dvx + dy*dvy) / (dvx^2 + dvy^2)  [hours -> minutes]
      - DCPA = distance at predicted CPA position
    """
    n = len(own_lat)
    dcpa = np.zeros(n)
    tcpa = np.zeros(n)

    for i in range(n):
        # Relative position in NM (local tangent plane)
        dlat = tgt_lat[i] - own_lat[i]
        dlon = tgt_lon[i] - own_lon[i]
        mid_lat_rad = radians((own_lat[i] + tgt_lat[i]) / 2.0)
        dy = dlat * 60.0                        # 1 deg lat ≈ 60 NM
        dx = dlon * 60.0 * cos(mid_lat_rad)     # corrected for latitude

        # Velocity components (NM/h): COG measured clockwise from North
        own_vx = own_sog[i] * sin(radians(own_cog[i]))
        own_vy = own_sog[i] * cos(radians(own_cog[i]))
        tgt_vx = tgt_sog[i] * sin(radians(tgt_cog[i]))
        tgt_vy = tgt_sog[i] * cos(radians(tgt_cog[i]))

        # Relative velocity (target w.r.t. own)
        dvx = tgt_vx - own_vx
        dvy = tgt_vy - own_vy

        v_rel_sq = dvx**2 + dvy**2
        if v_rel_sq < 1e-8:
            # Nearly zero relative speed — no meaningful CPA prediction
            tcpa[i] = 0.0
            dcpa[i] = sqrt(dx**2 + dy**2)
        else:
            t_cpa_h = -(dx * dvx + dy * dvy) / v_rel_sq  # hours
            tcpa[i] = t_cpa_h * 60.0  # convert to minutes

            # Predicted CPA position
            cpa_dx = dx + dvx * t_cpa_h
            cpa_dy = dy + dvy * t_cpa_h
            dcpa[i] = sqrt(cpa_dx**2 + cpa_dy**2)

    return dcpa, tcpa


# ============================================================================
# Extract encounter
# ============================================================================

def find_track_at_time(tracks, t):
    for track in tracks:
        ts = track["timestamp"]
        if ts[0] <= t <= ts[-1]:
            return track
    return None


def extract_encounter(interp_data, enc_cfg):
    own_mmsi = enc_cfg["own_mmsi"]; tgt_mmsi = enc_cfg["tgt_mmsi"]
    cpa_t = enc_cfg["cpa_t"]
    win_b = enc_cfg["window_before"] * 60
    win_a = enc_cfg["window_after"] * 60

    own_track = find_track_at_time(interp_data[own_mmsi], cpa_t)
    tgt_track = find_track_at_time(interp_data[tgt_mmsi], cpa_t)
    if own_track is None or tgt_track is None:
        raise ValueError(f"Track not found for encounter at t={cpa_t}")

    t_start = max(own_track["timestamp"][0], tgt_track["timestamp"][0],
                  cpa_t - win_b)
    t_end = min(own_track["timestamp"][-1], tgt_track["timestamp"][-1],
                cpa_t + win_a)
    common_ts = np.arange(t_start, t_end + 1, 30)

    own_ts = np.array(own_track["timestamp"])
    own_lat = np.interp(common_ts, own_ts, own_track["lat"])
    own_lon = np.interp(common_ts, own_ts, own_track["lon"])
    own_cog = np.interp(common_ts, own_ts, own_track["COG"])
    own_sog = np.interp(common_ts, own_ts, own_track["SOG"])

    tgt_ts = np.array(tgt_track["timestamp"])
    tgt_lat = np.interp(common_ts, tgt_ts, tgt_track["lat"])
    tgt_lon = np.interp(common_ts, tgt_ts, tgt_track["lon"])
    tgt_cog = np.interp(common_ts, tgt_ts, tgt_track["COG"])
    tgt_sog = np.interp(common_ts, tgt_ts, tgt_track["SOG"])

    n = len(common_ts)
    distances = np.array([haversine_nm(own_lat[i], own_lon[i],
                          tgt_lat[i], tgt_lon[i]) for i in range(n)])
    true_bearings = np.array([true_bearing_deg(own_lat[i], own_lon[i],
                              tgt_lat[i], tgt_lon[i]) for i in range(n)])
    rel_bearings = (true_bearings - own_cog) % 360
    times_min = (common_ts - common_ts[0]) / 60.0

    own_info = {"type": own_track["ship_type"],
                "length": own_track["ship_length"],
                "mean_sog": float(np.mean(own_sog)),
                "mean_cog": float(np.mean(own_cog))}
    tgt_info = {"type": tgt_track["ship_type"],
                "length": tgt_track["ship_length"],
                "mean_sog": float(np.mean(tgt_sog)),
                "mean_cog": float(np.mean(tgt_cog))}
    geo = {"own_lat": own_lat, "own_lon": own_lon,
           "tgt_lat": tgt_lat, "tgt_lon": tgt_lon,
           "own_cog": own_cog, "own_sog": own_sog,
           "tgt_cog": tgt_cog, "tgt_sog": tgt_sog}

    return times_min, distances, rel_bearings, own_info, tgt_info, geo


# ============================================================================
# Panel (a): Geographic tracks — minimal
# ============================================================================

def draw_panel_geo(ax, geo, times_min, distances, own_info, tgt_info, label):
    own_lat = geo["own_lat"]; own_lon = geo["own_lon"]
    tgt_lat = geo["tgt_lat"]; tgt_lon = geo["tgt_lon"]
    n = len(times_min)
    cpa_idx = int(np.argmin(distances))

    # Background — pure white
    ax.set_facecolor("white")
    ax.add_feature(cfeature.NaturalEarthFeature(
        "physical", "land", "10m",
        edgecolor="#aaaaaa", facecolor="#e8e8e8", linewidth=0.5), zorder=1)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"),
                   edgecolor="#aaaaaa", linewidth=0.5, zorder=2)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#cccccc",
                      alpha=0.5, linestyle="--")
    gl.top_labels = False; gl.right_labels = False
    gl.xlabel_style = {"size": 10, "color": "#666"}
    gl.ylabel_style = {"size": 10, "color": "#666"}

    # Extent
    all_lat = np.concatenate([own_lat, tgt_lat])
    all_lon = np.concatenate([own_lon, tgt_lon])
    pad_lat = max(0.03, (all_lat.max() - all_lat.min()) * 0.35)
    pad_lon = max(0.04, (all_lon.max() - all_lon.min()) * 0.35)
    ax.set_extent([all_lon.min()-pad_lon, all_lon.max()+pad_lon,
                   all_lat.min()-pad_lat, all_lat.max()+pad_lat],
                  crs=ccrs.PlateCarree())

    # Time-sync lines (every 2 min)
    step = 4
    for i in range(0, n, step):
        ax.plot([own_lon[i], tgt_lon[i]], [own_lat[i], tgt_lat[i]],
                "-", color="#cccccc", linewidth=0.4, alpha=0.6,
                transform=ccrs.PlateCarree(), zorder=3)

    # Tracks — dots (not continuous lines)
    pc = ccrs.PlateCarree()
    ax.scatter(own_lon, own_lat, s=18, color=COLOR_OWN, zorder=5,
               transform=pc)
    ax.scatter(tgt_lon, tgt_lat, s=18, color=COLOR_TGT, zorder=5,
               transform=pc)

    # Start / end markers
    for lons, lats, clr in [(own_lon, own_lat, COLOR_OWN),
                             (tgt_lon, tgt_lat, COLOR_TGT)]:
        ax.scatter(lons[0], lats[0], s=60, color=clr, marker="^",
                   edgecolor="white", linewidth=0.8, transform=pc, zorder=7)
        ax.scatter(lons[-1], lats[-1], s=60, color=clr, marker="s",
                   edgecolor="white", linewidth=0.8, transform=pc, zorder=7)

    # CPA
    ax.plot([own_lon[cpa_idx], tgt_lon[cpa_idx]],
            [own_lat[cpa_idx], tgt_lat[cpa_idx]],
            "--", color="#E91E63", linewidth=1.2,
            transform=pc, zorder=6)
    ax.scatter([own_lon[cpa_idx], tgt_lon[cpa_idx]],
               [own_lat[cpa_idx], tgt_lat[cpa_idx]],
               s=100, color="#E91E63", marker="*",
               edgecolor="white", linewidth=0.8, transform=pc, zorder=8)
    mid_lon = (own_lon[cpa_idx] + tgt_lon[cpa_idx]) / 2
    mid_lat = (own_lat[cpa_idx] + tgt_lat[cpa_idx]) / 2
    ax.annotate(f"CPA = {distances[cpa_idx]:.2f} NM",
                xy=(mid_lon, mid_lat), xytext=(8, 8),
                textcoords="offset points", fontsize=12, color="#E91E63",
                fontweight="bold", transform=pc, zorder=9,
                bbox=dict(boxstyle="round,pad=0.2", fc="white",
                          ec="#E91E63", alpha=0.9))

    # Legend
    legend_items = [
        Line2D([0], [0], color=COLOR_OWN, lw=2.5, label="Own ship"),
        Line2D([0], [0], color=COLOR_TGT, lw=2.5, label="Target"),
    ]
    ax.legend(handles=legend_items, loc="upper left", fontsize=11,
              framealpha=0.9, edgecolor="#ccc")
    ax.set_title(f"(a) Geographic tracks", fontsize=14, fontweight="bold")


# ============================================================================
# Panel (b): Polar domain + target trajectory — clean like Fig. 2(a)
# ============================================================================

def draw_panel_polar(ax, times_min, distances, rel_bearings_deg,
                     domain_df, label):
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    sector_c = domain_df["bearing_center"].values

    # alpha-contours
    for col, lbl, color, ls, lw in ALPHA_STYLE:
        if col not in domain_df.columns:
            continue
        th, rv = smooth_boundary(domain_df[col].values, sector_c)
        if th is not None:
            ax.plot(np.append(th, th[0]), np.append(rv, rv[0]),
                    color=color, linewidth=lw, linestyle=ls,
                    label=lbl, alpha=0.7, zorder=2)

    # Forbidden boundary
    th, rv = smooth_boundary(domain_df["r_min"].values, sector_c)
    if th is not None:
        ax.plot(np.append(th, th[0]), np.append(rv, rv[0]),
                "-", color="#C62828", linewidth=2.2,
                label="Forbidden boundary", zorder=4)

    # Desired boundary
    th, rv = smooth_boundary(domain_df["desired_boundary"].values, sector_c)
    if th is not None:
        ax.plot(np.append(th, th[0]), np.append(rv, rv[0]),
                "--", color="#222", linewidth=1.8,
                label="Desired boundary", zorder=4)

    # Target trajectory — dots with time-based color gradient
    rb_rad = np.radians(rel_bearings_deg)
    ax.plot(rb_rad, distances, "-", color=COLOR_TGT, linewidth=0.5,
            alpha=0.25, zorder=5)
    # Color gradient: dark orange (start) → light (end), using time as index
    t_norm = (times_min - times_min[0]) / (times_min[-1] - times_min[0])
    from matplotlib.colors import LinearSegmentedColormap
    cmap_tgt = LinearSegmentedColormap.from_list(
        "tgt", ["#C0392B", COLOR_TGT, "#F9E79F"], N=256)
    ax.scatter(rb_rad, distances, s=22, c=t_norm, cmap=cmap_tgt,
               zorder=6, edgecolors="white", linewidths=0.3)

    # Start, CPA, end as larger markers
    cpa_idx = int(np.argmin(distances))
    ax.scatter([rb_rad[0]], [distances[0]], s=60, color=COLOR_TGT,
               marker="^", edgecolor="white", linewidth=1.0, zorder=8)
    ax.scatter([rb_rad[-1]], [distances[-1]], s=60, color="#555",
               marker="v", edgecolor="white", linewidth=1.0, zorder=8)
    ax.scatter([rb_rad[cpa_idx]], [distances[cpa_idx]], s=100,
               color="#E91E63", marker="*", edgecolor="white",
               linewidth=0.8, zorder=9)

    # Time labels at start, CPA, end only
    for i, txt in [(0, f"$t_0$"), (cpa_idx, "CPA"),
                    (len(times_min)-1, f"$t_{{end}}$")]:
        ax.annotate(txt, (rb_rad[i], distances[i]),
                    fontsize=11, fontweight="bold", color="#333",
                    textcoords="offset points", xytext=(6, 6))

    # Own ship icon at centre (same as §5 figures)
    draw_ship_marker(ax, color="#1A237E", size=0.06)

    # Axis styling (match §5)
    r95 = domain_df["R_alpha_0.95"].values
    max_r = min(max(distances.max(), float(np.nanmax(r95))) * 1.1, 3.0)
    max_r = max(max_r, 2.5)
    ax.set_ylim(0, max_r)
    ax.set_yticks(np.arange(0.5, max_r + 0.01, 0.5))
    ax.set_yticklabels([f"{v:.1f}" for v in np.arange(0.5, max_r+0.01, 0.5)],
                        fontsize=10, color="#555")
    ax.set_rlabel_position(45)
    ax.grid(True, linewidth=0.4, alpha=0.4, color="#999")
    ax.spines["polar"].set_linewidth(0.5)
    ax.set_thetagrids(
        np.arange(0, 360, 45),
        labels=["0\u00b0","45\u00b0","90\u00b0","135\u00b0",
                "180\u00b0","225\u00b0","270\u00b0","315\u00b0"],
        fontsize=11, color="#777")

    # Manual legend — include target dots + own ship icon
    legend_extra = [
        Line2D([0], [0], color=COLOR_TGT, marker="o", markersize=4,
               linestyle="-", linewidth=0.5, alpha=0.6,
               label="Target trajectory"),
        Line2D([0], [0], color="#1A237E", marker="^", markersize=7,
               linestyle="None", label="Own ship"),
    ]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + legend_extra,
              loc="upper right", bbox_to_anchor=(1.35, 1.12),
              fontsize=9, frameon=True, edgecolor="#ccc", framealpha=0.95)

    ax.set_title(f"(b) Domain and target trajectory",
                 fontsize=14, fontweight="bold", pad=20)


# ============================================================================
# Panel (c): Distance & CR — clean like Fig. 2(b)
# ============================================================================

def draw_panel_timeline(ax, times_min, distances, rel_bearings_deg,
                        domain_df, label):
    cpa_idx = int(np.argmin(distances))
    n = len(times_min)

    # Forbidden and desired boundary at bow direction (0°) as reference lines
    r_min_bow = eval_boundary_at_angle(domain_df, "r_min", rel_bearings_deg[cpa_idx])
    r_des_bow = eval_boundary_at_angle(domain_df, "desired_boundary", rel_bearings_deg[cpa_idx])
    ax.axhline(r_min_bow, color="#C62828", linewidth=1.2, linestyle="--", alpha=0.6, zorder=3)
    ax.axhline(r_des_bow, color="#555", linewidth=1.2, linestyle=":", alpha=0.6, zorder=3)
    ax.text(times_min[0] + 0.15, r_min_bow + 0.03, "Forbidden", fontsize=10,
            color="#C62828", alpha=0.8, va="bottom")
    ax.text(times_min[0] + 0.15, r_des_bow + 0.03, "Desired", fontsize=10,
            color="#555", alpha=0.8, va="bottom")

    # Distance (blue, left axis)
    ax.plot(times_min, distances, "-o", color=COLOR_OWN, linewidth=2.0,
            markersize=0, zorder=5, label="Distance (NM)")
    ax.scatter([times_min[cpa_idx]], [distances[cpa_idx]], s=120,
               color="#E91E63", marker="*", zorder=8, edgecolor="white")
    ax.annotate(f"CPA = {distances[cpa_idx]:.2f} NM",
                (times_min[cpa_idx], distances[cpa_idx]),
                textcoords="offset points", xytext=(10, 10),
                fontsize=12, fontweight="bold", color="#E91E63",
                bbox=dict(boxstyle="round,pad=0.2", fc="white",
                          ec="#E91E63", alpha=0.9))

    ax.set_xlabel("Time (minutes)", fontsize=13)
    ax.set_ylabel("Distance to target (NM)", fontsize=13, color=COLOR_OWN)
    ax.tick_params(axis="y", colors=COLOR_OWN)
    ax.set_xlim(times_min[0], times_min[-1])
    ax.set_ylim(0, distances.max() * 1.15)
    ax.grid(True, alpha=0.25, linestyle="--")

    # CR (red, right axis)
    ax_cr = ax.twinx()
    cr_vals = np.array([compute_cr(distances[i], rel_bearings_deg[i],
                        domain_df) for i in range(n)])
    ax_cr.plot(times_min, cr_vals, "-", color=COLOR_TGT, linewidth=2.0,
               zorder=6, label="Collision risk")
    ax_cr.scatter([times_min[cpa_idx]], [cr_vals[cpa_idx]], s=120,
                  color="#E91E63", marker="*", zorder=8, edgecolor="white")
    ax_cr.annotate(f"CR = {cr_vals[cpa_idx]:.2f}",
                   (times_min[cpa_idx], cr_vals[cpa_idx]),
                   textcoords="offset points", xytext=(-55, -15),
                   fontsize=12, fontweight="bold", color=COLOR_TGT,
                   bbox=dict(boxstyle="round,pad=0.2", fc="white",
                             ec=COLOR_TGT, alpha=0.9))

    ax_cr.set_ylabel("Collision risk", fontsize=13, color=COLOR_TGT)
    ax_cr.set_ylim(-0.05, 1.15)
    ax_cr.tick_params(axis="y", colors=COLOR_TGT)

    # Combined legend
    lines_1, labels_1 = ax.get_legend_handles_labels()
    lines_2, labels_2 = ax_cr.get_legend_handles_labels()
    ax.legend(lines_1 + lines_2, labels_1 + labels_2,
              loc="upper right", fontsize=11, framealpha=0.9, edgecolor="#ccc")

    ax.set_title(f"(c) Distance and collision risk",
                 fontsize=14, fontweight="bold")


# ============================================================================
# Panel (d): DCPA & TCPA — stacked like Zhang & Meng (2020) Fig. 3/4
# ============================================================================

def draw_panel_dcpa_tcpa(ax_dcpa, ax_tcpa, times_min, distances, geo):
    """Draw DCPA and TCPA as two stacked subplots.
    Annotations are placed at the actual CPA time (consistent with panel c).
    """
    dcpa, tcpa = compute_dcpa_tcpa(
        geo["own_lat"], geo["own_lon"], geo["own_cog"], geo["own_sog"],
        geo["tgt_lat"], geo["tgt_lon"], geo["tgt_cog"], geo["tgt_sog"],
    )

    # Use actual CPA time (minimum distance) for consistent annotation
    cpa_idx = int(np.argmin(distances))
    cpa_time = times_min[cpa_idx]
    cpa_dcpa = dcpa[cpa_idx]
    cpa_tcpa = tcpa[cpa_idx]

    # -- DCPA panel -- (line with small markers for readability)
    ax_dcpa.plot(times_min, dcpa, color=COLOR_OWN, linewidth=1.2,
                 zorder=4, alpha=0.8)
    ax_dcpa.scatter(times_min[::3], dcpa[::3], s=18, color=COLOR_OWN,
                    zorder=5, edgecolors="white", linewidths=0.3)
    ax_dcpa.set_ylabel("DCPA (NM)", fontsize=13)
    ax_dcpa.set_xlim(times_min[0], times_min[-1])
    ax_dcpa.set_ylim(0, max(dcpa.max() * 1.15, 0.1))
    ax_dcpa.grid(True, alpha=0.25, linestyle="--")
    ax_dcpa.tick_params(labelbottom=False)  # hide x labels, shared with TCPA
    ax_dcpa.set_title("(d) DCPA and TCPA", fontsize=14, fontweight="bold")

    # Mark DCPA at actual CPA moment
    ax_dcpa.scatter([cpa_time], [cpa_dcpa], s=120,
                    color="#E91E63", marker="*", zorder=8, edgecolor="white")
    ax_dcpa.annotate(f"DCPA = {cpa_dcpa:.2f} NM",
                     (cpa_time, cpa_dcpa),
                     textcoords="offset points", xytext=(10, 8),
                     fontsize=11, fontweight="bold", color="#E91E63",
                     bbox=dict(boxstyle="round,pad=0.2", fc="white",
                               ec="#E91E63", alpha=0.9))

    # -- TCPA panel -- (line with small markers for readability)
    ax_tcpa.plot(times_min, tcpa, color=COLOR_TGT, linewidth=1.2,
                 zorder=4, alpha=0.8)
    ax_tcpa.scatter(times_min[::3], tcpa[::3], s=18, color=COLOR_TGT,
                    zorder=5, edgecolors="white", linewidths=0.3)
    ax_tcpa.axhline(0, color="#999", linewidth=0.8, linestyle=":", zorder=3)
    ax_tcpa.set_xlabel("Time (minutes)", fontsize=13)
    ax_tcpa.set_ylabel("TCPA (min)", fontsize=13)
    ax_tcpa.set_xlim(times_min[0], times_min[-1])
    ax_tcpa.grid(True, alpha=0.25, linestyle="--")

    # Mark TCPA at actual CPA moment
    ax_tcpa.scatter([cpa_time], [cpa_tcpa], s=120, color="#E91E63",
                    marker="*", zorder=8, edgecolor="white")
    ax_tcpa.annotate(f"TCPA = {cpa_tcpa:.1f} min",
                     (cpa_time, cpa_tcpa),
                     textcoords="offset points", xytext=(10, 10),
                     fontsize=11, fontweight="bold", color="#E91E63",
                     bbox=dict(boxstyle="round,pad=0.2", fc="white",
                               ec="#E91E63", alpha=0.9))


# ============================================================================
# Build figure
# ============================================================================

def plot_encounter_figure(enc_key, enc_cfg, interp_data, domain_df):
    times_min, distances, rel_bearings_deg, own_info, tgt_info, geo = \
        extract_encounter(interp_data, enc_cfg)

    label = enc_cfg["label"]
    cpa_idx = int(np.argmin(distances))

    print(f"  {label}:")
    print(f"    Own:  {own_info['type']} L={own_info['length']:.0f}m "
          f"SOG={own_info['mean_sog']:.1f} kts COG={own_info['mean_cog']:.0f}\u00b0")
    print(f"    Tgt:  {tgt_info['type']} L={tgt_info['length']:.0f}m "
          f"SOG={tgt_info['mean_sog']:.1f} kts COG={tgt_info['mean_cog']:.0f}\u00b0")
    print(f"    CPA:  {distances[cpa_idx]:.3f} NM at "
          f"t={times_min[cpa_idx]:.1f} min")

    fig = plt.figure(figsize=(20, 11))
    fig.patch.set_facecolor("white")

    # 2x2 grid: top-left=geo, top-right=polar, bottom-left=dist/CR, bottom-right=DCPA/TCPA
    outer = gridspec.GridSpec(2, 2, figure=fig,
                              height_ratios=[1.0, 1.0],
                              width_ratios=[1.1, 1.0],
                              hspace=0.28, wspace=0.25)

    ax_geo   = fig.add_subplot(outer[0, 0], projection=ccrs.PlateCarree())
    ax_polar = fig.add_subplot(outer[0, 1], projection="polar")
    ax_time  = fig.add_subplot(outer[1, 0])

    # DCPA/TCPA stacked in the bottom-right cell
    bot_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 1],
                                                 hspace=0.12)
    ax_dcpa  = fig.add_subplot(bot_right[0])
    ax_tcpa  = fig.add_subplot(bot_right[1], sharex=ax_dcpa)

    draw_panel_geo(ax_geo, geo, times_min, distances,
                   own_info, tgt_info, label)
    draw_panel_polar(ax_polar, times_min, distances, rel_bearings_deg,
                     domain_df, label)
    draw_panel_timeline(ax_time, times_min, distances, rel_bearings_deg,
                        domain_df, label)
    draw_panel_dcpa_tcpa(ax_dcpa, ax_tcpa, times_min, distances, geo)

    # Suptitle with encounter info
    fig.suptitle(label, fontsize=18, fontweight="bold", y=1.01)

    # Caption
    caption = (
        f"Own: {own_info['type']} (L={own_info['length']:.0f} m, "
        f"{own_info['mean_sog']:.1f} kts, COG {own_info['mean_cog']:.0f}\u00b0)"
        f"  |  "
        f"Target: {tgt_info['type']} (L={tgt_info['length']:.0f} m, "
        f"{tgt_info['mean_sog']:.1f} kts, COG {tgt_info['mean_cog']:.0f}\u00b0)"
        f"  |  {enc_cfg['colregs']}"
    )
    fig.text(0.5, -0.01, caption, ha="center", fontsize=12,
             color="#555", style="italic")

    save_path = FIGURE_DIR / enc_cfg["fig_name"]
    fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"    Saved: {save_path}")
    plt.close(fig)


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Step 06 v2: Case Study Figures")
    print("=" * 70)

    domain_df = pd.read_csv(DOMAIN_CSV)
    print(f"Domain: {len(domain_df)} sectors")

    with open(INTERP_PKL, "rb") as f:
        interp_data = pickle.load(f)
    print(f"Ships: {len(interp_data)}")

    for enc_key, enc_cfg in ENCOUNTERS.items():
        print(f"\n{'\u2500'*60}")
        try:
            plot_encounter_figure(enc_key, enc_cfg, interp_data, domain_df)
        except Exception as e:
            import traceback
            print(f"  ERROR: {e}")
            traceback.print_exc()

    print("\nDone.")
