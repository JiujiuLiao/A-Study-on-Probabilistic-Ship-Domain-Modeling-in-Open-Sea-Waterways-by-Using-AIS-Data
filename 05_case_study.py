#!/usr/bin/env python3
"""
Step 05: Case Studies for Probabilistic Ship Domain.

Case Study 1: Domain violation analysis
  - For each CPA event, check if target penetrated the domain at each alpha level
  - Compare violation rates across density / ship type / speed categories

Case Study 2: Comparison with classical ship domains
  - Fujii (1971): elliptical domain
  - Goodwin (1975): three-sector circular domain
  - Our probabilistic alpha-domain

Case Study 3: Real encounter example
  - Pick specific encounters, reconstruct timeline from interpolated data
  - Show target trajectory relative to own ship + domain boundaries

Outputs:
  - output/figures/05_*.png

Usage:
  python 05_case_study.py
"""
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from pathlib import Path

from config import (
    OUTPUT_ROOT, CSSD_OUTPUT_DIR, FIGURES_DIR,
    NUM_SECTORS, SECTOR_ANGLE_DEG, INTERPOLATION_INTERVAL_S,
)

ALPHA_LEVELS = [0.50, 0.75, 0.90, 0.95]
ALPHA_COLORS = {0.50: "#2196F3", 0.75: "#4CAF50", 0.90: "#FF9800", 0.95: "#F44336"}
DOMAIN_PARAMS_DIR = OUTPUT_ROOT / "domain_params"
SECTOR_CENTERS_DEG = np.array(
    [s * SECTOR_ANGLE_DEG + SECTOR_ANGLE_DEG / 2 for s in range(NUM_SECTORS)]
)
R_EARTH_NM = 3440.065


def load_domain_params(label="overall"):
    """Load domain parameters from CSV."""
    path = DOMAIN_PARAMS_DIR / f"domain_{label}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    domain = {}
    for alpha in ALPHA_LEVELS:
        col = f"R_alpha_{alpha:.2f}"
        if col in df.columns:
            domain[alpha] = df[col].values
    r_min = df["r_min"].values
    return domain, r_min


def smooth_boundary(values, num_points=360):
    """Smooth domain boundary with cubic spline."""
    valid = ~np.isnan(values)
    if valid.sum() < 4:
        return None, None
    angles = SECTOR_CENTERS_DEG[valid]
    vals = values[valid]
    wrapped_a = np.concatenate([angles - 360, angles, angles + 360])
    wrapped_v = np.concatenate([vals, vals, vals])
    cs = CubicSpline(wrapped_a, wrapped_v)
    fine_a = np.linspace(0, 360, num_points, endpoint=False)
    fine_v = np.maximum(cs(fine_a), 0)
    return fine_a, fine_v


def domain_radius_at_bearing(domain_alpha, bearing_deg):
    """Interpolate domain radius at a specific relative bearing."""
    fine_a, fine_v = smooth_boundary(domain_alpha)
    if fine_a is None:
        return np.nan
    bearing_deg = bearing_deg % 360
    idx = np.searchsorted(fine_a, bearing_deg)
    if idx >= len(fine_a):
        idx = 0
    return fine_v[idx]


# ==============================================================================
# Case Study 1: Domain Violation Analysis
# ==============================================================================

def case_study_1(cpa_df, cssd_cat_df):
    """Analyze domain violation rates for CPA events."""
    print("=" * 60)
    print("Case Study 1: Domain Violation Analysis")
    print("=" * 60)

    # Load domain params for each density category
    domains = {}
    for label in ["overall", "density_low", "density_medium", "density_high"]:
        result = load_domain_params(label)
        if result:
            domains[label] = result

    if "overall" not in domains:
        print("ERROR: No domain parameters found.")
        return

    # Enrich CPA data with sector assignment
    cpa = cpa_df.copy()
    if "sector_id" not in cpa.columns:
        if "relative_bearing" in cpa.columns:
            cpa["sector_id"] = (cpa["relative_bearing"] // SECTOR_ANGLE_DEG).astype(int)
        else:
            print("CPA data missing bearing info, skipping.")
            return

    # Check violation against overall domain
    overall_domain, _ = domains["overall"]

    print(f"\nCPA events: {len(cpa):,}")
    print(f"\n--- Violation rates (overall domain) ---")
    print(f"{'Alpha':>8s}  {'Domain R (mean)':>15s}  {'Violations':>11s}  {'Rate':>7s}  {'Expected':>9s}")
    print("-" * 60)

    violation_data = {}
    for alpha in ALPHA_LEVELS:
        d_alpha = overall_domain[alpha]
        violations = 0
        checked = 0
        for _, row in cpa.iterrows():
            s = int(row["sector_id"]) if not np.isnan(row.get("sector_id", np.nan)) else -1
            if s < 0 or s >= NUM_SECTORS or np.isnan(d_alpha[s]):
                continue
            checked += 1
            if row["distance"] < d_alpha[s]:
                violations += 1

        rate = violations / max(1, checked)
        mean_r = np.nanmean(d_alpha)
        violation_data[alpha] = rate
        print(f"  {alpha:.2f}    {mean_r:>13.3f} NM   {violations:>9,}   {rate:>6.1%}   {alpha:>7.0%}")

    # --- Violation rates by density category ---
    if "density_category" in cssd_cat_df.columns:
        # Map MMSI to density category (use the most common category per ship)
        mmsi_density = cssd_cat_df.groupby("own_mmsi")["density_category"].agg(
            lambda x: x.value_counts().index[0]
        )
        cpa["density_category"] = cpa["own_mmsi"].map(mmsi_density).fillna("unknown")

        print(f"\n--- Violation rate (α=0.95) by density ---")
        d_095 = overall_domain[0.95]
        for cat in ["low", "medium", "high"]:
            sub = cpa[cpa["density_category"] == cat]
            if len(sub) < 100:
                continue
            violations = 0
            checked = 0
            for _, row in sub.iterrows():
                s = int(row["sector_id"]) if not np.isnan(row.get("sector_id", np.nan)) else -1
                if s < 0 or s >= NUM_SECTORS or np.isnan(d_095[s]):
                    continue
                checked += 1
                if row["distance"] < d_095[s]:
                    violations += 1
            rate = violations / max(1, checked)
            print(f"  {cat:>8s}: {violations:>5,} / {checked:>6,} = {rate:.1%}")

    # --- Plot: Violation rate vs alpha ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    alphas = sorted(violation_data.keys())
    rates = [violation_data[a] for a in alphas]
    ax.plot(alphas, rates, "o-", color="steelblue", linewidth=2, markersize=8,
            label="Observed violation rate")
    ax.plot(alphas, alphas, "--", color="gray", linewidth=1.5, label="Theoretical (rate = α)")
    ax.set_xlabel("Alpha level (α)", fontsize=12)
    ax.set_ylabel("Violation rate", fontsize=12)
    ax.set_title("Domain Violation Rate vs Alpha Level", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_xlim(0.4, 1.0)
    ax.set_ylim(0, 1.05)

    # Distance distribution with domain boundaries
    ax = axes[1]
    ax.hist(cpa["distance"], bins=80, color="steelblue", alpha=0.6,
            edgecolor="white", density=True, label="CPA distances")
    for alpha in ALPHA_LEVELS:
        mean_r = np.nanmean(overall_domain[alpha])
        ax.axvline(mean_r, color=ALPHA_COLORS[alpha], linewidth=2, linestyle="--",
                   label=f"α={alpha:.2f} (mean R={mean_r:.2f})")
    ax.set_xlabel("CPA Distance (NM)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("CPA Distance Distribution vs Domain Boundaries", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_cs1_violation_analysis.png", dpi=150)
    plt.close(fig)
    print(f"\n  Saved: 05_cs1_violation_analysis.png")


# ==============================================================================
# Case Study 2: Comparison with Classical Domains
# ==============================================================================

def fujii_domain(ship_length_m=200):
    """
    Fujii (1971) elliptical domain.
    Semi-major axis (fore-aft): ~8L, semi-minor axis (beam): ~3.2L
    Asymmetric: longer ahead than astern.
    """
    L = ship_length_m
    # Convert to NM
    ahead = 6.0 * L / 1852.0    # 6L ahead
    astern = 2.0 * L / 1852.0   # 2L astern
    port = 1.6 * L / 1852.0     # 1.6L to port
    starboard = 3.2 * L / 1852.0  # 3.2L to starboard

    angles_deg = np.linspace(0, 360, 360, endpoint=False)
    radii = np.zeros_like(angles_deg)
    for i, a in enumerate(angles_deg):
        a_rad = np.radians(a)
        # Parametric ellipse per quadrant
        if 0 <= a < 90:
            # Bow-starboard
            rx, ry = starboard, ahead
        elif 90 <= a < 180:
            # Stern-starboard
            rx, ry = starboard, astern
        elif 180 <= a < 270:
            # Stern-port
            rx, ry = port, astern
        else:
            # Bow-port
            rx, ry = port, ahead

        cos_a = np.cos(a_rad)
        sin_a = np.sin(a_rad)
        # Ellipse: r = rx * ry / sqrt((ry*sin)^2 + (rx*cos)^2)
        denom = np.sqrt((ry * sin_a) ** 2 + (rx * cos_a) ** 2)
        radii[i] = (rx * ry) / max(denom, 1e-10)

    return angles_deg, radii


def goodwin_domain():
    """
    Goodwin (1975) three-sector domain.
    Sector 1 (starboard, 0-112.5°): 0.85 NM
    Sector 2 (stern, 112.5-247.5°): 0.45 NM
    Sector 3 (port, 247.5-360°): 0.70 NM
    """
    angles_deg = np.linspace(0, 360, 360, endpoint=False)
    radii = np.zeros_like(angles_deg)
    for i, a in enumerate(angles_deg):
        if a < 112.5:
            radii[i] = 0.85
        elif a < 247.5:
            radii[i] = 0.45
        else:
            radii[i] = 0.70
    return angles_deg, radii


def case_study_2():
    """Compare probabilistic domain with Fujii and Goodwin domains."""
    print("\n" + "=" * 60)
    print("Case Study 2: Comparison with Classical Domains")
    print("=" * 60)

    result = load_domain_params("overall")
    if result is None:
        print("ERROR: No domain parameters found.")
        return
    our_domain, r_min = result

    # Classical domains
    fujii_a, fujii_r = fujii_domain(ship_length_m=200)
    goodwin_a, goodwin_r = goodwin_domain()

    # --- Plot: Polar comparison ---
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(10, 10))

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    # Fujii
    ax.plot(np.radians(fujii_a), fujii_r, color="purple", linewidth=2,
            linestyle="-.", label=f"Fujii (1971), L=200m", alpha=0.8)

    # Goodwin
    ax.plot(np.radians(goodwin_a), goodwin_r, color="brown", linewidth=2,
            linestyle=":", label="Goodwin (1975)", alpha=0.8)

    # Our domain at different alpha levels
    for alpha in [0.50, 0.75, 0.95]:
        fine_a, fine_v = smooth_boundary(our_domain[alpha])
        if fine_a is not None:
            theta = np.radians(fine_a)
            theta_c = np.append(theta, theta[0])
            r_c = np.append(fine_v, fine_v[0])
            ax.plot(theta_c, r_c, color=ALPHA_COLORS[alpha], linewidth=2.5,
                    label=f"Our domain (α={alpha:.2f})")

    # r_min
    fine_a, fine_v = smooth_boundary(r_min)
    if fine_a is not None:
        theta_c = np.append(np.radians(fine_a), np.radians(fine_a[0]))
        r_c = np.append(fine_v, fine_v[0])
        ax.plot(theta_c, r_c, color="black", linewidth=1.5, linestyle="--",
                label="r_min (5th pctl)", alpha=0.7)

    ax.plot(0, 0, "r*", markersize=14, zorder=10)
    ax.set_title("Comparison: Probabilistic vs Classical Ship Domains",
                 fontsize=13, pad=25)
    ax.legend(loc="upper right", bbox_to_anchor=(1.45, 1.1), fontsize=10)
    ax.set_rlabel_position(45)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_cs2_domain_comparison.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print("  Saved: 05_cs2_domain_comparison.png")

    # --- Plot: Cartesian comparison (easier to read) ---
    fig, ax = plt.subplots(figsize=(10, 10))

    # Fujii
    fx = fujii_r * np.sin(np.radians(fujii_a))
    fy = fujii_r * np.cos(np.radians(fujii_a))
    ax.plot(fx, fy, color="purple", linewidth=2, linestyle="-.",
            label="Fujii (1971), L=200m", alpha=0.8)

    # Goodwin
    gx = goodwin_r * np.sin(np.radians(goodwin_a))
    gy = goodwin_r * np.cos(np.radians(goodwin_a))
    ax.plot(gx, gy, color="brown", linewidth=2, linestyle=":",
            label="Goodwin (1975)", alpha=0.8)

    # Our domains
    for alpha in [0.50, 0.75, 0.95]:
        fine_a, fine_v = smooth_boundary(our_domain[alpha])
        if fine_a is None:
            continue
        ox = fine_v * np.sin(np.radians(fine_a))
        oy = fine_v * np.cos(np.radians(fine_a))
        ox = np.append(ox, ox[0])
        oy = np.append(oy, oy[0])
        ax.plot(ox, oy, color=ALPHA_COLORS[alpha], linewidth=2.5,
                label=f"Our domain (α={alpha:.2f})")

    ax.scatter(0, 0, marker="*", s=200, c="red", zorder=5, label="Own ship")
    for radius in [0.5, 1.0, 1.5, 2.0]:
        circle = plt.Circle((0, 0), radius, fill=False, linestyle="--",
                             color="gray", alpha=0.2, linewidth=0.8)
        ax.add_patch(circle)
    ax.axhline(0, color="gray", alpha=0.2, linewidth=0.5)
    ax.axvline(0, color="gray", alpha=0.2, linewidth=0.5)

    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    ax.set_xlabel("Starboard (+) / Port (-) (NM)", fontsize=12)
    ax.set_ylabel("Bow (+) / Stern (-) (NM)", fontsize=12)
    ax.set_title("Ship Domain Comparison (Cartesian view)", fontsize=13)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_cs2_domain_comparison_cartesian.png", dpi=150)
    plt.close(fig)
    print("  Saved: 05_cs2_domain_comparison_cartesian.png")

    # Print comparison table
    print(f"\n--- Domain size comparison (mean radius, NM) ---")
    sectors_key = {"Bow": 0, "Starboard": 6, "Stern": 12, "Port": 18}
    print(f"{'':>15s}  {'Bow':>7s}  {'Stbd':>7s}  {'Stern':>7s}  {'Port':>7s}  {'Mean':>7s}")
    print("-" * 58)

    # Fujii at key angles
    f_vals = [fujii_r[int(SECTOR_CENTERS_DEG[s])] for s in sectors_key.values()]
    print(f"{'Fujii (200m)':>15s}  {f_vals[0]:>7.3f}  {f_vals[1]:>7.3f}  "
          f"{f_vals[2]:>7.3f}  {f_vals[3]:>7.3f}  {np.mean(fujii_r):>7.3f}")

    # Goodwin at key angles
    g_vals = [goodwin_r[int(SECTOR_CENTERS_DEG[s])] for s in sectors_key.values()]
    print(f"{'Goodwin':>15s}  {g_vals[0]:>7.3f}  {g_vals[1]:>7.3f}  "
          f"{g_vals[2]:>7.3f}  {g_vals[3]:>7.3f}  {np.mean(goodwin_r):>7.3f}")

    for alpha in [0.50, 0.75, 0.95]:
        vals = [our_domain[alpha][s] for s in sectors_key.values()]
        mean_v = np.nanmean(our_domain[alpha])
        label = f"Ours α={alpha:.2f}"
        v_str = [f"{v:>7.3f}" if not np.isnan(v) else f"{'N/A':>7s}" for v in vals]
        print(f"{label:>15s}  {'  '.join(v_str)}  {mean_v:>7.3f}")


# ==============================================================================
# Case Study 3: Real Encounter Examples
# ==============================================================================

def case_study_3(cpa_df, interpolated_ships):
    """Visualize real encounter examples with domain overlay."""
    print("\n" + "=" * 60)
    print("Case Study 3: Real Encounter Examples")
    print("=" * 60)

    result = load_domain_params("overall")
    if result is None:
        print("ERROR: No domain parameters found.")
        return
    our_domain, _ = result

    # Build position lookup
    interval = INTERPOLATION_INTERVAL_S
    ship_positions = {}  # mmsi -> {timestamp: (lat, lon, cog, sog)}
    for mmsi, tracks in interpolated_ships.items():
        positions = {}
        for tr in tracks:
            for t, lat, lon, sog, cog in zip(
                tr["timestamp"], tr["lat"], tr["lon"], tr["SOG"], tr["COG"]
            ):
                at = (int(t) // interval) * interval
                positions[at] = (float(lat), float(lon), float(cog), float(sog))
        ship_positions[int(mmsi)] = positions

    # Select interesting encounters: find CPAs with distance close to domain boundary
    cpa = cpa_df.copy()
    if "sector_id" not in cpa.columns and "relative_bearing" in cpa.columns:
        cpa["sector_id"] = (cpa["relative_bearing"] // SECTOR_ANGLE_DEG).astype(int)

    # Find encounters that penetrate α=0.75 but not α=0.50 (interesting near-miss)
    d_075 = our_domain[0.75]
    d_050 = our_domain[0.50]
    candidates = []
    for idx, row in cpa.iterrows():
        s = int(row.get("sector_id", -1))
        if s < 0 or s >= NUM_SECTORS:
            continue
        if np.isnan(d_075[s]) or np.isnan(d_050[s]):
            continue
        d = row["distance"]
        if d_050[s] < d < d_075[s]:
            candidates.append(idx)

    if not candidates:
        print("No suitable encounter candidates found.")
        return

    # Pick 3 diverse encounters
    np.random.seed(42)
    selected = np.random.choice(candidates, size=min(3, len(candidates)), replace=False)
    print(f"  Selected {len(selected)} encounters from {len(candidates)} candidates")

    fig, axes = plt.subplots(1, len(selected), figsize=(8 * len(selected), 8))
    if len(selected) == 1:
        axes = [axes]

    for ax_idx, cpa_idx in enumerate(selected):
        row = cpa.loc[cpa_idx]
        own_mmsi = int(row["own_mmsi"])
        tgt_mmsi = int(row["target_mmsi"])
        cpa_time = int(row["timestamp"])

        own_pos = ship_positions.get(own_mmsi, {})
        tgt_pos = ship_positions.get(tgt_mmsi, {})

        if not own_pos or not tgt_pos:
            continue

        # Find overlapping timestamps near CPA
        window = 1800  # 30 min before/after
        own_ts = sorted([t for t in own_pos if abs(t - cpa_time) <= window])
        tgt_ts = set(tgt_pos.keys())
        common_ts = sorted([t for t in own_ts if t in tgt_ts])

        if len(common_ts) < 3:
            continue

        # Compute relative positions (target relative to own ship)
        rel_x, rel_y, times, dists = [], [], [], []
        for t in common_ts:
            o_lat, o_lon, o_cog, o_sog = own_pos[t]
            t_lat, t_lon, t_cog, t_sog = tgt_pos[t]

            # Distance
            lat1_r, lon1_r = np.radians(o_lat), np.radians(o_lon)
            lat2_r, lon2_r = np.radians(t_lat), np.radians(t_lon)
            dlat, dlon = lat2_r - lat1_r, lon2_r - lon1_r
            a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
            d = 2 * R_EARTH_NM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

            # Bearing
            brg = (np.degrees(np.arctan2(
                np.sin(dlon) * np.cos(lat2_r),
                np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
            )) + 360) % 360
            rel_brg = (brg - o_cog) % 360

            # Convert to Cartesian (starboard=+x, bow=+y)
            rx = d * np.sin(np.radians(rel_brg))
            ry = d * np.cos(np.radians(rel_brg))

            rel_x.append(rx)
            rel_y.append(ry)
            times.append(t)
            dists.append(d)

        ax = axes[ax_idx]

        # Plot domain boundaries
        for alpha in [0.50, 0.75, 0.95]:
            fine_a, fine_v = smooth_boundary(our_domain[alpha])
            if fine_a is None:
                continue
            dx = fine_v * np.sin(np.radians(fine_a))
            dy = fine_v * np.cos(np.radians(fine_a))
            dx = np.append(dx, dx[0])
            dy = np.append(dy, dy[0])
            ax.plot(dx, dy, color=ALPHA_COLORS[alpha], linewidth=2,
                    label=f"α={alpha:.2f}", alpha=0.7)

        # Plot target trajectory
        cpa_local_idx = np.argmin(dists)
        # Color by time: before CPA = one color, after = another
        ax.plot(rel_x, rel_y, "o-", color="navy", markersize=3,
                linewidth=1, alpha=0.5, label="Target track")
        # Mark CPA
        ax.plot(rel_x[cpa_local_idx], rel_y[cpa_local_idx], "D",
                color="red", markersize=10, zorder=5,
                label=f"CPA: {dists[cpa_local_idx]:.3f} NM")
        # Mark start/end with arrows
        if len(rel_x) > 1:
            ax.annotate("", xy=(rel_x[1], rel_y[1]),
                        xytext=(rel_x[0], rel_y[0]),
                        arrowprops=dict(arrowstyle="->", color="navy", lw=1.5))
        ax.plot(rel_x[0], rel_y[0], "s", color="green", markersize=8, label="Start")
        ax.plot(rel_x[-1], rel_y[-1], "^", color="darkred", markersize=8, label="End")

        # Own ship at center
        ax.scatter(0, 0, marker="*", s=300, c="red", zorder=10)

        for radius in [0.5, 1.0, 1.5, 2.0]:
            circle = plt.Circle((0, 0), radius, fill=False, linestyle="--",
                                color="gray", alpha=0.2)
            ax.add_patch(circle)

        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(-2.5, 2.5)
        ax.set_aspect("equal")
        ax.set_xlabel("Starboard / Port (NM)")
        ax.set_ylabel("Bow / Stern (NM)")
        duration = (common_ts[-1] - common_ts[0]) / 60
        ax.set_title(f"Encounter: MMSI {own_mmsi} vs {tgt_mmsi}\n"
                     f"CPA={dists[cpa_local_idx]:.3f} NM, "
                     f"duration={duration:.0f} min",
                     fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.2)

    fig.suptitle("Real Encounter Examples with Domain Boundaries", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_cs3_encounter_examples.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: 05_cs3_encounter_examples.png")

    # --- Distance vs time plot for the first encounter ---
    row = cpa.loc[selected[0]]
    own_mmsi = int(row["own_mmsi"])
    tgt_mmsi = int(row["target_mmsi"])
    cpa_time = int(row["timestamp"])

    own_pos = ship_positions.get(own_mmsi, {})
    tgt_pos = ship_positions.get(tgt_mmsi, {})
    window = 1800
    own_ts = sorted([t for t in own_pos if abs(t - cpa_time) <= window])
    common_ts = sorted([t for t in own_ts if t in tgt_pos])

    if len(common_ts) >= 3:
        times_min = [(t - common_ts[0]) / 60 for t in common_ts]
        dists = []
        for t in common_ts:
            o_lat, o_lon, _, _ = own_pos[t]
            t_lat, t_lon, _, _ = tgt_pos[t]
            lat1_r, lon1_r = np.radians(o_lat), np.radians(o_lon)
            lat2_r, lon2_r = np.radians(t_lat), np.radians(t_lon)
            dlat, dlon = lat2_r - lat1_r, lon2_r - lon1_r
            a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
            d = 2 * R_EARTH_NM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
            dists.append(d)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(times_min, dists, "o-", color="navy", linewidth=2, markersize=4)
        cpa_idx = np.argmin(dists)
        ax.plot(times_min[cpa_idx], dists[cpa_idx], "rD", markersize=12,
                zorder=5, label=f"CPA: {dists[cpa_idx]:.3f} NM")

        # Domain boundaries (use mean radius for reference)
        for alpha in ALPHA_LEVELS:
            mean_r = np.nanmean(our_domain[alpha])
            ax.axhline(mean_r, color=ALPHA_COLORS[alpha], linestyle="--",
                       linewidth=1.5, label=f"α={alpha:.2f} (mean R={mean_r:.2f})")

        ax.set_xlabel("Time (minutes from encounter start)", fontsize=12)
        ax.set_ylabel("Distance (NM)", fontsize=12)
        ax.set_title(f"Encounter Timeline: MMSI {own_mmsi} vs {tgt_mmsi}",
                     fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_ylim(0, max(dists) * 1.1)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "05_cs3_encounter_timeline.png", dpi=150)
        plt.close(fig)
        print(f"  Saved: 05_cs3_encounter_timeline.png")


# ==============================================================================
# Main
# ==============================================================================

def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    cpa_path = CSSD_OUTPUT_DIR / "cpa_all.parquet"
    cssd_cat_path = CSSD_OUTPUT_DIR / "cssd_categorized.parquet"
    interp_path = OUTPUT_ROOT / "interpolated_ships.pkl"

    for p in [cpa_path, cssd_cat_path]:
        if not p.exists():
            print(f"ERROR: {p} not found.")
            sys.exit(1)

    cpa_df = pd.read_parquet(cpa_path)
    cssd_cat_df = pd.read_parquet(cssd_cat_path)
    print(f"Loaded CPA events: {len(cpa_df):,}")
    print(f"Loaded categorized CSSD: {len(cssd_cat_df):,}")

    # Case Study 1: Domain violation analysis
    case_study_1(cpa_df, cssd_cat_df)

    # Case Study 2: Classical domain comparison
    case_study_2()

    # Case Study 3: Real encounters
    if interp_path.exists():
        print("\nLoading interpolated ships for encounter reconstruction...")
        with open(interp_path, "rb") as f:
            interp = pickle.load(f)
        case_study_3(cpa_df, interp)
        del interp
    else:
        print(f"\nSkipping Case Study 3: {interp_path} not found.")

    print(f"\n{'='*60}")
    print("Step 05 complete! All case studies done.")
    print(f"  Figures: {FIGURES_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
