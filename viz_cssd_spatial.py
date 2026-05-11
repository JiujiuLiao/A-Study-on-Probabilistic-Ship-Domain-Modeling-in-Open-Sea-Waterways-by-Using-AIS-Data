"""
Generate CSSD spatial distribution map for Section 4.
Two panels:
  (a) All CSSD: coastal (grey) vs open sea (blue)
  (b) Open-sea CSSD only (blue scatter)

Output: paper/img/cssd_spatial_distribution.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import contextily as ctx
from pathlib import Path
from matplotlib.lines import Line2D

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "dejavuserif"

IMG_DIR = Path("paper/img")


def draw_cssd_spatial():
    # Load data — per-sector CSSD with land distance
    df_all = pd.read_parquet("output/cssd_persector_with_land.parquet",
                             columns=["own_lat", "own_lon", "dist_land_nm"])
    df_open = pd.read_parquet("output/cssd_ps_open_sea.parquet",
                              columns=["own_lat", "own_lon", "own_ship_type"])

    n_all = len(df_all)
    n_open = len(df_open)
    n_coastal = n_all - n_open

    # Separate coastal vs open sea
    mask_open = df_all["dist_land_nm"] >= 5.0
    coastal = df_all[~mask_open]
    open_sea = df_all[mask_open]

    lon_min, lon_max = 4.5, 14.5
    lat_min, lat_max = 53.3, 60.8

    fig, ax = plt.subplots(figsize=(8, 8), dpi=300)

    ax.scatter(coastal["own_lon"].values, coastal["own_lat"].values,
               s=0.15, c="#AAAAAA", alpha=0.10, rasterized=True, zorder=2)
    ax.scatter(open_sea["own_lon"].values, open_sea["own_lat"].values,
               s=0.3, c="royalblue", alpha=0.15, rasterized=True, zorder=3)
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_aspect(1.0 / np.cos(np.radians(57)))
    ctx.add_basemap(ax, crs="EPSG:4326",
                    source=ctx.providers.OpenStreetMap.Mapnik, zoom=8)
    ax.set_title(f"Spatial distribution of CSSD records ($n$ = {n_all:,})",
                 fontsize=11, fontweight="bold", pad=8)
    ax.set_axis_off()

    legend1 = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="royalblue",
               markersize=8, label=f"Open sea ($d_{{\\mathrm{{land}}}} \\geq 5$ NM): {n_open:,}"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#AAAAAA",
               markersize=8, label=f"Coastal ($d_{{\\mathrm{{land}}}} < 5$ NM): {n_coastal:,}"),
    ]
    ax.legend(handles=legend1, loc="lower right", fontsize=9,
              framealpha=0.95, edgecolor="#666", fancybox=False)

    plt.tight_layout()
    fig.savefig(IMG_DIR / "cssd_spatial_distribution.png", dpi=300,
                bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig)
    print(f"Saved: {IMG_DIR / 'cssd_spatial_distribution.png'}")


if __name__ == "__main__":
    draw_cssd_spatial()
