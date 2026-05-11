"""
Centralized configuration for the Probabilistic Ship Domain pipeline.
All parameters are defined here so they can be adjusted in one place.
"""
from pathlib import Path

# ==============================================================================
# Data paths
# ==============================================================================
PROJECT_ROOT = Path("/home/jiujiu/ship_domain")
DATA_ROOT = PROJECT_ROOT / "data"

DYNAMIC_DATA_DIR = DATA_ROOT / "decoded_data" / "decoded_dynamic_data"
STATIC_DATA_DIR  = DATA_ROOT / "decoded_data" / "decoded_static_data"

# Output directories
OUTPUT_ROOT = PROJECT_ROOT / "ship_domain_final_version" / "output"
CSSD_OUTPUT_DIR = OUTPUT_ROOT / "cssd_data"
FIGURES_DIR     = OUTPUT_ROOT / "figures"

# Data files (10 days: 2021-07-10 to 2021-07-19)
DATA_DATES = [f"2021_07_{d:02d}" for d in range(10, 20)]

DYNAMIC_DATA_FILES = [DYNAMIC_DATA_DIR / f"{d}.csv" for d in DATA_DATES]
STATIC_DATA_FILES  = [STATIC_DATA_DIR  / f"{d}.csv" for d in DATA_DATES]

# ==============================================================================
# Bounding box (full study area)
# ==============================================================================
BOUNDING_BOX = {
    "LATMIN": 51.85,
    "LATMAX": 60.49,
    "LONMIN": 4.85,
    "LONMAX": 14.3,
}

# ==============================================================================
# AIS message preprocessing
# ==============================================================================
MIN_SPEED_KNOTS = 5.0       # Minimum SOG to keep (filters anchored/moored ships)
MAX_SPEED_KNOTS = 102.3     # AIS "not available" sentinel value to exclude

# ==============================================================================
# Trajectory extraction & filtering
# ==============================================================================
TREX_NJOBS = 6              # Parallel jobs for trajectory extraction
MIN_TRACK_POINTS = 50       # Minimum observations per track
MIN_CONVEX_HULL_AREA = 3e4  # Minimum convex hull area (m^2) for track quality
MIN_LAT_LON_SPAN = 0.05     # If span > this, skip convex hull check (degrees)
MIN_SHIP_LENGTH_M = 5.0     # Minimum ship length (m); ships with length <= this are excluded

# ==============================================================================
# Interpolation
# ==============================================================================
INTERPOLATION_MODE = "linear"
INTERPOLATION_INTERVAL_S = 30   # seconds (paper uses 30s)

# ==============================================================================
# CSSD computation
# ==============================================================================
QUERY_RADIUS_NM = 2.5          # KD-tree pre-filter radius (slightly larger)
STRICT_DISTANCE_NM = 2.0       # Final strict distance threshold = l(theta)
MAX_INTERP_GAP_S = 600         # Max gap (s) to trust interpolated target position
NUM_SECTORS = 24               # 360 / 24 = 15 degrees per sector
SECTOR_ANGLE_DEG = 360.0 / NUM_SECTORS

# Performance tuning
BUCKET_SECONDS = 300           # Time-bucket size for KD-tree caching (5 min)
FLUSH_EVERY_N_BUCKETS = 50     # Flush aggregator every N buckets
MAX_WORKERS = 7                # Thread pool size
CSSD_WINDOW_S = 3600           # CSSD aggregation window (seconds), 1 hour
SEARCH_AGENT_TIME_DELTA = 15   # Time window (minutes) for neighborhood search

# ==============================================================================
# Open sea regions for domain modeling
# (CSSD is computed globally, then filtered to these regions)
# ==============================================================================
OPEN_SEA_REGIONS = {
    "region_1_baltic": {
        "lon_min": 12.5,  "lon_max": 14.3,
        "lat_min": 54.0,  "lat_max": 56.0,
        "description": "Southern Baltic Sea"
    },
    "region_2_inner_danish": {
        "lon_min": 10.3,  "lon_max": 12.5,
        "lat_min": 54.0,  "lat_max": 58.0,
        "description": "Danish inner waters (Belt Sea + Kattegat merged)"
    },
    "region_3_skagerrak": {
        "lon_min": 7.0,   "lon_max": 11.18,
        "lat_min": 57.0,  "lat_max": 58.69,
        "description": "Skagerrak (extended south and west)"
    },
    "region_4_north_sea": {
        "lon_min": 4.85,  "lon_max": 10.3,
        "lat_min": 54.5,  "lat_max": 57.0,
        "description": "Eastern North Sea (extended east, raised lat_min)"
    },
}
