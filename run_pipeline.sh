#!/bin/bash
# Run the full pipeline: Step 01 -> Step 02
# Usage: bash run_pipeline.sh

set -e
cd /home/jiujiu/ship_domain/ship_domain_final_version
PYTHON=/home/jiujiu/ship_domain/ship_domain_venv/bin/python3

echo "=========================================="
echo "Starting pipeline at $(date)"
echo "=========================================="

echo ""
echo "[Step 01] Extract + Filter + Interpolate"
echo "=========================================="
$PYTHON 01_extract_and_interpolate.py 2>&1 | tee step01.log

echo ""
echo "[Step 02] Compute CSSD"
echo "=========================================="
$PYTHON 02_compute_cssd.py 2>&1 | tee step02.log

echo ""
echo "[Step 03] Filter and Visualize CSSD"
echo "=========================================="
$PYTHON 03_categorize_cssd.py 2>&1 | tee step03.log

echo ""
echo "=========================================="
echo "Pipeline finished at $(date)"
echo "=========================================="
