#!/usr/bin/env python3
"""Convert cssd_ps_open_sea.parquet to CSV format."""

import pandas as pd
from pathlib import Path

# Input and output paths
input_file = Path("output/cssd_ps_open_sea.parquet")
output_file = Path("output/cssd_ps_open_sea.csv")

print(f"Loading {input_file}...")
df = pd.read_parquet(input_file)

print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

print(f"\nConverting to CSV...")
df.to_csv(output_file, index=False)

print(f"✓ Saved to {output_file}")
print(f"  File size: {output_file.stat().st_size / 1024 / 1024:.1f} MB")
