#!/usr/bin/env python3
"""
Batch runner: apply unified font style and re-generate all figures
into styled_figures/.
"""

import sys, os, shutil, importlib, traceback
from pathlib import Path

# ── 0. project root ──────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

STYLED_DIR = ROOT / "styled_figures"
STYLED_DIR.mkdir(exist_ok=True)

# ── 1. Force font style BEFORE any script can touch rcParams ─────
import matplotlib as mpl
import matplotlib.pyplot as plt

FONT_KEYS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
}

def _lock_fonts():
    """Apply our font and prevent scripts from overriding it."""
    for k, v in FONT_KEYS.items():
        mpl.rcParams[k] = v

_lock_fonts()

# Monkey-patch rcParams so font keys cannot be overridden by scripts
_orig_setitem = mpl.RcParams.__setitem__

def _guarded_setitem(self, key, val):
    if key in FONT_KEYS:
        return  # silently ignore any attempt to change font
    _orig_setitem(self, key, val)

mpl.RcParams.__setitem__ = _guarded_setitem

# Also patch rcParams.update
_orig_update = mpl.RcParams.update

def _guarded_update(self, *args, **kwargs):
    # Convert to dict, remove font keys, then update
    if args:
        d = dict(args[0])
    else:
        d = {}
    d.update(kwargs)
    for k in list(d):
        if k in FONT_KEYS:
            del d[k]
    if d:
        _orig_update(self, d)

mpl.RcParams.update = _guarded_update

# ── 2. Monkey-patch savefig to copy outputs to styled_figures/ ───
_orig_savefig = mpl.figure.Figure.savefig

def _styled_savefig(self, fname, *args, **kwargs):
    # Call original savefig
    _orig_savefig(self, fname, *args, **kwargs)
    # Copy the saved file into styled_figures/
    try:
        src = Path(str(fname))
        if src.exists() and src.suffix.lower() in ('.png', '.jpg', '.jpeg', '.pdf', '.svg'):
            dst = STYLED_DIR / src.name
            # Avoid name collisions by prefixing with parent dir
            if dst.exists():
                prefix = src.parent.name if src.parent != ROOT else ""
                if prefix:
                    dst = STYLED_DIR / f"{prefix}_{src.name}"
            shutil.copy2(src, dst)
    except Exception:
        pass  # don't crash on copy failure

mpl.figure.Figure.savefig = _styled_savefig

# ── 3. Also patch plt.savefig (module-level shortcut) ────────────
_orig_plt_savefig = plt.savefig

def _styled_plt_savefig(fname, *args, **kwargs):
    _orig_plt_savefig(fname, *args, **kwargs)
    try:
        src = Path(str(fname))
        if src.exists() and src.suffix.lower() in ('.png', '.jpg', '.jpeg', '.pdf', '.svg'):
            dst = STYLED_DIR / src.name
            if dst.exists():
                prefix = src.parent.name if src.parent != ROOT else ""
                if prefix:
                    dst = STYLED_DIR / f"{prefix}_{src.name}"
            shutil.copy2(src, dst)
    except Exception:
        pass

plt.savefig = _styled_plt_savefig

# ── 4. Force non-interactive backend ─────────────────────────────
mpl.use("Agg")
plt.switch_backend("Agg")

# ── 5. Script list (viz scripts first, then numbered pipelines) ──
SCRIPTS = [
    # Pure visualization / concept figures
    "viz_ssd_geometry.py",
    "viz_ssd_concept.py",
    "viz_ssd_cssd_definition.py",
    "viz_bearing_sector.py",
    "viz_time_alignment.py",
    "viz_interpolation_demo.py",
    "viz_methodology.py",
    "viz_cssd_pipeline.py",
    "viz_risk_area_schematic.py",
    "viz_desired_derivation.py",
    "viz_background_domain_explanation.py",
    "viz_background_concepts.py",
    "viz_cssd_figures.py",
    "viz_cssd_spatial.py",
    "viz_chapter3_eda.py",
    "viz_cr_from_domain.py",
    "viz_persector_analysis.py",
    # Pipeline / analysis scripts with figures
    "visualize_cssd_pipeline.py",
    "analyze_encounter_duration.py",
    "03_filter_and_visualize_cssd.py",
    "03_categorize_cssd.py",
    "04_alpha_domain.py",
    "04_alpha_domain_notebook.py",
    "05_results_viz.py",
    "05_cross_group_analysis.py",
    "05_case_study.py",
    "06_case_study.py",
    "06_case_study_v2.py",
]

# ── 6. Run each script ───────────────────────────────────────────
results = {"ok": [], "fail": []}

for script_name in SCRIPTS:
    script_path = ROOT / script_name
    if not script_path.exists():
        print(f"  SKIP (not found): {script_name}")
        continue

    print(f"\n{'='*60}")
    print(f"  Running: {script_name}")
    print(f"{'='*60}")

    # Re-apply font lock before each script
    # (need to temporarily unlock to set, then re-lock)
    mpl.RcParams.__setitem__ = _orig_setitem
    _lock_fonts()
    mpl.RcParams.__setitem__ = _guarded_setitem

    try:
        # Close any leftover figures
        plt.close("all")

        # Read and exec the script in a clean namespace
        code = script_path.read_text(encoding="utf-8")
        ns = {
            "__name__": "__main__",
            "__file__": str(script_path),
        }
        exec(compile(code, str(script_path), "exec"), ns)
        plt.close("all")

        results["ok"].append(script_name)
        print(f"  OK: {script_name}")

    except Exception as e:
        results["fail"].append((script_name, str(e)))
        print(f"  FAIL: {script_name}")
        traceback.print_exc()
        plt.close("all")

# ── 7. Summary ────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  SUMMARY")
print(f"{'='*60}")
print(f"  Success: {len(results['ok'])}")
print(f"  Failed:  {len(results['fail'])}")
if results["fail"]:
    print("\n  Failed scripts:")
    for name, err in results["fail"]:
        print(f"    - {name}: {err}")

# Count output files
styled_files = list(STYLED_DIR.glob("*.png")) + list(STYLED_DIR.glob("*.pdf"))
print(f"\n  Total figures in styled_figures/: {len(styled_files)}")
print(f"  Output directory: {STYLED_DIR}")
