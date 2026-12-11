#!/usr/bin/env python3
"""Run steps 04 (index), 05 (track) and 06 (analyze) for every camera folder of one run.

Calibration files are picked by name: results/calib/DSLR<lens>_<standoff>m.json for the
DSLR folder and results/calib/IPHONE5X_<standoff>m.json for the IPHONE folder
(override with --calib-dslr / --calib-iphone).

Example:
    python tools/process_run.py A-2-250
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import subprocess

from vdm.validation import run_info
from vdm.config import load_config


def sh(*cmd):
    print("\n$", " ".join(map(str, cmd)))
    r = subprocess.run([sys.executable, *map(str, cmd)])
    if r.returncode:
        raise SystemExit(r.returncode)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id")
    ap.add_argument("--data", default="data/runs")
    ap.add_argument("--calib-dir", default="results/calib")
    ap.add_argument("--calib-dslr", default=None)
    ap.add_argument("--calib-iphone", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--config", default=None)
    ap.add_argument("--reindex", action="store_true", help="explicitly overwrite manually edited frames.csv")
    ap.add_argument("--index-only", action="store_true", help="stop after indexing for manual review")
    ap.add_argument("--gauge-sign", type=float, choices=[-1,1], default=1)
    a = ap.parse_args()
    info = run_info(a.run_id, load_config(a.config))
    d = f"{info['standoff_m']:g}"
    extra = ["--config", a.config] if a.config else []
    cams = [p for p in (Path(a.data) / a.run_id).iterdir() if p.is_dir() and p.name.upper() in ("DSLR", "IPHONE")]
    if not cams:
        raise SystemExit(f"No camera folders in {Path(a.data) / a.run_id}")
    for cam in sorted(cams):
        name = cam.name.upper()
        if "IPHONE" in name or "PHONE" in name:
            calib = a.calib_iphone or Path(a.calib_dir) / f"IPHONE5X_{d}m.json"
        else:
            calib = a.calib_dslr or Path(a.calib_dir) / f"DSLR{info['lens_mm']}_{d}m.json"
        res = Path("results/runs") / a.run_id / cam.name
        reference = Path(a.data) / a.run_id / "reference.csv"
        if not (res / "frames.csv").exists() or a.reindex:
            sh(ROOT / "scripts/04_index_frames.py", cam, "--reference", reference, *(["--overwrite"] if a.reindex else []), *extra)
        else:
            print(f"Reusing {res/'frames.csv'}; use --reindex to replace")
        if a.index_only:
            continue
        if not Path(calib).exists():
            raise SystemExit(f"Calibration {calib} not found (run 02_calibrate.py first or pass --calib-...)")
        sh(ROOT / "scripts/05_track.py", res / "frames.csv", "--calib", calib, "--jobs", a.jobs, *extra)
        sh(ROOT / "scripts/06_analyze_run.py", res, "--reference", reference, "--gauge-sign", a.gauge_sign, *extra)


if __name__ == "__main__":
    main()
