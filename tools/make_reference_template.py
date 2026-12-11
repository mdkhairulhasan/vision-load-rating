#!/usr/bin/env python3
"""Write an empty reference.csv for a run, to fill from the run sheet.

Test A columns: stack_mm (stack height at each state) and temp_C.
Test B columns: gauge_mm (dial gauge) or gap_mm (caliper gap), crosshead_mm, load_N, temp_C.
Both tests: first_DSLR and first_IPHONE, the first file name (or just its number) of every
state, copied from the run sheet; 04_index_frames.py then groups the photos exactly by the log.
Leave unused columns empty. ref_mm can be typed directly instead (displacement from the
cycle's zero, downward positive).

Example:
    python tools/make_reference_template.py A-2-250
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import pandas as pd

from vdm.config import load_config
from vdm.validation import run_info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id")
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default="data/runs")
    a = ap.parse_args()
    cfg = load_config(a.config)
    g = cfg["grouping"]
    info = run_info(a.run_id, cfg)
    test = info["test"] or "A"
    cols = ["stack_mm", "temp_C"] if test == "A" else ["gauge_mm", "gap_mm", "crosshead_mm", "load_N", "temp_C"]
    cols += ["first_DSLR", "first_IPHONE"]
    cycles = g.get("pilot_cycles", g["cycles"]) if info["pilot"] else g["cycles"]
    rows = [{"cycle": c, "state": s, "nominal_mm": g["nominal_mm"][s], **{k: "" for k in cols}}
            for c in range(1, cycles + 1) for s in range(g["states_per_cycle"])]
    out = Path(a.data) / a.run_id / "reference.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
