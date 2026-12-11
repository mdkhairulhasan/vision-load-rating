#!/usr/bin/env python3
"""Phase 0: verify the tag-tracking code on synthetic images with exactly known sub-pixel shifts.

Renders the moving tag at the size it will have in the real images, shifts it vertically by
known amounts, runs the same detector, and reports the error floor (bias and scatter, px)
and the scale error of the tag edge.

Examples:
    python scripts/01_synthetic_check.py --setup IPHONE5X --standoff 4
    python scripts/01_synthetic_check.py --edge-px 139 1163 --noise 2 --blur 0.7
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vdm.config import load_config, nominal_mm_per_px
from vdm.synth import render_tag_shift
from vdm.tags import TagDetector, observe


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--edge-px", type=float, nargs="*", help="tag edge size(s) in pixels")
    ap.add_argument("--setup", nargs="*", default=None, help="camera setup(s) from config, e.g. DSLR250 IPHONE5X")
    ap.add_argument("--standoff", type=float, nargs="*", default=[2, 3, 4])
    ap.add_argument("--shifts", type=float, nargs="*", default=[0.05, 0.1, 0.2, 0.5, 1, 2, 5])
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--noise", type=float, default=2.0, help="gray-level noise sigma (0-255)")
    ap.add_argument("--blur", type=float, default=0.7, help="Gaussian blur sigma in px (lens/sensor)")
    ap.add_argument("--max-edge", type=float, default=600, help="cap very large tags to keep it fast")
    ap.add_argument("--out", default="results/synthetic")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    det = TagDetector.from_config(cfg)
    rng = np.random.default_rng(a.seed)
    edge_mm = cfg["tags"]["print_edge_mm"]

    cases = []
    if a.edge_px:
        cases += [(f"{e:g}px", e) for e in a.edge_px]
    for s in (a.setup or []):
        for d in a.standoff:
            e = edge_mm / nominal_mm_per_px(cfg, s, d)
            cases.append((f"{s}@{d:g}m", e))
    if not cases:
        cases = [(f"{s}@{d:g}m", edge_mm / nominal_mm_per_px(cfg, s, d))
                 for s in cfg["cameras"] for d in (2, 4)]

    rows = []
    for label, edge in cases:
        e_use = min(edge, a.max_edge)
        size = int(e_use * 1.6 + 40)
        for sh in a.shifts:
            for k in range(a.repeats):
                c0 = np.array([size / 2, size / 2 - 3]) + rng.uniform(-0.5, 0.5, 2)
                im0, t0, te = render_tag_shift(e_use, c0, (size, size + 12), rng=rng,
                                               blur_sigma=a.blur, noise_sigma=a.noise)
                im1, t1, _ = render_tag_shift(e_use, c0 + [0, sh], (size, size + 12), rng=rng,
                                              blur_sigma=a.blur, noise_sigma=a.noise)
                o0 = observe(det.detect(im0), 0)
                o1 = observe(det.detect(im1), 0)
                if o0 is None or o1 is None:
                    rows.append({"case": label, "edge_px": edge, "edge_used_px": e_use, "shift_px": sh,
                                 "detected": 0})
                    continue
                true = t1[1] - t0[1]
                meas = o1.center[1] - o0.center[1]
                rows.append({"case": label, "edge_px": edge, "edge_used_px": e_use, "shift_px": true,
                             "measured_px": meas, "err_px": meas - true, "detected": 1,
                             "scale_err_pct": (o0.edge_px / te - 1) * 100})
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "synthetic_check.csv", index=False)
    for col in ("err_px", "measured_px", "scale_err_pct"):
        if col not in df: df[col] = np.nan
    ok = df[df.detected == 1]
    summ = ok.groupby("case").agg(edge_px=("edge_px", "first"), edge_used_px=("edge_used_px", "first"),
                                  n=("err_px", "size"), bias_px=("err_px", "mean"), sigma_px=("err_px", "std"),
                                  rmse_px=("err_px", lambda x: float(np.sqrt(np.mean(np.square(x))))),
                                  scale_err_pct=("scale_err_pct", "mean")).reset_index()
    all_cases = df.groupby("case").agg(edge_px=("edge_px","first"),edge_used_px=("edge_used_px","first"),detect_rate=("detected","mean")).reset_index()
    summ = all_cases.merge(summ.drop(columns=["edge_px","edge_used_px"]),on="case",how="left")
    summ["n"] = summ["n"].fillna(0).astype(int)
    summ.to_csv(out / "synthetic_summary.csv", index=False)
    with open(out / "synthetic_settings.json", "w") as f:
        json.dump(vars(a), f, indent=2)
    pd.set_option("display.width", 140)
    print(summ.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for case, g in ok.groupby("case"):
        ax.plot(g["shift_px"], g["err_px"], "o", ms=3, alpha=0.6, label=case)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Imposed shift (px)")
    ax.set_ylabel("Measured - imposed (px)")
    ax.set_title("Synthetic check: tag-centre error")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "synthetic_check.pdf")
    fig.savefig(out / "synthetic_check.png", dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
