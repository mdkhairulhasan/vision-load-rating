#!/usr/bin/env python3
"""Intrinsic calibration from photos of a ChArUco board (AprilTag 36h11 dictionary).

One calibration per camera setup, standoff and focus (9 sets). Photograph the board held
at the target plane, 20-40 views, tilted +-20-30 deg, covering the whole frame.

Models: full (k1 k2 p1 p2 k3), simple (k1 k2, square pixels), tele (simple + principal point
fixed at the centre; use for 250 mm if 'full' is unstable).

Examples:
    python scripts/02_calibrate.py data/calib/DSLR250_2m --board A6 --camera DSLR250 --model tele
    python scripts/02_calibrate.py data/calib/IPHONE5X_2m --board A3 --camera IPHONE5X
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vdm.config import load_config, board_spec, camera_spec
from vdm.imageio import list_images, load_gray
from vdm.calib import make_board, BoardDetector, calibrate, save_calibration
from vdm.validation import calibration_identity, focal_problem, synthetic
from vdm.exif import read_exif
import json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", help="folder of board photos")
    ap.add_argument("--board", required=True, help="board name in config (e.g. Letter, Letter189, A6, A4, A3)")
    ap.add_argument("--camera", default=None, help="camera setup in config, for the initial focal guess")
    ap.add_argument("--model", default="full", choices=["full", "simple", "tele"])
    ap.add_argument("--out", default=None, help="output JSON (default results/calib/<folder>.json)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--min-corners", type=int, default=12)
    ap.add_argument("--standoff", type=float, default=None, help="meters, inferred from standard folder name")
    ap.add_argument("--allow-missing-exif", action="store_true", help="only for externally verified converted images")
    a = ap.parse_args()

    cfg = load_config(a.config)
    a.camera, a.standoff = calibration_identity(Path(a.images).name, a.camera, a.standoff, cfg)
    out = Path(a.out) if a.out else Path("results/calib") / (Path(a.images).name + ".json")
    # Prevent an older PASS file from surviving a failed recalibration; preserve a backup.
    if out.exists():
        import shutil
        shutil.copy2(out, out.with_suffix(".previous.json"))
        out.unlink()
    spec = board_spec(cfg, a.board)
    board = make_board(spec)
    bd = BoardDetector(board, min_corners=a.min_corners, spec=spec)
    print(f"Board {a.board}: physical pattern {spec.get('measured_width_mm', spec['squares_x'] * spec['square_mm']):g} x "
          f"{spec.get('measured_height_mm', spec['squares_y'] * spec['square_mm']):g} mm; XY scales {bd.xy_scale}")
    files = list_images(a.images)
    if not files:
        raise SystemExit(f"No images in {a.images}")
    obj_list, img_list, used, size = [], [], [], None
    ex = read_exif(files)
    for p in files:
        problem = focal_problem(ex[p.name], a.camera, cfg, a.allow_missing_exif) if a.camera else ""
        if problem:
            print(f"  skip {p.name}: {problem}")
            continue
        try:
            g = load_gray(p, cfg.get("raw"))
        except Exception as e:
            print(f"  skip {p.name}: {e}")
            continue
        s = (g.shape[1], g.shape[0])
        if size is None:
            size = s
        elif s != size:
            print(f"  skip {p.name}: size {s} differs from {size}")
            continue
        r = bd.detect(g)
        if r is None:
            print(f"  skip {p.name}: board not found")
            continue
        obj_list.append(r[0])
        img_list.append(r[1])
        used.append(p)
        print(f"  {p.name}: {len(r[0])} corners")
    if len(used) < cfg["calibration"]["min_views"]:
        raise SystemExit("Too few usable views")

    K_guess = None
    if a.camera:
        c = camera_spec(cfg, a.camera)
        f_px = c["focal_mm"] / (c["pixel_um"] * 1e-3)
        K_guess = [[f_px, 0, (size[0] - 1) / 2], [0, f_px, (size[1] - 1) / 2], [0, 0, 1]]
    res = calibrate(obj_list, img_list, size, a.model, K_guess, min_views=cfg["calibration"]["min_views"])
    passed = (np.isfinite(res["rms"]) and res["rms"] <= cfg["calibration"]["max_rms_px"] and
              len(res["kept"]) >= cfg["calibration"]["min_views"] and np.isfinite(res["K"]).all() and
              np.isfinite(res["dist"]).all())
    data = save_calibration(out, res, size, used, a.board, spec, camera=a.camera,
                            standoff_m=a.standoff, raw=cfg.get("raw"),
                            status="PASS" if passed else "FAIL", synthetic=synthetic(cfg),
                            notes="Missing EXIF override allowed" if a.allow_missing_exif else "")

    K = res["K"]
    sd = res["std_intrinsics"]
    print(f"\nViews used {len(res['kept'])}/{len(files)} (rejected: {[used[i].name for i in res['rejected']]})")
    print(f"RMS reprojection error: {res['rms']:.3f} px  (limit {cfg['calibration']['max_rms_px']} px)")
    print(f"fx {K[0,0]:.1f} +- {sd[0]:.1f}  fy {K[1,1]:.1f} +- {sd[1]:.1f}  cx {K[0,2]:.1f} +- {sd[2]:.1f}  "
          f"cy {K[1,2]:.1f} +- {sd[3]:.1f}")
    print("dist (k1 k2 p1 p2 k3):", np.round(res["dist"][:5], 5))
    if a.camera:
        c = camera_spec(cfg, a.camera)
        print(f"Nominal f = {c['focal_mm'] / (c['pixel_um'] * 1e-3):.0f} px; calibrated/nominal = "
              f"{K[0,0] / (c['focal_mm'] / (c['pixel_um'] * 1e-3)):.3f}")
    status = "PASS" if passed else "FAIL: reshoot (blur, coverage, flatness)"
    print("Status:", status)
    if len(res["kept"]) < cfg["calibration"]["min_views"]:
        print(f"Warning: fewer than {cfg['calibration']['min_views']} views kept")

    # coverage and per-view error figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for i in res["kept"]:
        ax1.plot(img_list[i][:, 0], img_list[i][:, 1], ".", ms=1.5)
    ax1.set_xlim(0, size[0]); ax1.set_ylim(size[1], 0); ax1.set_aspect("equal")
    ax1.set_title("Corner coverage (aim: whole frame)")
    ax2.bar(range(len(res["per_view"])), res["per_view"], color="0.4")
    ax2.axhline(cfg["calibration"]["max_rms_px"], color="r", lw=0.8)
    ax2.set_xlabel("View"); ax2.set_ylabel("RMS (px)"); ax2.set_title(f"Per-view error, total {res['rms']:.3f} px")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=130)
    print("wrote", out, "and", out.with_suffix(".png"))
    if not passed:
        raise SystemExit("Calibration FAILED; not permitted for tracking")


if __name__ == "__main__":
    main()
