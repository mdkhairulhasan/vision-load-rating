#!/usr/bin/env python3
"""Extrinsic check: camera tilt relative to the target plane, distance, scale and coplanarity.

Board mode (recommended): hold the ChArUco board flat against the target plane and take one
photo. The large board gives a precise tilt. Tag mode: uses the two AprilTags already in
place; it measures distance, scale and coplanarity well, but a 40 mm tag constrains tilt
only weakly with a telephoto lens (the script prints how weakly).

Examples:
    python scripts/03_check_pose.py photo.CR2 --calib results/calib/DSLR250_2m.json --board A6
    python scripts/03_check_pose.py photo.DNG --calib results/calib/IPHONE5X_4m.json --tags
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import numpy as np

from vdm.config import load_config, board_spec, tag_edge_mm
from vdm.imageio import load_gray
from vdm.calib import make_board, BoardDetector, load_calibration
from vdm.tags import TagDetector, observe
from vdm.pose import tag_pose, plane_pose, tilt_from_rvec, point_to_plane_mm
from vdm.validation import focal_problem, synthetic
from vdm.exif import read_exif
import cv2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--board", default=None, help="board name: board mode")
    ap.add_argument("--tags", action="store_true", help="tag mode")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="optional JSON output")
    ap.add_argument("--test", choices=["A", "B"], help="moving-tag copy in tag mode")
    ap.add_argument("--allow-missing-exif", action="store_true")
    a = ap.parse_args()
    if not a.board and not a.tags:
        raise SystemExit("Choose --board NAME or --tags")
    cfg = load_config(a.config)
    cal = load_calibration(a.calib, cfg)
    if not synthetic(cfg):
        problem = focal_problem(read_exif([Path(a.image)])[Path(a.image).name], cal["camera"], cfg, a.allow_missing_exif)
        if problem:
            raise SystemExit(problem)
    if a.tags and not a.test and any(v is not None for v in cfg["tags"].get("moving_edge_by_test", {}).values()):
        raise SystemExit("Specify --test A or B for the physical moving tag")
    K, dist = cal["K"], cal["dist"]
    g = load_gray(a.image, cfg.get("raw"))
    if [g.shape[1], g.shape[0]] != cal["image_size"]:
        raise SystemExit(f"Image size {g.shape[1]}x{g.shape[0]} differs from calibration {cal['image_size']}")
    f = K[0, 0]
    max_tilt = cfg["pose"]["max_tilt_deg"]
    report = {"image": Path(a.image).name, "calib": Path(a.calib).name}

    if a.board:
        spec = board_spec(cfg, a.board)
        board = make_board(spec)
        r = BoardDetector(board, spec=spec).detect(g)
        report["board"] = {"name": a.board, **spec}
        if r is None:
            raise SystemExit("Board not found")
        pose = plane_pose(r[0], r[1], K, dist)
        if pose is None:
            raise SystemExit("Board pose failed")
        rvec, tvec, tilt_std, rms = pose
        board_normal = tilt_from_rvec(rvec)["normal"]
        board_origin = tvec.copy()
        t = tilt_from_rvec(rvec)
        Z = float(tvec[2])
        report.update({"mode": "board", "n_points": int(len(r[0])), "reprojection_rms_px": rms,
                       "distance_mm": float(np.linalg.norm(tvec)), "depth_mm": Z, "mm_per_px": Z / f,
                       "tilt_std_deg": tilt_std, **{k: v for k, v in t.items() if k != "normal"}})
    if a.tags:
        det = TagDetector.from_config(cfg).detect(g)
        tags = {}
        for role in ("moving_id", "fixed_id"):
            tid = cfg["tags"][role]
            if tid not in det:
                print(f"Tag {tid} ({role}) not found")
                continue
            L = tag_edge_mm(cfg, tid, a.test)
            pose = tag_pose(det[tid], L, K, dist)
            if pose is None:
                print(f"Tag {tid}: pose failed")
                continue
            rvec, tvec = pose
            o = observe(det, tid, K, dist)
            Zs = f * L / o.edge_px  # depth from apparent size (robust)
            # perspective cue for a 2 deg tilt: difference between near and far edge, px
            cue = o.edge_px * (L * np.sin(np.radians(2.0))) / Zs
            tt = tilt_from_rvec(rvec)
            tags[tid] = {"role": role, "edge_px": o.edge_px, "mm_per_px": L / o.edge_px, "depth_from_size_mm": Zs,
                         "pnp_tilt_deg": tt["tilt_deg"], "pnp_yaw_deg": tt["yaw_deg"], "pnp_pitch_deg": tt["pitch_deg"],
                         "tilt_cue_px_for_2deg": float(cue), "center_px": o.center.tolist(), "center_camera_mm": tvec.tolist(), "normal": tt["normal"].tolist()}
        report.update({"mode": report.get("mode", "") + "+tags" if a.board else "tags", "tags": tags})
        ids = list(tags)
        if len(ids) == 2:
            fixed = tags[cfg["tags"]["fixed_id"]]
            moving = tags[cfg["tags"]["moving_id"]]
            normal = board_normal if a.board else np.array(fixed["normal"])
            report["coplanarity_normal_offset_mm"] = point_to_plane_mm(np.array(moving["center_camera_mm"]), np.array(fixed["center_camera_mm"]), normal)
            report["coplanarity_method"] = "board normal" if a.board else "fixed-tag PnP normal (weak; verify physically)"
            report["coplanarity_normal_angle_deg"] = float(np.degrees(np.arccos(np.clip(abs(np.dot(moving["normal"], fixed["normal"])),0,1))))

    print(json.dumps(report, indent=2, default=float))
    if "tilt_deg" in report:
        ok = report["tilt_deg"] < max_tilt and np.isfinite(report["tilt_std_deg"])
        report["tilt_pass"] = bool(ok)
        sd = report["tilt_std_deg"]
        print(f"\nTilt {report['tilt_deg']:.2f} +- {sd:.2f} deg (yaw {report['yaw_deg']:+.2f}, "
              f"pitch {report['pitch_deg']:+.2f}); limit {max_tilt} deg -> {'PASS' if ok else 'ADJUST TRIPOD'}")
        if sd > 0.5:
            print("Tilt is poorly determined at this geometry: use a larger board, fill more of the frame, "
                  "or tilt the board a few degrees in extra photos. A small tilt costs little: "
                  "2 deg changes the scale by only 0.06%.")
        print(f"Scale error from tilt: {report['cos_scale_error_pct']:.3f}%")
        print(f"Target plane at {report['depth_mm']:.0f} mm, {report['mm_per_px']:.4f} mm/px")
    if "tags" in report:
        for tid, t in report["tags"].items():
            weak = " (weak: tilt not resolvable from this tag)" if t["tilt_cue_px_for_2deg"] < 0.3 else ""
            print(f"Tag {tid}: {t['mm_per_px']:.4f} mm/px, depth {t['depth_from_size_mm']:.0f} mm, "
                  f"2-deg perspective cue {t['tilt_cue_px_for_2deg']:.2f} px{weak}")
        if "coplanarity_normal_offset_mm" in report:
            print(f"Normal offset: {report['coplanarity_normal_offset_mm']:+.2f} mm ({report['coplanarity_method']}); confirm with straightedge.")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(report, fh, indent=2, default=float)


if __name__ == "__main__":
    main()
