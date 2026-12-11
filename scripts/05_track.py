#!/usr/bin/env python3
"""Track the moving AprilTag relative to the fixed one in every frame of a run.

For each frame: detect both tags, remove lens distortion (calibration), take the tag
centres (diagonal intersection of edge-refined corners), and project the moving-minus-fixed
vector onto the fixed tag's 'down' axis (removes camera roll). Subtracting the fixed tag reduces common translation (not arbitrary perspective). Displacement is relative to the zero state of the same
cycle, downward positive. Each frame is converted to mm (fixed tag's measured edge / its edge in pixels, median per state by default) before the cycle's zero is subtracted.

Example:
    python scripts/05_track.py results/runs/A-2-250/DSLR/frames.csv --calib results/calib/DSLR250_2m.json
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import cv2
from vdm.validation import run_info, focal_problem, synthetic, validate_keys, expected_keys
from vdm.runs import setup_name

from vdm.config import load_config, tag_edge_mm
from vdm.imageio import load_gray
from vdm.calib import load_calibration
from vdm.tags import TagDetector, observe
from vdm.runs import parse_run_id

_G = {}


def _init(cfg_path, calib_path):
    cfg = load_config(cfg_path)
    _G["cfg"] = cfg
    _G["det"] = TagDetector.from_config(cfg)
    if calib_path:
        cal = load_calibration(calib_path)
        _G["K"], _G["dist"], _G["size"] = cal["K"], cal["dist"], cal["image_size"]
    else:
        _G["K"] = _G["dist"] = _G["size"] = None


def _measure(path):
    try:
        return _measure_inner(path)
    except Exception as exc:
        return {"path": path, "detected": 0, "error": f"{type(exc).__name__}: {exc}"}


def _measure_inner(path):
    cfg = _G["cfg"]
    g = load_gray(path, cfg.get("raw"))
    rec = {"path": path, "width": g.shape[1], "height": g.shape[0], "detected": 0, "error": ""}
    if _G["size"] is not None and [g.shape[1], g.shape[0]] != list(_G["size"]):
        rec["error"] = f"image size {g.shape[1]}x{g.shape[0]} != calibration {_G['size']}"
        return rec
    det = _G["det"].detect(g)
    mid, fid = cfg["tags"]["moving_id"], cfg["tags"]["fixed_id"]
    om = observe(det, mid, _G["K"], _G["dist"])
    of = observe(det, fid, _G["K"], _G["dist"])
    rec["found_moving"] = int(om is not None)
    rec["found_fixed"] = int(of is not None)
    if om is None or of is None:
        return rec
    rel = om.center - of.center
    down = of.down
    perp = np.array([down[1], -down[0]])
    # Fixed-tag coordinate frame, unit tag edge. Projective correction is optional;
    # it assumes coplanarity and may amplify corner noise.
    unit = np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]], np.float32)
    H = cv2.getPerspectiveTransform(of.corners.astype(np.float32), unit)
    q = cv2.perspectiveTransform(om.center.reshape(1,1,2).astype(np.float64), H).ravel()
    rec.update({
        "hom_down_unit": float(q[1]), "hom_lat_unit": float(q[0]),
        "detected": 1,
        "mov_x": om.center[0], "mov_y": om.center[1], "fix_x": of.center[0], "fix_y": of.center[1],
        "mov_edge_px": om.edge_px, "fix_edge_px": of.edge_px,
        "rel_down_px": float(rel @ down), "rel_lat_px": float(rel @ perp),
        "roll_deg": float(np.degrees(np.arctan2(-down[0], down[1]))),
    })
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", help="frames.csv from 04_index_frames.py")
    ap.add_argument("--calib", default=None, help="calibration JSON for this camera, lens and standoff")
    ap.add_argument("--config", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--per-frame-scale", action="store_true", help="same as --scale-mode frame")
    ap.add_argument("--scale-mode", choices=["state", "run", "frame"], default=None,
                    help="mm/px source: state median (default), run median, or each frame")
    ap.add_argument("--out", default=None)
    ap.add_argument("--scale-source", choices=["fixed", "moving", "homography"], default=None)
    ap.add_argument("--allow-uncalibrated", action="store_true", help="diagnostic only; summary rejects uncalibrated runs")
    a = ap.parse_args()
    cfg = load_config(a.config)
    run_id = Path(a.frames).resolve().parent.parent.name
    info = run_info(run_id, cfg)
    setup = setup_name(Path(a.frames).parent.name, info["lens_mm"])
    test = info["test"]
    out = Path(a.out) if a.out else Path(a.frames).with_name("track.csv")
    # invalidate derived outputs before retrying, so failed reruns cannot be summarized
    for stale in (out, out.with_name("track_meta.json"), out.with_name("analysis.json"), out.with_name("states.csv")):
        stale.unlink(missing_ok=True)
    if not a.calib and not a.allow_uncalibrated:
        raise SystemExit("Accepted calibration required (or --allow-uncalibrated for diagnostics only)")
    if a.calib:
        load_calibration(a.calib, cfg, setup, info["standoff_m"])
    fr_all = pd.read_csv(a.frames)
    if fr_all["path"].duplicated().any():
        raise SystemExit("Duplicate paths in frame index")
    if not fr_all["use"].isin([0,1]).all():
        raise SystemExit("Frame index use must be 0 or 1")
    spc = cfg["grouping"]["states_per_cycle"]
    ncycles = cfg["grouping"].get("pilot_cycles",cfg["grouping"]["cycles"]) if info["pilot"] else cfg["grouping"]["cycles"]
    validate_keys(fr_all.loc[fr_all.state>=0,["cycle","state"]].drop_duplicates(), expected_keys(range(1,ncycles+1),spc))
    fr = fr_all[fr_all["use"] == 1].copy()
    if not fr.state.between(0,spc-1).all() or not fr.cycle.between(1,ncycles).all():
        raise SystemExit("Invalid included frame cycle/state")
    if fr.empty:
        raise SystemExit("No usable indexed frames")
    for _, r in fr.iterrows():
        override = str(r.get("metadata_override", False)).lower() == "true"
        problem = focal_problem(r.to_dict(), setup, cfg, override)
        if problem:
            raise SystemExit(f"Indexed frame {r['file']}: {problem}")
    paths = fr["path"].tolist()
    print(f"Tracking {len(paths)} frames with {a.jobs} worker(s)...")
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(cfg["_path"], a.calib)) as ex:
            recs = list(ex.map(_measure, paths, chunksize=4))
    else:
        _init(cfg["_path"], a.calib)
        recs = [_measure(p) for p in paths]
    m = pd.DataFrame(recs)
    df = fr.merge(m, on="path", how="left")
    errs = df[df["error"].fillna("") != ""]
    if len(errs):
        print(errs[["file", "error"]].to_string(index=False))
    n_det = int(df["detected"].sum())
    print(f"Both tags detected in {n_det}/{len(df)} frames")

    if not n_det:
        df.to_csv(out.with_name("failed_tracking.csv"), index=False)
        raise SystemExit("No frames with both tags detected; see failed_tracking.csv")
    source = a.scale_source or cfg.get("analysis", {}).get("scale_source", "fixed")
    edge_mm = tag_edge_mm(cfg, cfg["tags"]["moving_id"], test)
    fixed_mm = tag_edge_mm(cfg, cfg["tags"]["fixed_id"], test)
    ok = df["detected"] == 1
    df.loc[ok, "scale_mm_per_px"] = (edge_mm / df.loc[ok, "mov_edge_px"] if source == "moving" else fixed_mm / df.loc[ok, "fix_edge_px"])
    scale_run = float(df.loc[ok, "scale_mm_per_px"].median())
    # scale used to turn pixels into mm. Each frame's position is converted to mm BEFORE the
    # zero is subtracted, so a scale change between states (focus breathing, thermal drift)
    # does not leak into the displacement. 'state' (default) uses the median of the state's
    # frames, which is far less noisy than a single frame's tag edge.
    mode = "frame" if a.per_frame_scale else (a.scale_mode or cfg.get("analysis", {}).get("scale_mode", "state"))
    if mode == "frame":
        df["scale_used"] = df["scale_mm_per_px"]
    elif mode == "state":
        df["scale_used"] = df.groupby(["cycle", "state"])["scale_mm_per_px"].transform("median")
    else:
        df["scale_used"] = np.where(ok, scale_run, np.nan)
    st_scale = df[ok].groupby(["cycle", "state"])["scale_mm_per_px"].median()
    scale_span_pct = float((st_scale.max() / st_scale.min() - 1) * 100) if len(st_scale) else float("nan")
    if scale_span_pct > 0.2:
        print(f"Warning: the image scale varies by {scale_span_pct:.2f}% between states "
              "(focus or zoom moving? tag depth changing?)")
    df["rel_down_mm"] = df["rel_down_px"] * df["scale_used"]
    df["rel_lat_mm"] = df["rel_lat_px"] * df["scale_used"]
    if source == "homography":
        df["rel_down_mm"] = fixed_mm * df["hom_down_unit"]
        df["rel_lat_mm"] = fixed_mm * df["hom_lat_unit"]

    # zero of each cycle = mean of its own state-0 frames. A cycle without a detected zero
    # state cannot be referenced: its frames are marked zero_ok = 0 and excluded downstream.
    z0 = df[ok & (df["state"] == 0)]
    enough = z0.groupby("cycle").size()
    z0 = z0[z0.cycle.isin(enough[enough >= cfg.get("analysis", {}).get("min_baseline_frames",2)].index)]
    zeros = z0.groupby("cycle")["rel_down_mm"].mean()
    zlat = z0.groupby("cycle")["rel_lat_mm"].mean()
    if zeros.empty:
        raise SystemExit("No zero-state frames detected in any cycle; cannot reference displacements")
    cycles = list(range(1,ncycles+1))
    missing = [int(c) for c in cycles if c not in zeros.index]
    if missing:
        print(f"WARNING: no detected zero-state frames in cycle(s) {missing}; those cycles are excluded")
    df["zero_ok"] = df["cycle"].isin(zeros.index).astype(int)
    df["disp_mm"] = df["rel_down_mm"] - df["cycle"].map(zeros)
    df["lat_mm"] = df["rel_lat_mm"] - df["cycle"].map(zlat)
    df["disp_px"] = df["disp_mm"] / scale_run
    df["lat_px"] = df["lat_mm"] / scale_run

    out = Path(a.out) if a.out else Path(a.frames).with_name("track.csv")
    df.to_csv(out, index=False)
    meta = {"frames_csv": str(a.frames), "calib": a.calib, "n_frames": int(len(df)), "n_detected": n_det,
            "moving_edge_mm": edge_mm, "scale_mm_per_px_median": scale_run,
            "scale_mm_per_px_std": float(df.loc[ok, "scale_mm_per_px"].std()),
            "fixed_edge_px_median": float(df.loc[ok, "fix_edge_px"].median()),
            "moving_edge_px_median": float(df.loc[ok, "mov_edge_px"].median()),
            "roll_deg_median": float(df.loc[ok, "roll_deg"].median()),
            "scale_mode": mode, "scale_source": source, "scale_span_between_states_pct": scale_span_pct,
            "calibrated": bool(a.calib), "synthetic": synthetic(cfg), "n_indexed": len(fr_all),
            "n_planned": int((fr_all["state"] >= 0).sum()),
            "n_usable": int((ok & df.zero_ok.eq(1)).sum()),
            "min_tag_edge_px": float(df.loc[ok, ["fix_edge_px", "mov_edge_px"]].min().min()),
            "test": test, "cycles_without_zero": missing}
    with open(out.with_name("track_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    st = df[ok & (df["zero_ok"] == 1)].groupby(["cycle", "state"]).agg(nominal=("nominal_mm", "first"), disp_mm=("disp_mm", "mean"),
                                                 sd_mm=("disp_mm", "std"), n=("disp_mm", "size")).reset_index()
    print(st.round(4).to_string(index=False))
    print(f"Scale {scale_run:.5f} mm/px (scale source {source}; moving tag edge {meta['moving_edge_px_median']:.1f} px)")
    print("wrote", out)


if __name__ == "__main__":
    main()
