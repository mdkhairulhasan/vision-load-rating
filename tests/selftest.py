#!/usr/bin/env python3
"""End-to-end self-test on synthetic images with known truth (runs in a few minutes).

1. Calibration: 18 ChArUco views rendered through a known camera (K, distortion), then
   02_calibrate.py must recover K and distortion.
2. Pose: a board rendered in the target plane at a known tilt; 03_check_pose.py must recover it.
3. Tracking: a Test A-style run (3 cycles x 7 states x 3 frames) with two AprilTags, known
   displacements, lens distortion, camera tilt and small camera wobble; 04-06 must recover
   the displacements. The same images are re-used as a Test B run with gauge and load columns.
4. 07_summarize.py and 08_monte_carlo.py must run on the results.
5. 00_make_targets.py and 01_synthetic_check.py must run; the printed tag must decode.

Usage:  python tests/selftest.py        (work files go to tests/_work)
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json
import shutil
import subprocess
import time
import numpy as np
import pandas as pd
import cv2
import yaml

from vdm.config import load_config
from vdm.calib import make_board
from vdm.synth import render_plane_view, make_tag_texture
from vdm.pose import tilt_from_rvec
from vdm.tags import TagDetector

WORK = ROOT / "tests" / "_work"
PY = sys.executable
RESULTS = []


def run(script, *args):
    cmd = [PY, str(ROOT / "scripts" / script), *map(str, args), "--config", str(WORK / "config.yaml")]
    t = time.time()
    r = subprocess.run(cmd, cwd=WORK, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"FAILED: {script}")
    print(f"  ran {script} ({time.time() - t:.1f} s)")
    return r.stdout


def run_expect_fail(script, *args):
    cmd = [PY, str(ROOT / "scripts" / script), *map(str, args), "--config", str(WORK / "config.yaml")]
    r = subprocess.run(cmd, cwd=WORK, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def check(name, cond, detail):
    RESULTS.append((name, bool(cond), detail))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}: {detail}")


def rot(rx, ry, rz):
    R = cv2.Rodrigues(np.radians([rx, 0, 0]))[0] @ cv2.Rodrigues(np.radians([0, ry, 0]))[0] @ \
        cv2.Rodrigues(np.radians([0, 0, rz]))[0]
    return cv2.Rodrigues(R)[0].ravel()


def pose_for(rvec, center_plane, cam_offset):
    R = cv2.Rodrigues(rvec)[0]
    return np.asarray(cam_offset, float) - R @ np.asarray(center_plane, float)


def main():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    cfg = load_config()
    cfg_out = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg_out["validation"] = {"synthetic_mode": True}
    cfg_out["grouping"].update({"method": "count", "frames_per_state": 3, "cycles": 3})
    cfg_out["tags"]["edge_mm"] = {0: 40.0, 1: 40.0}
    cfg_out["iphone"]["require_focal_exif"] = False   # synthetic PNGs carry no EXIF
    with open(WORK / "config.yaml", "w") as f:
        yaml.safe_dump(cfg_out, f, sort_keys=False)
    rng = np.random.default_rng(42)

    # ---------- 1. calibration ----------
    print("1. Calibration")
    spec = cfg["boards"]["A4"]
    board = make_board(spec)
    res = 0.1
    bw, bh = spec["squares_x"] * spec["square_mm"], spec["squares_y"] * spec["square_mm"]
    tex = board.generateImage((int(round(bw / res)), int(round(bh / res))), marginSize=0, borderBits=1)
    tex = np.where(tex > 127, 220, 40).astype(np.uint8)
    pad = 200
    tex = cv2.copyMakeBorder(tex, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=220)
    size = (1600, 1200)
    K = np.array([[2200.0, 0, 812.0], [0, 2200.0, 590.0], [0, 0, 1]])
    dist = np.array([-0.12, 0.06, 0.0005, -0.0003, 0.0])
    d = WORK / "data/calib/SYN_CAL"
    d.mkdir(parents=True)
    for i in range(18):
        rv = rot(rng.uniform(-25, 25), rng.uniform(-25, 25), rng.uniform(-10, 10))
        tv = pose_for(rv, [bw / 2, bh / 2, 0], [rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(560, 720)])
        img = render_plane_view(tex, res, (-pad * res, -pad * res), K, dist, rv, tv, size, ss=2, rng=rng)
        cv2.imwrite(str(d / f"cal_{i:02d}.png"), img)
    run("02_calibrate.py", "data/calib/SYN_CAL", "--board", "A4", "--model", "full")
    cal = json.load(open(WORK / "results/calib/SYN_CAL.json"))
    Kc, dc = np.array(cal["K"]), np.array(cal["dist"])
    check("calibration RMS", cal["rms_px"] < 0.3, f"{cal['rms_px']:.3f} px")
    check("focal length", abs(Kc[0, 0] / K[0, 0] - 1) < 0.005, f"{Kc[0, 0]:.1f} vs {K[0, 0]:.1f} px")
    check("principal point", np.hypot(Kc[0, 2] - K[0, 2], Kc[1, 2] - K[1, 2]) < 5,
          f"({Kc[0, 2]:.1f}, {Kc[1, 2]:.1f}) vs ({K[0, 2]:.0f}, {K[1, 2]:.0f})")
    pts = np.array([[[100.0, 100.0]], [[1500.0, 1100.0]], [[800.0, 100.0]]])
    e = np.abs(cv2.undistortPoints(pts, Kc, dc, P=Kc) - cv2.undistortPoints(pts, K, dist, P=K)).max()
    check("distortion model", e < 0.5, f"max correction difference at frame corners {e:.3f} px")

    # ---------- 2. pose check ----------
    print("2. Pose / tilt check")
    Kr = np.array([[6000.0, 0, 405.0], [0, 6000.0, 297.0], [0, 0, 1]])
    dr = np.array([-0.3, 0.0, 0.0, 0.0, 0.0])
    size_r = (800, 600)
    calr = {"camera": "SYN", "image_size": list(size_r), "K": Kr.tolist(), "dist": dr.tolist(), "rms_px": 0.0,
            "model": "truth", "board": {}, "status": "PASS", "n_views_used": 18, "raw": cfg["raw"], "synthetic": True}
    (WORK / "results/calib").mkdir(parents=True, exist_ok=True)
    json.dump(calr, open(WORK / "results/calib/SYN_RUN.json", "w"))
    rv_cam = rot(-0.6, 1.2, 0.3)  # plane rotated by 1.2 deg yaw, -0.6 deg pitch
    true_tilt = tilt_from_rvec(rv_cam)["tilt_deg"]
    # pose test camera like the iPhone 5x at 2 m (0.143 mm/px), A4 board in the target plane
    Kp = np.array([[14000.0, 0, 1205.0], [0, 14000.0, 897.0], [0, 0, 1]])
    dp = np.array([-0.2, 0.0, 0.0, 0.0, 0.0])
    json.dump({**calr, "image_size": [2400, 1800], "K": Kp.tolist(), "dist": dp.tolist()},
              open(WORK / "results/calib/SYN_POSE.json", "w"))
    tv = pose_for(rv_cam, [bw / 2, bh / 2, 0], [0, 0, 2000])
    img = render_plane_view(tex, res, (-pad * res, -pad * res), Kp, dp, rv_cam, tv, (2400, 1800), ss=2, rng=rng)
    cv2.imwrite(str(WORK / "pose_board.png"), img)
    run("03_check_pose.py", "pose_board.png", "--calib", "results/calib/SYN_POSE.json", "--board", "A4",
        "--out", "results/pose_board.json")
    pr = json.load(open(WORK / "results/pose_board.json"))
    tol = max(0.15, 3 * pr["tilt_std_deg"])
    check("tilt from board", abs(pr["tilt_deg"] - true_tilt) < tol,
          f"{pr['tilt_deg']:.2f} +- {pr['tilt_std_deg']:.2f} vs {true_tilt:.2f} deg")
    check("depth from board", abs(pr["depth_mm"] - 2000) < 20, f"{pr['depth_mm']:.0f} mm vs ~2000 mm")

    # ---------- 3. tracking run ----------
    print("3. Tracking (synthetic Test A run)")
    nominal = cfg["grouping"]["nominal_mm"]
    resm = 0.02
    run_dir = WORK / "data/runs/A-2-55/IPHONE"
    run_dir.mkdir(parents=True)
    truth = []
    for c in (1, 2, 3):
        for s, nom in enumerate(nominal):
            dev = 0.0 if s == 0 and c == 1 else rng.uniform(-0.05, 0.05)
            delta = round((nom + dev) / resm) * resm
            truth.append({"cycle": c, "state": s, "delta": delta})
            texr, origin = make_tag_texture([(1, 30.0, 0.0), (0, -30.0, delta)], 40.0, (-60, 60), (-30, 40), resm)
            for k in range(3):
                wob = rot(*rng.normal(0, 0.004, 3))
                R = cv2.Rodrigues(wob)[0] @ cv2.Rodrigues(rv_cam)[0]
                rv = cv2.Rodrigues(R)[0].ravel()
                tv = pose_for(rv, [0, 5, 0], [0, 0, 2000])
                img = render_plane_view(texr, resm, origin, Kr, dr, rv, tv, size_r, ss=2, rng=rng,
                                        blur_sigma=0.6, noise_sigma=2.0)
                cv2.imwrite(str(run_dir / f"f_c{c}_s{s}_{k}.png"), img)
    tr = pd.DataFrame(truth)
    z = tr[tr.state == 0].set_index("cycle")["delta"]
    tr["ref_mm"] = tr["delta"] - tr["cycle"].map(z)
    tr[["cycle", "state", "ref_mm"]].to_csv(WORK / "data/runs/A-2-55/reference.csv", index=False)
    run("04_index_frames.py", "data/runs/A-2-55/IPHONE")
    run("05_track.py", "results/runs/A-2-55/IPHONE/frames.csv", "--calib", "results/calib/SYN_RUN.json", "--jobs", "4")
    run("06_analyze_run.py", "results/runs/A-2-55/IPHONE")
    an = json.load(open(WORK / "results/runs/A-2-55/IPHONE/analysis.json"))
    scale = an["scale_mm_per_px"]
    check("detection", an["detection_rate"] == 1.0, f"{an['detection_rate'] * 100:.0f}% of frames")
    check("scale", abs(scale - 2000 / 6000) / (2000 / 6000) < 0.01, f"{scale:.4f} mm/px vs ~0.3333 (depth set by tilt)")
    check("bias", abs(an["bias_px"]) < 0.05, f"{an['bias_mm'] * 1000:+.2f} um = {an['bias_px']:+.3f} px")
    check("RMSE", an["rmse_px"] < 0.1, f"{an['rmse_mm'] * 1000:.2f} um = {an['rmse_px']:.3f} px")
    check("relative bias (slope - 1)", abs(an["rel_bias"]) < 0.003, f"{an['rel_bias'] * 100:+.3f}%")

    print("   same images as a Test B run with gauge, crosshead and load")
    shutil.copytree(run_dir, WORK / "data/runs/B-2-55/IPHONE")
    tb = tr[["cycle", "state", "ref_mm"]].copy()
    tb["gauge_mm"] = 5.0 + tb["ref_mm"]
    tb["crosshead_mm"] = -1.02 * tb["ref_mm"]
    tb["load_N"] = 10.63 * tb["ref_mm"] + rng.normal(0, 0.05, len(tb))
    tb.drop(columns="ref_mm").to_csv(WORK / "data/runs/B-2-55/reference.csv", index=False)
    run("04_index_frames.py", "data/runs/B-2-55/IPHONE")
    run("05_track.py", "results/runs/B-2-55/IPHONE/frames.csv", "--calib", "results/calib/SYN_RUN.json", "--jobs", "4")
    run("06_analyze_run.py", "results/runs/B-2-55/IPHONE")
    bn = json.load(open(WORK / "results/runs/B-2-55/IPHONE/analysis.json"))
    check("Test B via gauge column", abs(bn["rmse_mm"] - an["rmse_mm"]) < 1e-9 and bn["reference_source"] == "gauge_mm",
          f"source {bn['reference_source']}, RMSE {bn['rmse_mm'] * 1000:.2f} um")
    check("beam stiffness check", abs(bn["beam"]["k_measured_N_per_mm"] - 10.63) < 0.1,
          f"{bn['beam']['k_measured_N_per_mm']:.2f} N/mm measured, {bn['beam']['k_theory_N_per_mm']:.2f} theory")

    # ---------- 3b. safeguards added after review ----------
    print("3b. Safeguards")
    # grouping from the run-sheet log (first file of every state)
    shutil.copytree(run_dir, WORK / "data/runs/A-3-55/IPHONE")
    lg = tr[["cycle", "state", "ref_mm"]].copy()
    lg["first_IPHONE"] = [f"f_c{c}_s{st}_0" for c, st in zip(lg.cycle, lg.state)]
    lg.to_csv(WORK / "data/runs/A-3-55/reference.csv", index=False)
    run("04_index_frames.py", "data/runs/A-3-55/IPHONE", "--per-state", "5", "--force")  # count would misassign; log must win
    fr_log = pd.read_csv(WORK / "results/runs/A-3-55/IPHONE/frames.csv")
    want = fr_log["file"].str.extract(r"f_c(\d)_s(\d)_").astype(int)
    check("grouping follows the run-sheet log", (fr_log["cycle"].to_numpy() == want[0].to_numpy()).all() and
          (fr_log["state"].to_numpy() == want[1].to_numpy()).all(), f"{len(fr_log)} frames assigned as logged")
    # strict grouping: a wrong frames-per-state count must stop the run
    rc, txt = run_expect_fail("04_index_frames.py", "data/runs/A-2-55/IPHONE", "--per-state", "4",
                              "--out", "results/strict_frames.csv")
    check("strict grouping stops on a mismatch", rc != 0 and "Grouping problem" in txt, f"exit code {rc}")
    # Test A without a measured reference must stop (nominal plates are not ground truth)
    shutil.copytree(WORK / "results/runs/A-2-55/IPHONE", WORK / "results/runs/A-4-55/IPHONE")
    rc, txt = run_expect_fail("06_analyze_run.py", "results/runs/A-4-55/IPHONE")
    check("nominal plates refused as reference", rc != 0 and "No measured reference" in txt, f"exit code {rc}")
    # a cycle without a zero state is excluded, not filled from another cycle
    frz = pd.read_csv(WORK / "results/runs/A-2-55/IPHONE/frames.csv")
    frz.loc[(frz.cycle == 2) & (frz.state == 0), "use"] = 0
    (WORK / "results/runs/A-5-55/IPHONE").mkdir(parents=True)
    frz.to_csv(WORK / "results/runs/A-5-55/IPHONE/frames.csv", index=False)
    (WORK / "data/runs/A-5-55").mkdir(parents=True)
    shutil.copy(WORK / "data/runs/A-2-55/reference.csv", WORK / "data/runs/A-5-55/reference.csv")
    run("05_track.py", "results/runs/A-5-55/IPHONE/frames.csv", "--calib", "results/calib/SYN_RUN.json", "--jobs", "4")
    run("06_analyze_run.py", "results/runs/A-5-55/IPHONE")
    mz = json.load(open(WORK / "results/runs/A-5-55/IPHONE/track_meta.json"))
    az = json.load(open(WORK / "results/runs/A-5-55/IPHONE/analysis.json"))
    check("cycle without zero excluded", mz["cycles_without_zero"] == [2] and sorted(az["per_cycle"]) == ["1", "3"],
          f"cycles analysed: {sorted(az['per_cycle'])}")
    for rid in ("A-3-55", "A-4-55", "A-5-55"):          # keep the summary to the main synthetic runs
        shutil.rmtree(WORK / "results/runs" / rid)
    # paired phone-vs-DSLR comparison: same images as a DSLR folder of the same run
    shutil.copytree(WORK / "data/runs/B-2-55/IPHONE", WORK / "data/runs/B-2-55/DSLR")
    run("04_index_frames.py", "data/runs/B-2-55/DSLR")
    run("05_track.py", "results/runs/B-2-55/DSLR/frames.csv", "--calib", "results/calib/SYN_RUN.json", "--jobs", "4")
    run("06_analyze_run.py", "results/runs/B-2-55/DSLR")

    # ---------- 4. summary and Monte Carlo ----------
    print("4. Summary and Monte Carlo")
    run("07_summarize.py")
    run("08_monte_carlo.py")
    spc = pd.read_csv(WORK / "results/summary/spec_chart.csv")
    check("spec chart", len(spc) == 2 and (WORK / "results/summary/spec_chart.tex").exists(),
          spc[["setup", "rel_bias", "rel_bias_sd", "sigma_px"]].round(4).to_dict("records"))
    q2 = pd.read_csv(WORK / "results/summary/q2_paired.csv")
    check("Q2 uses paired runs only", len(q2) == 1 and abs(q2["rmse_ratio"].iloc[0] - 1) < 1e-9,
          f"{len(q2)} paired run(s), ratio {q2['rmse_ratio'].iloc[0]:.3f} (identical images)")
    run("08_monte_carlo.py", "--manual", "DSLR250:0.0:0.05", "DSLR55:0.0:0.05", "IPHONE5X:0.02:0.10",
        "--out", "results/mc_manual")
    m = pd.read_csv(WORK / "results/mc_manual/mc_curves.csv")
    p = m[(m.setup == "DSLR250") & (m.delta_mm == 5) & (m.standoff_m == 2.0)]["p_within"].iloc[0]
    check("Monte Carlo sanity (DSLR 250 mm, 2 m, 5 mm)", p > 0.99, f"P = {p:.3f}")
    run("08_monte_carlo.py", "--manual", "IPHONE5X:0.0:8.0", "--out", "results/mc_invalid")
    mi = pd.read_csv(WORK / "results/mc_invalid/mc_curves.csv")
    pinv = mi[(mi.delta_mm == 5) & (mi.standoff_m == 40.0)]["p_invalid"].iloc[0]
    check("invalid readings counted as failures", pinv > 0 and
          (mi["p_within"] <= 1 - mi["p_invalid"] + 1e-12).all(), f"P(invalid) at 40 m, 5 mm = {pinv:.3f}")
    run("08_monte_carlo.py", "--manual", "DSLR250:0.0:0.05", "DSLR55:0.0:0.05:0.03", "--out", "results/mc_bias")
    mb = pd.read_csv(WORK / "results/mc_bias/mc_curves.csv")
    pa = mb[(mb.setup == "DSLR250") & (mb.delta_mm == 5) & (mb.standoff_m == 2.0)]["p_within"].iloc[0]
    pb = mb[(mb.setup == "DSLR55") & (mb.delta_mm == 5) & (mb.standoff_m == 2.0)]["p_within"].iloc[0]
    check("systematic bias spread lowers P", pb < pa, f"P = {pa:.3f} without vs {pb:.3f} with 3% bias spread")

    # ---------- 5. targets and synthetic check ----------
    print("5. Targets and synthetic check")
    run("00_make_targets.py", "--out", "print", "--dpi", "300")
    sheet = cv2.imread(str(WORK / "print/tags_A4.png"), cv2.IMREAD_GRAYSCALE)
    det = TagDetector().detect(sheet)
    ppm = 300 / 25.4
    e0 = np.mean(np.linalg.norm(det[0] - np.roll(det[0], -1, 0), axis=1)) / ppm if 0 in det else 0
    check("printed tags decode", 0 in det and 1 in det, f"ids {sorted(det)}; tag 0 edge {e0:.2f} mm (target 40)")
    run("01_synthetic_check.py", "--edge-px", "139", "--repeats", "4", "--shifts", "0.1", "1")
    ss = pd.read_csv(WORK / "results/synthetic/synthetic_summary.csv")
    check("synthetic floor", float(ss["rmse_px"].iloc[0]) < 0.1, f"RMSE {ss['rmse_px'].iloc[0]:.3f} px at 139 px tag")

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
