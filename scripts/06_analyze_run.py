#!/usr/bin/env python3
"""Compare tracked displacements with the independent reference for one run and camera.

Reference file: data/runs/<RUN_ID>/reference.csv with columns cycle, state and ONE of
  ref_mm     displacement from the cycle's zero, downward positive (used as is)
  stack_mm   Test A stack height; ref = stack at zero state - stack
  gauge_mm   Test B dial gauge reading; ref = sign * (reading - reading at zero)   (--gauge-sign)
  gap_mm     Test B caliper gap bar-to-base; ref = gap at zero - gap
optional: crosshead_mm, load_N, temp_C. A complete independent reference is mandatory; measured plate thicknesses are a cross-check only.

Outputs analysis.json, states.csv and a figure next to track.csv.

Example:
    python scripts/06_analyze_run.py results/runs/A-2-250/DSLR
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

from vdm.config import load_config
from vdm.runs import parse_run_id, setup_name
from vdm.stats import run_metrics
from vdm.validation import validate_keys, expected_keys, run_info, synthetic


def build_reference(ref, test, cfg, spc, cycles, gauge_sign):
    """Require a complete independent reference, never borrow zero or use partial logs."""
    expected = expected_keys(cycles, spc)
    if ref is not None:
        validate_keys(ref, expected)
        for col in ("ref_mm", "stack_mm", "gauge_mm", "gap_mm"):
            if col not in ref or not ref[col].notna().any():
                continue
            vals = pd.to_numeric(ref[col], errors="coerce")
            if not np.isfinite(vals).all():
                raise ValueError(f"Incomplete or invalid reference column {col}")
            r = ref.copy()
            z = vals[r.state.eq(0)]
            z.index = r.loc[r.state.eq(0), "cycle"]
            zero = r.cycle.map(z)
            if zero.isna().any():
                raise ValueError("Reference zero missing in a cycle")
            if col == "ref_mm":
                if not np.allclose(z, 0, atol=1e-9):
                    raise ValueError("ref_mm state 0 must be zero")
                r["ref_mm"] = vals
            elif col == "gauge_mm":
                if gauge_sign not in (-1, 1):
                    raise ValueError("Gauge sign must be +1 or -1")
                r["ref_mm"] = gauge_sign*(vals-zero)
            else:
                r["ref_mm"] = zero-vals
            return r[["cycle", "state", "ref_mm"]], col, ref
    if test == "A" and cfg["test_a"].get("plates_measured", False):
        plates = np.asarray(cfg["test_a"]["plates_mm"], float)
        if len(plates) != spc-2 or not np.isfinite(plates).all() or (plates <= 0).any():
            raise ValueError("Invalid measured plate thicknesses")
        # Only load steps may use measured plates; return-to-zero must be measured
        # independently, not assumed. Require stack_mm/ref_mm for a full run.
        raise ValueError("Measured plates alone cannot establish return-to-zero/seating; enter measured stack_mm or ref_mm for every state")
    raise SystemExit("No measured reference: fill reference.csv for every cycle and state")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="results/runs/<RUN_ID>/<CAMERA> (contains track.csv)")
    ap.add_argument("--reference", default=None, help="default data/runs/<RUN_ID>/reference.csv")
    ap.add_argument("--test", choices=["A", "B"], default=None)
    ap.add_argument("--gauge-sign", type=float, default=1.0)
    ap.add_argument("--exclude-cycles", type=int, nargs="*", default=None,
                    help="cycles to leave out, e.g. 1 (default: analysis.exclude_cycles in the config)")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    run_dir = Path(a.run_dir)
    run_id, cam = run_dir.parent.name, run_dir.name
    info = run_info(run_id, cfg)
    test = a.test or info["test"]
    setup = setup_name(cam, info["lens_mm"])
    for name in ("analysis.json", "states.csv"):
        (run_dir / name).unlink(missing_ok=True)
    trk = pd.read_csv(run_dir / "track.csv")
    with open(run_dir / "track_meta.json") as f:
        meta = json.load(f)
    scale = meta["scale_mm_per_px_median"]
    if not np.isfinite(scale) or scale <= 0:
        raise SystemExit("Invalid scale")
    if meta.get("synthetic", False) != synthetic(cfg):
        raise SystemExit("Synthetic/laboratory data mismatch")

    ref_path = Path(a.reference) if a.reference else Path("data/runs") / run_id / "reference.csv"
    ref_raw = pd.read_csv(ref_path) if ref_path.exists() else None
    if ref_raw is None:
        print(f"Note: {ref_path} not found")
    spc = cfg["grouping"]["states_per_cycle"]
    ncycles = cfg["grouping"].get("pilot_cycles", cfg["grouping"]["cycles"]) if info["pilot"] else cfg["grouping"]["cycles"]
    ref, ref_src, ref_raw = build_reference(ref_raw, test, cfg, spc, range(1,ncycles+1), a.gauge_sign)

    excl = a.exclude_cycles if a.exclude_cycles is not None else cfg.get("analysis", {}).get("exclude_cycles", [])
    ok = trk[trk["detected"] == 1].copy()
    if "zero_ok" in ok:
        nz = sorted(ok.loc[ok["zero_ok"] == 0, "cycle"].unique().tolist())
        if nz:
            print(f"Excluding cycle(s) {nz}: no zero state")
        ok = ok[ok["zero_ok"] == 1]
    if excl:
        print(f"Excluding cycle(s) {list(excl)} (exclude_cycles)")
        ok = ok[~ok["cycle"].isin(excl)]
    if ok.empty:
        raise SystemExit("No frames left after exclusions")
    df = ok.merge(ref, on=["cycle", "state"], how="left", validate="many_to_one")
    if df["ref_mm"].isna().any():
        miss = df[df["ref_mm"].isna()][["cycle", "state"]].drop_duplicates()
        raise SystemExit(f"Reference missing for: {miss.to_dict('records')}")
    df["err_mm"] = df["disp_mm"] - df["ref_mm"]
    df["err_px"] = df["err_mm"] / scale
    meas = df[df["state"].between(1, spc-2)].copy()
    if meas.empty or not np.isfinite(meas[["disp_mm", "ref_mm"]]).all().all():
        raise SystemExit("No finite loaded measurements")
    met = run_metrics(meas, "err_mm", scale)
    # per-cycle errors, to see whether the first loading cycle behaves differently (seating)
    per_cycle = {}
    for c, g in meas.groupby("cycle"):
        per_cycle[int(c)] = {"bias_mm": float(g["err_mm"].mean()),
                             "rmse_mm": float(np.sqrt(np.mean(g["err_mm"] ** 2)))}
    met["per_cycle"] = per_cycle
    cyc = sorted(per_cycle)
    # Do not choose exclusions after inspecting errors.
    rt = df[df.state.eq(spc-1)]
    met["return_zero_rmse_mm"] = float(np.sqrt(np.mean(rt.err_mm**2))) if len(rt) else None
    met["return_zero_mean_mm"] = float(rt.disp_mm.mean()) if len(rt) else None
    met["reference_std_mm"] = cfg.get("analysis", {}).get("reference_std_mm")
    met["n_retained_cycles"] = len(cyc)
    met["excluded_cycles"] = list(map(int, excl))
    # cross-check: measured stack heights against the plate thicknesses, when both exist
    if test == "A" and ref_src == "stack_mm" and cfg["test_a"].get("plates_measured", False):
        steps = [0.0] + list(np.cumsum(cfg["test_a"]["plates_mm"]))
        exp = {s_: (steps + [0.0])[s_] for s_ in range(spc)}
        dd = ref.assign(exp=ref["state"].map(exp))
        met["stack_vs_plates_max_diff_mm"] = float((dd["ref_mm"] - dd["exp"]).abs().max())
    zero = df[df["state"] == 0]
    met["zero_state_sigma_mm"] = float(zero.groupby("cycle")["disp_mm"].std().pow(2).mean() ** 0.5) if len(zero) else None
    met["lateral_rms_mm"] = float(np.sqrt(np.mean(meas["lat_mm"] ** 2))) if "lat_mm" in meas else None

    states = df.groupby(["cycle", "state"]).agg(nominal_mm=("nominal_mm", "first"), ref_mm=("ref_mm", "first"),
                                                cam_mm=("disp_mm", "mean"), cam_sd_mm=("disp_mm", "std"),
                                                err_mm=("err_mm", "mean"), n=("err_mm", "size")).reset_index()
    states["err_px"] = states["err_mm"] / scale

    result = {"run_id": run_id, "camera": cam, "setup": setup, **info, "test": test,
              "reference_source": ref_src, "scale_mm_per_px": scale,
              "detection_rate": float(trk["detected"].mean()),
              "usable_rate_all_indexed": meta.get("n_usable", 0)/max(meta.get("n_indexed", len(trk)),1),
              "usable_rate_planned": meta.get("n_usable", 0)/max(meta.get("n_planned", len(trk)),1),
              "min_tag_edge_px": meta.get("min_tag_edge_px"), "calibrated": meta.get("calibrated",False),
              "scale_source": meta.get("scale_source"), "scale_mode": meta.get("scale_mode"),
              "synthetic": synthetic(cfg), **met}

    # Test B: beam stiffness and crosshead as secondary checks
    if test == "B" and ref_raw is not None and "load_N" in ref_raw and ref_raw["load_N"].notna().any():
        rr = ref_raw.merge(ref, on=["cycle", "state"], suffixes=("_raw", ""))
        rr["load_N"] = pd.to_numeric(rr["load_N"], errors="coerce")
        rr = rr[rr["state"].between(1, spc-2) & (rr["ref_mm"] > 0.5) & ~rr.cycle.isin(excl) & np.isfinite(rr.load_N)]
        if len(rr) >= 2 and rr.ref_mm.nunique() >= 2:
            k_meas = float(np.polyfit(rr["ref_mm"], rr["load_N"], 1)[0])
            b = cfg["beam"]
            k_th = 48 * b["E_MPa"] * (b["b_mm"] * b["h_mm"] ** 3 / 12) / b["L_mm"] ** 3
            result["beam"] = {"k_measured_N_per_mm": k_meas, "k_theory_N_per_mm": k_th,
                              "diff_pct": (k_meas / k_th - 1) * 100}
    if ref_raw is not None and "crosshead_mm" in ref_raw and ref_raw["crosshead_mm"].notna().any():
        rr = ref_raw.merge(ref, on=["cycle", "state"], suffixes=("_raw", ""))
        rr["crosshead_mm"] = pd.to_numeric(rr["crosshead_mm"], errors="coerce")
        z = rr[rr["state"] == 0].set_index("cycle")["crosshead_mm"]
        rr["ch_rel"] = rr["crosshead_mm"] - rr.cycle.map(z)
        rr = rr[rr.state.between(1,spc-2) & ~rr.cycle.isin(excl) & np.isfinite(rr.ch_rel)]
        if len(rr) >= 2 and rr.ref_mm.nunique() >= 2:
            sl = float(np.polyfit(rr["ref_mm"], rr["ch_rel"].abs(), 1)[0])
            result["crosshead"] = {"slope_vs_reference": sl,
                                   "mean_diff_mm": float(np.mean(rr["ch_rel"].abs() - rr["ref_mm"]))}

    states.to_csv(run_dir / "states.csv", index=False)
    with open(run_dir / "analysis.json", "w") as f:
        json.dump(result, f, indent=2, default=lambda o: o if isinstance(o, (dict, list)) else float(o))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    last = spc - 1
    for c, g in states.groupby("cycle"):
        g = g.sort_values("state")
        ax1.errorbar(g["ref_mm"], g["cam_mm"], yerr=g["cam_sd_mm"], fmt="o", ms=4, capsize=2, label=f"cycle {c}")
        up = g[g["state"] < last]
        line, = ax2.plot(up["ref_mm"], up["err_mm"], "o-", ms=4, label=f"cycle {c}")
        rt = g[g["state"] == last]
        ax2.plot(rt["ref_mm"], rt["err_mm"], "s", ms=6, mfc="none", color=line.get_color())
    ax2.plot([], [], "s", mfc="none", color="0.3", label="return to zero")
    ax2.legend(fontsize=7)
    lim = [min(0, states["ref_mm"].min()) - 0.3, states["ref_mm"].max() + 0.3]
    ax1.plot(lim, lim, "k-", lw=0.8)
    ax1.set_xlabel("Reference (mm)"); ax1.set_ylabel("Camera (mm)"); ax1.legend(fontsize=7)
    ax1.set_title(f"{run_id} {cam}")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xlabel("Reference (mm)"); ax2.set_ylabel("Camera - reference (mm)")
    sec = ax2.secondary_yaxis("right", functions=(lambda y: y / scale, lambda p: p * scale))
    sec.set_ylabel("px")
    ax2.set_title(f"bias {met['bias_mm']:+.4f} mm, RMSE {met['rmse_mm']:.4f} mm")
    fig.tight_layout()
    fig.savefig(run_dir / "analysis.png", dpi=140)
    fig.savefig(run_dir / "analysis.pdf")

    print(states.round(4).to_string(index=False))
    keys = ["setup", "test", "standoff_m", "reference_source", "scale_mm_per_px", "n_frames", "bias_mm", "sigma_frame_mm",
            "sigma_cycle_mm", "rmse_mm", "rel_bias", "bias_px", "sigma_cycle_px", "rmse_px", "detection_rate"]
    for k in keys:
        v = result.get(k)
        print(f"{k:>18}: {v:.5g}" if isinstance(v, float) else f"{k:>18}: {v}")
    for k in ("beam", "crosshead"):
        if k in result:
            print(f"{k:>18}: {json.dumps(result[k], default=float)}")
    print("wrote", run_dir / "analysis.json")


if __name__ == "__main__":
    main()
