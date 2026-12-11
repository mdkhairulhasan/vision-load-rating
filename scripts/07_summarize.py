#!/usr/bin/env python3
"""Collect every run's analysis.json into the report tables and figures, and write the
Monte Carlo inputs.

Pooling rules (when a cell has more than one run): bias = mean, RMSE = root of the mean
square, scatter = root of the mean variance. Test A and Test B are never pooled together.

Outputs in results/summary/:
  summary.csv            one row per run and camera
  table_q1.tex           error by setup and standoff, Test A and Test B
  table_q2.tex           DSLR 55 mm vs iPhone 5x, PAIRED: same run, same states, same moment
  fig_q1_error_vs_standoff.pdf, fig_q2_device_px.pdf
  pixel_scatter_by_standoff.csv   check that scatter in px is about constant with distance
  mc_inputs.csv          per setup: relative bias (mean and run-to-run spread), offset and
                         state scatter in px, for 08_monte_carlo.py

Example:
    python scripts/07_summarize.py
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
from vdm.validation import run_info, synthetic

SETUPS = ["DSLR250", "DSLR55", "IPHONE5X"]
LABEL = {"DSLR250": "Canon 60D, 250\\,mm", "DSLR55": "Canon 60D, 55\\,mm", "IPHONE5X": "iPhone 16 Pro 5$\\times$"}
PLAIN = {"DSLR250": "DSLR 250 mm", "DSLR55": "DSLR 55 mm", "IPHONE5X": "iPhone 5x"}
COLORS = {"DSLR250": "#262626", "DSLR55": "#E0A800", "IPHONE5X": "#8C8C8C"}


def fmt(v, nd=3):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def weighted(g, col, weight, rms=False):
    v = pd.to_numeric(g[col], errors="coerce").to_numpy(float)
    w = pd.to_numeric(g[weight], errors="coerce").to_numpy(float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return np.nan
    x = np.average(v[ok]**2 if rms else v[ok], weights=w[ok])
    return float(np.sqrt(x) if rms else x)


def pool(g):
    """Frame-weighted bias/RMSE; degrees-of-freedom weighted within-group scatter."""
    out = {"n_runs": len(g), "n_frames": int(g.n_frames.sum()), "rel_bias": g.rel_bias.mean()}
    for unit in ("mm", "px"):
        for c in ("bias", "rmse"):
            out[f"{c}_{unit}"] = weighted(g, f"{c}_{unit}", "n_frames", c=="rmse")
        out[f"intercept_{unit}"] = g[f"intercept_{unit}"].mean()
        for c in ("frame", "cycle", "state"):
            out[f"sigma_{c}_{unit}"] = weighted(g, f"sigma_{c}_{unit}", f"dof_{c}", True)
        out[f"max_abs_err_{unit}"] = g[f"max_abs_err_{unit}"].max()
    return pd.Series(out)


def paired_metrics(d, p, dscale, pscale, last_state=6):
    cols = ["cycle","state","ref_mm","cam_mm","err_mm"]
    d = d[d.state.between(1,last_state-1)][cols]
    p = p[p.state.between(1,last_state-1)][cols]
    j = d.merge(p,on=["cycle","state"],suffixes=("_d","_p"),validate="one_to_one")
    if j.empty:
        return None
    if not np.allclose(j.ref_mm_d,j.ref_mm_p,atol=1e-8,rtol=0):
        raise ValueError("Paired observations disagree on the independent reference")
    out = {"n_common_states":len(j), "n_dslr_states":len(d), "n_phone_states":len(p)}
    for side,scale,name in [("d",dscale,"dslr"),("p",pscale,"phone")]:
        e = j[f"err_mm_{side}"]/scale
        out[f"{name}_rmse_px"] = float(np.sqrt(np.mean(e**2)))
        out[f"{name}_bias_px"] = float(e.mean())
        out[f"{name}_rmse_mm"] = out[f"{name}_rmse_px"] * scale
        out[f"{name}_bias_mm"] = out[f"{name}_bias_px"] * scale
        grouped = j.assign(e=e).groupby("state").e
        v = grouped.var().dropna()
        w = grouped.size().reindex(v.index)-1
        out[f"{name}_sigma_px"] = float(np.sqrt(np.average(v,weights=w))) if len(v) else np.nan
    out["rmse_ratio"] = out["phone_rmse_px"]/out["dslr_rmse_px"] if out["dslr_rmse_px"] else np.nan
    out["scale_ratio_phone_dslr"] = pscale/dscale
    out["rmse_ratio_mm"] = out["phone_rmse_mm"]/out["dslr_rmse_mm"] if out["dslr_rmse_mm"] else np.nan
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/runs")
    ap.add_argument("--out", default="results/summary")
    ap.add_argument("--include-pilots", action="store_true")
    ap.add_argument("--mc-test", choices=["A", "B", "worse"], default=None,
                    help="which test feeds the Monte Carlo (default: monte_carlo.test in the config)")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    mc_test = a.mc_test or cfg["monte_carlo"].get("test", "B")
    rows = []
    for p in sorted(Path(a.results).glob("*/*/analysis.json")):
        with open(p) as f:
            d = json.load(f)
        if d.get("synthetic",False) != synthetic(cfg) or not d.get("calibrated", False):
            raise SystemExit(f"Uncalibrated, legacy, or synthetic/lab-mismatched analysis: {p}; reprocess in V3")
        # Refuse old 60 mm analysis rather than mislabel or silently mix it.
        info = run_info(d["run_id"], cfg)
        expected_setup = "IPHONE5X" if d.get("setup") == "IPHONE5X" else f"DSLR{info['lens_mm']}"
        if d.get("setup") != expected_setup or d.get("lens_mm") != info["lens_mm"]:
            raise SystemExit(f"Run/setup mismatch: {p}; reprocess with the correct physical camera")
        flat = {k: v for k, v in d.items() if not isinstance(v, (dict, list))}
        flat["states_path"] = str(p.with_name("states.csv"))
        for k in ("beam", "crosshead"):
            if k in d:
                for kk, vv in d[k].items():
                    flat[f"{k}_{kk}"] = vv
        rows.append(flat)
    if not rows:
        raise SystemExit(f"No analysis.json under {a.results}")
    df = pd.DataFrame(rows)
    if not a.include_pilots:
        df = df[~df["pilot"].astype(bool)]
    if df.empty:
        raise SystemExit("Only pilot runs found (use --include-pilots to summarise them)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.sort_values(["setup", "standoff_m", "test"]).to_csv(out / "summary.csv", index=False)
    show = [c for c in ["run_id", "camera", "setup", "test", "standoff_m", "bias_mm", "sigma_cycle_mm", "rmse_mm",
                        "rmse_px", "rel_bias", "first_cycle_rmse_ratio"] if c in df]
    print(df[show].round(4).to_string(index=False))

    standoffs = sorted(df["standoff_m"].dropna().unique())
    setups = [s for s in SETUPS if s in set(df["setup"])] + sorted(set(df["setup"]) - set(SETUPS))
    if df.duplicated(["run_id","setup"]).any():
        raise SystemExit("Duplicate run/setup analyses")
    if df[["scale_source","scale_mode"]].drop_duplicates().shape[0] != 1:
        raise SystemExit("Mixed tracking methods; summarize separately")
    cells = pd.DataFrame([dict(pool(g), setup=k[0],test=k[1],standoff_m=k[2]) for k,g in df.groupby(["setup","test","standoff_m"])])
    multi = cells[cells["n_runs"] > 1]
    if len(multi):
        print(f"Note: {len(multi)} cell(s) combine several runs (frame-weighted bias/RMSE; dof-weighted scatter)")

    def cell(setup, d, test, col):
        r = cells[(cells.setup == setup) & (cells.standoff_m == d) & (cells.test == test)]
        return float(r[col].iloc[0]) if len(r) and col in r else np.nan

    # Table Q1 (mm)
    L = ["\\begin{tabular}{ll ccc ccc}", "\\toprule",
         "& & \\multicolumn{3}{c}{Test A (mm)} & \\multicolumn{3}{c}{Test B (mm)} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
         "Setup & Standoff & Bias & $\\sigma$ & RMSE & Bias & $\\sigma$ & RMSE \\\\", "\\midrule"]
    for i, s in enumerate(setups):
        for j, d in enumerate(standoffs):
            first = f"\\multirow{{{len(standoffs)}}}{{*}}{{{LABEL.get(s, s)}}}" if j == 0 else ""
            vals = [fmt(cell(s, d, t, c)) for t in ("A", "B") for c in ("bias_mm", "sigma_cycle_mm", "rmse_mm")]
            L.append(f"{first} & {d:g}\\,m & " + " & ".join(vals) + " \\\\")
        if i < len(setups) - 1:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_q1.tex").write_text("\n".join(L) + "\n")

    # Table Q2: strictly paired. Only runs shot with the DSLR at 55 mm, where the phone and
    # the DSLR recorded the same states of the same run (same moment, same reference).
    dslr = df[df.setup == "DSLR55"].set_index("run_id")
    phone = df[(df.setup == "IPHONE5X") & (df["lens_mm"] == 55)].set_index("run_id")
    paired_ids = sorted(set(dslr.index) & set(phone.index))
    unpaired = sorted(set(dslr.index) ^ set(phone.index))
    if unpaired:
        print(f"Q2: run(s) without both cameras, left out of the comparison: {unpaired}")
    pr = []
    for rid in paired_ids:
        dd, pp = dslr.loc[rid], phone.loc[rid]
        metrics = paired_metrics(pd.read_csv(dd.states_path),pd.read_csv(pp.states_path),
                                 dd.scale_mm_per_px,pp.scale_mm_per_px,cfg["grouping"]["states_per_cycle"]-1)
        if metrics is not None:
            pr.append({"run_id":rid,"test":dd.test,"standoff_m":dd.standoff_m,**metrics})
        else:
            print(f"No common valid loading states for {rid}")
    q2 = pd.DataFrame(pr,columns=["run_id","test","standoff_m","dslr_rmse_px","phone_rmse_px","dslr_sigma_px","phone_sigma_px","dslr_bias_px","phone_bias_px","rmse_ratio","n_common_states","n_dslr_states","n_phone_states","scale_ratio_phone_dslr","dslr_rmse_mm","phone_rmse_mm","dslr_bias_mm","phone_bias_mm","rmse_ratio_mm"])
    q2.to_csv(out / "q2_paired.csv", index=False)
    L = ["\\begin{tabular}{ll ccc ccc c}", "\\toprule",
         "& & \\multicolumn{3}{c}{Canon 60D, 55\\,mm (px)} & \\multicolumn{3}{c}{iPhone 16 Pro 5$\\times$ (px)} & \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
         "Test & Standoff & Bias & $\\sigma$ & RMSE & Bias & $\\sigma$ & RMSE & RMSE ratio \\\\", "\\midrule"]
    for _, r in q2.sort_values(["test", "standoff_m"]).iterrows():
        L.append(f"{r['test']} & {r['standoff_m']:g}\\,m & " +
                 " & ".join(fmt(r[c]) for c in ("dslr_bias_px", "dslr_sigma_px", "dslr_rmse_px",
                                                 "phone_bias_px", "phone_sigma_px", "phone_rmse_px")) +
                 f" & {fmt(r['rmse_ratio'], 2)} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_q2.tex").write_text("\n".join(L) + "\n")

    # Figure Q1. Axis limits follow the data so no point is ever clipped.
    plt.rcParams.update({"font.size": 9})
    tests = [t for t in ("A", "B") if t in set(df["test"])]
    vals = cells[["rmse_mm", "sigma_cycle_mm"]].to_numpy(float)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    ymin = vals.min() / 3 if len(vals) else 1e-4
    ymax = max(vals.max() * 2 if len(vals) else 1.0, 0.05 * 10 * 1.5)
    fig, axes = plt.subplots(1, len(tests), figsize=(3.4 * len(tests), 2.9), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], tests):
        for s in setups:
            r = cells[(cells.setup == s) & (cells.test == t)].sort_values("standoff_m")
            if len(r):
                ax.plot(r["standoff_m"], r["rmse_mm"], "o-", ms=4, color=COLORS.get(s), label=PLAIN.get(s, s))
                ax.plot(r["standoff_m"], r["sigma_cycle_mm"], "o--", ms=3, mfc="none", lw=0.8, color=COLORS.get(s))
        for dd, ls in ((5, "--"), (10, ":")):
            ax.axhline(0.05 * dd, color="#B22222", lw=0.8, ls=ls)
            ax.annotate(f"allowed, {dd} mm bridge", (0.02, 0.05 * dd), xycoords=("axes fraction", "data"),
                        xytext=(0, -9), textcoords="offset points", fontsize=7, color="#B22222")
        ax.set_ylim(0, ymax)  # linear axis includes exact zero
        ax.set_xlabel("Standoff (m)")
        ax.set_title(f"Test {t}")
        ax.set_xticks(standoffs)
        ax.grid(color="#E6E6E6", lw=0.5)
    axes[0][0].set_ylabel("Error (mm): solid RMSE, dashed cycle scatter")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_q1_error_vs_standoff.pdf")
    fig.savefig(out / "fig_q1_error_vs_standoff.png", dpi=150)
    plt.close(fig)

    # Figure Q2 (paired runs only), one panel per test
    if len(q2):
        qt = [t for t in ("A", "B") if t in set(q2["test"])]
        fig, axes = plt.subplots(1, len(qt), figsize=(3.6 * len(qt), 2.9), sharey=True, squeeze=False)
        w = 0.35
        for ax, t in zip(axes[0], qt):
            g = q2[q2.test == t].sort_values("standoff_m")
            x = np.arange(len(g))
            ax.bar(x - w / 2, g["dslr_rmse_px"], w, yerr=g["dslr_sigma_px"], capsize=2, color=COLORS["DSLR55"],
                   label=PLAIN["DSLR55"])
            ax.bar(x + w / 2, g["phone_rmse_px"], w, yerr=g["phone_sigma_px"], capsize=2, color=COLORS["IPHONE5X"],
                   label=PLAIN["IPHONE5X"])
            ax.set_xticks(x)
            ax.set_xticklabels([f"{d:g} m" for d in g["standoff_m"]])
            ax.set_title(f"Test {t}, paired runs")
            ax.set_ylim(0, max(1e-6, np.nanmax(np.r_[g["dslr_rmse_px"] + g["dslr_sigma_px"].fillna(0),
                                                    g["phone_rmse_px"] + g["phone_sigma_px"].fillna(0)])) * 1.2)
        axes[0][0].set_ylabel("RMSE (px)")
        axes[0][0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "fig_q2_device_px.pdf")
        fig.savefig(out / "fig_q2_device_px.png", dpi=150)
        plt.close(fig)

    # Pixel scatter by standoff (Monte Carlo assumption check) and Monte Carlo inputs
    ps = cells[["setup", "test", "standoff_m", "sigma_state_px", "sigma_cycle_px", "rmse_px", "rel_bias"]]
    ps.to_csv(out / "pixel_scatter_by_standoff.csv", index=False)
    rows = []
    for (s,t),gt in df.groupby(["setup","test"]):
        if mc_test != "worse" and t != mc_test:
            continue
        valid = gt[np.isfinite(gt["rel_bias"]) & np.isfinite(gt["intercept_px"]) & np.isfinite(gt["sigma_state_px"]) & (gt["dof_state"] > 0)].copy()
        if valid.empty:
            print(f"No finite Monte Carlo inputs for {s} Test {t}")
            continue
        if not (valid["n_retained_cycles"] >= 2).all():
            print(f"WARNING: {s} Test {t} has runs with fewer than two retained cycles; exploratory only")
        sp = weighted(valid,"sigma_state_px","dof_state",True)
        n = len(valid)
        # preserve joint bias/offset variation (correlated coefficients) instead of cancelling signs
        samples = valid[["rel_bias","intercept_px"]].to_numpy(float)
        ref_u = pd.to_numeric(valid["reference_std_mm"],errors="coerce")
        distances = sorted(valid.standoff_m.unique().tolist())
        rows.append({"setup":s,"test":t,"n_runs":n,"rel_bias":float(samples[:,0].mean()),
                     "rel_bias_sd":float(samples[:,0].std(ddof=1)) if n>1 else 0.,
                     "offset_px":float(samples[:,1].mean()),
                     "offset_px_sd":float(samples[:,1].std(ddof=1)) if n>1 else 0.,
                     "bias_offset_cov":float(np.cov(samples.T,ddof=1)[0,1]) if n>1 else 0.,
                     "sigma_px_pooled":sp,"sigma_px_max":float(valid.sigma_state_px.max()),
                     "min_observed_tag_px":float(valid.min_tag_edge_px.min()),
                     "observed_distances_m":json.dumps(distances),
                     "reference_std_mm":float(ref_u.max()) if ref_u.notna().all() else np.nan,
                     "min_retained_cycles":int(valid.n_retained_cycles.min()),
                     "measured_mm_per_px_per_m":float((valid.scale_mm_per_px/valid.standoff_m).median()),
                     "synthetic":synthetic(cfg)})
    mc = pd.DataFrame(rows,columns=["setup","test","n_runs","rel_bias","rel_bias_sd","offset_px","offset_px_sd","bias_offset_cov","sigma_px_pooled","sigma_px_max","min_observed_tag_px","observed_distances_m","reference_std_mm","min_retained_cycles","measured_mm_per_px_per_m","synthetic"])
    mode = cfg["monte_carlo"].get("sigma_mode", "max")
    mc["sigma_px"] = mc["sigma_px_max"] if mode == "max" else mc["sigma_px_pooled"]
    mc["sigma_mode"] = mode
    mc.to_csv(out / "mc_inputs.csv", index=False)
    print("\nMonte Carlo inputs:")
    print(mc.round(5).to_string(index=False) if len(mc) else "No inputs for selected test; collect matching data or use --mc-test A for exploratory analysis")
    print("wrote", out)


if __name__ == "__main__":
    main()
