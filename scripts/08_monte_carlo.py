#!/usr/bin/env python3
"""Monte Carlo: propagate measured camera error into the load-tested rating; build the
specification chart (farthest standoff that keeps the rating within +-5% in >= 95% of tests).

Model (paper Sec. 3.3), one simulated load test per draw:
    b       ~ N(rel_bias, rel_bias_sd^2)          systematic scale error of that test (bias_mode sample)
    reading = delta * (1 + b) + offset_px * mm_per_px(d) + eps,   eps ~ N(0, (sigma_px * mm_per_px(d))^2)
    R_hat   = R_true * delta / reading
    RF_T    = RF_C * (1 + K_b * (R_hat - 1))
mm_per_px(d) = pixel size * d / focal length. sigma_px is the scatter of state readings about
the fitted line; it is assumed constant in pixels with distance
(check results/summary/pixel_scatter_by_standoff.csv).
A nonpositive or nonfinite reading is invalid; valid posting reversals and invalid
readings are separate outcomes. Both representative and worst-sensitivity scenarios
are evaluated; resolution screening does not establish field validation.

Examples:
    python scripts/08_monte_carlo.py                          # uses results/summary/mc_inputs.csv
    python scripts/08_monte_carlo.py --manual DSLR250:0.002:0.05 IPHONE5X:-0.004:0.08:0.003
    (SETUP:rel_bias:sigma_px[:rel_bias_sd[:offset_px]])
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from vdm.validation import synthetic
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vdm.config import load_config, camera_spec

PLAIN = {"DSLR250": "DSLR 250 mm", "DSLR55": "DSLR 55 mm", "IPHONE5X": "iPhone 5x"}
LABEL = {"DSLR250": "Canon 60D, 250\\,mm", "DSLR55": "Canon 60D, 55\\,mm", "IPHONE5X": "iPhone 16 Pro 5$\\times$"}
COLORS = {"DSLR250": "#262626", "DSLR55": "#E0A800", "IPHONE5X": "#8C8C8C"}


def simulate(delta,b,b_sd,offset_px,sigma_px,mmpx,mc,z,zb,offset_sd=0.,cov=0.,zo=None,ref_std=0.,zr=None):
    """Unconditional probabilities: within, true decision flip, invalid, true rating.
    Joint run-to-run coefficient spread; optional extra reference uncertainty is a
    conservative sensitivity scenario, not a deconvolution of measured camera error.
    """
    mmpx=np.asarray(mmpx,float)
    if min(delta,mc["RF_C"],mc["R_true"])<=0 or not 0<=mc["K_b"]<=1 or min(b_sd,offset_sd,sigma_px,ref_std)<0:
        raise ValueError("Invalid simulation parameters")
    if not np.isfinite([delta,b,b_sd,offset_px,sigma_px,offset_sd,cov,ref_std]).all():
        raise ValueError("Nonfinite simulation parameters")
    if abs(cov)>b_sd*offset_sd+1e-12:
        raise ValueError("Invalid bias/offset covariance")
    if zo is None: zo=np.zeros_like(z)
    if zr is None: zr=np.zeros_like(z)
    bd=b+b_sd*zb
    co=cov/b_sd if b_sd else 0.
    ad=offset_px+co*zb+np.sqrt(max(0,offset_sd**2-co**2))*zo
    rf_true=mc["RF_C"]*(1+mc["K_b"]*(mc["R_true"]-1))
    reading=delta*(1+bd)[None,:]+mmpx[:,None]*(ad[None,:]+sigma_px*z[None,:])+ref_std*zr[None,:]
    valid=np.isfinite(reading)&(reading>0)
    with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
        rf=mc["RF_C"]*(1+mc["K_b"]*(mc["R_true"]*delta/reading-1))
    valid &= np.isfinite(rf)
    within=valid & (np.abs(rf/rf_true-1)<=mc["tolerance"])
    flip=valid & ((rf>=1)!=(rf_true>=1))
    return within.mean(axis=1),flip.mean(axis=1),1-valid.mean(axis=1),rf_true


def passing_intervals(d, mask):
    """All contiguous passing grid intervals; no monotonicity assumption."""
    idx=np.flatnonzero(mask)
    if not len(idx): return []
    return [[float(d[g[0]]),float(d[g[-1]])] for g in np.split(idx,np.where(np.diff(idx)>1)[0]+1)]


def max_pass(d,mask):
    return float(d[mask].max()) if np.any(mask) else None


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs",default="results/summary/mc_inputs.csv")
    ap.add_argument("--manual",nargs="*",help="SETUP:b:sigma_px[:b_sd[:offset_px]] (illustrative only)")
    ap.add_argument("--use-max-sigma",action="store_true")
    ap.add_argument("--bias-mode",choices=["sample","fixed"])
    ap.add_argument("--config")
    ap.add_argument("--out",default="results/summary")
    a=ap.parse_args(); cfg=load_config(a.config); mc=cfg["monte_carlo"]
    if a.manual:
        rows=[]
        for e in a.manual:
            f=e.split(":")
            rows.append(dict(setup=f[0],rel_bias=float(f[1]),sigma_px=float(f[2]),rel_bias_sd=float(f[3]) if len(f)>3 else 0.,offset_px=float(f[4]) if len(f)>4 else 0.,test="manual"))
        inp=pd.DataFrame(rows)
    else:
        inp=pd.read_csv(a.inputs)
        if inp.empty: raise SystemExit("No Monte Carlo inputs for selected test")
        if "synthetic" not in inp or not inp.synthetic.astype(str).str.lower().eq(str(synthetic(cfg)).lower()).all():
            raise SystemExit("Legacy or synthetic/lab-mismatched MC inputs; rerun summary")
        if a.use_max_sigma: inp["sigma_px"]=inp["sigma_px_max"]
    d=np.arange(mc["standoff_min_m"],mc["standoff_max_m"]+1e-9,mc["standoff_step_m"])
    if len(d)==0 or d.min()<=0 or not 0<mc["p_target"]<=1 or not 0<mc["tolerance"]<1:
        raise SystemExit("Invalid distance grid or tolerance")
    rng=np.random.default_rng(mc.get("seed",1))
    z,zb,zo,zr=rng.standard_normal((4,int(mc["n_sim"])))
    for col in ("rel_bias_sd","offset_px","offset_px_sd","bias_offset_cov"):
        if col not in inp: inp[col]=0.
        if not np.isfinite(inp[col]).all(): raise SystemExit(f"Invalid {col}")
    if (a.bias_mode or mc.get("bias_mode","sample"))=="fixed": inp[["rel_bias_sd","offset_px_sd","bias_offset_cov"]]=0.
    if inp.duplicated(["setup","test"]).any(): raise SystemExit("Duplicate MC input rows")
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    all_curves=[]; all_specs=[]
    for scenario,case in [("representative",dict(mc)),("worst_sensitivity",dict(mc,K_b=1.))]:
        curves=[]; specs=[]
        for _,r in inp.iterrows():
            c=camera_spec(cfg,r.setup)
            nominal=c["pixel_um"]/c["focal_mm"]
            slope=float(r.get("measured_mm_per_px_per_m",nominal))
            if not np.isfinite(slope) or slope<=0: raise SystemExit("Invalid measured scale")
            mmpx=slope*d
            # Conservative resolution bound based on the smallest observed tag. This
            # is NOT a measured universal detector threshold. No manual-run validation.
            threshold=mc.get("min_validated_tag_px")
            if threshold is None: threshold=r.get("min_observed_tag_px",np.nan)
            threshold=float(threshold) if threshold is not None else np.nan
            physical_edge=min(float(cfg["tags"]["edge_mm"][cfg["tags"]["fixed_id"]]),float(cfg["tags"].get("moving_edge_by_test",{}).get(r.test) or cfg["tags"]["edge_mm"][cfg["tags"]["moving_id"]]))
            tag_px=physical_edge/mmpx
            resolution_ok=np.isfinite(threshold)&(threshold>0)&(tag_px>=threshold)&(not bool(a.manual))
            observed=json.loads(r.get("observed_distances_m","[]"))
            observed_ok=np.isclose(d[:,None],np.asarray(observed,float)[None,:],atol=1e-8).any(axis=1) if observed else np.zeros(len(d),bool)
            # Unknown reference uncertainty is not silently treated as measured zero.
            u=r.get("reference_std_mm",np.nan)
            known=bool(pd.notna(u) and np.isfinite(float(u)) and float(u)>=0)
            row=dict(setup=r.setup,test=r.test,scenario=scenario,rel_bias=r.rel_bias,rel_bias_sd=r.rel_bias_sd,offset_px=r.offset_px,offset_px_sd=r.offset_px_sd,sigma_px=r.sigma_px,mm_per_px_at_4m=4*slope,tag_threshold_px=threshold,reference_uncertainty_known=known,reference_std_mm=float(u) if known else np.nan,illustrative=bool(a.manual) or synthetic(cfg),n_runs=r.get("n_runs",0),min_retained_cycles=r.get("min_retained_cycles",0))
            for delta in mc["deflections_mm"]:
                args=(float(delta),r.rel_bias,r.rel_bias_sd,r.offset_px,r.sigma_px,mmpx,case,z,zb,r.offset_px_sd,r.bias_offset_cov,zo)
                p,pf,pi,rf=simulate(*args)
                extra=simulate(*args,ref_std=float(u),zr=zr)[0] if known else np.full(len(d),np.nan)
                # Primary chart uses measured combined residual; additional independent
                # reference error can double-count it, so report as sensitivity only.
                good=p>=mc["p_target"]
                gated=good&resolution_ok
                for i,dd in enumerate(d):
                    curves.append(dict(setup=r.setup,test=r.test,scenario=scenario,delta_mm=delta,standoff_m=dd,p_within=p[i],p_flip=pf[i],p_invalid=pi[i],p_unsuccessful_decision=pf[i]+pi[i],p_within_extra_reference=extra[i],tag_px=tag_px[i],resolution_ok=bool(resolution_ok[i]),observed_standoff=bool(observed_ok[i]),rf_true=rf))
                row[f"max_standoff_m_delta{delta:g}"]=max_pass(d,gated)
                row[f"theoretical_max_m_delta{delta:g}"]=max_pass(d,good)
                row[f"observed_passing_max_m_delta{delta:g}"]=max_pass(d,gated&observed_ok)
                row[f"passing_intervals_m_delta{delta:g}"]=json.dumps(passing_intervals(d,gated))
                row[f"theoretical_intervals_m_delta{delta:g}"]=json.dumps(passing_intervals(d,good))
            specs.append(row)
        cur=pd.DataFrame(curves); sp=pd.DataFrame(specs)
        suffix="" if scenario=="representative" else "_worst_sensitivity"
        cur.to_csv(out/f"mc_curves{suffix}.csv",index=False); sp.to_csv(out/f"spec_chart{suffix}.csv",index=False)
        all_curves.append(cur);all_specs.append(sp)
        # Primary table is resolution-screened, not field validated; dash means none.
        dl=mc["deflections_mm"]
        L=[r"\begin{tabular}{ll"+"c"*len(dl)+"}",r"\toprule", "Setup & Test & "+" & ".join(f"{x:g} mm" for x in dl)+" "+chr(92)*2,r"\midrule"]
        for _,r in sp.iterrows():
            vals=[r[f"max_standoff_m_delta{x:g}"] for x in dl]
            L.append(f"{LABEL.get(r.setup,r.setup)} & {r.test} & "+" & ".join("--" if pd.isna(v) else f"{v:g}" for v in vals)+" "+chr(92)*2)
        L.extend([r"\bottomrule",r"\end{tabular}"])
        (out/f"spec_chart{suffix}.tex").write_text("\n".join(L)+"\n")
        fig,axes=plt.subplots(1,len(dl),figsize=(3.4*len(dl),3),sharey=True,squeeze=False)
        for ax,delta in zip(axes[0],dl):
            for (s,t),g in cur[cur.delta_mm==delta].groupby(["setup","test"]):
                ax.plot(g.standoff_m,g.p_within,ls="--",color=COLORS.get(s),label=f"{PLAIN.get(s,s)} ({t})")
                ax.plot(g.standoff_m,g.p_within.where(g.resolution_ok),color=COLORS.get(s))
            ax.axhline(mc["p_target"],color="red",lw=.8,ls=":");ax.set(xlabel="Standoff (m)",title=f"Deflection {delta:g} mm",ylim=(0,1.02));ax.grid(alpha=.2)
        axes[0][0].set_ylabel("P(rating within tolerance)");axes[0][0].legend(fontsize=6)
        fig.suptitle(f"{scenario}: dashed = unconstrained model; solid = tag-size screened",fontsize=9)
        fig.tight_layout();fig.savefig(out/f"fig_q3_monte_carlo{suffix}.pdf");fig.savefig(out/f"fig_q3_monte_carlo{suffix}.png",dpi=150);plt.close(fig)
    pd.concat(all_curves).to_csv(out/"mc_curves_all.csv",index=False)
    pd.concat(all_specs).to_csv(out/"spec_chart_all.csv",index=False)
    print("Wrote both rating scenarios. Model predictions only; tag-size screening is not field validation.")
    if not all_specs[0].reference_uncertainty_known.all(): print("WARNING: reference uncertainty not supplied; extra-reference sensitivity unavailable.")

if __name__=="__main__": main()
