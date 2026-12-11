"""Error metrics (terminology after the GUM: bias = systematic, scatter = random)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def run_metrics(df: pd.DataFrame, err_col: str = "err_mm", scale_mm_per_px: float | None = None) -> dict:
    """Metrics for one run and camera.

    df needs columns cycle, state, ref_mm, disp_mm and err_col; rows are frames of
    the measured states (zero states excluded by the caller).
    """
    out: dict = {}
    e = df[err_col].to_numpy(float)
    out["n_frames"] = int(len(e))
    out["n_states"] = int(df.groupby(["cycle", "state"]).ngroups)
    out["bias_mm"] = float(np.mean(e)) if len(e) else float("nan")
    out["rmse_mm"] = float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan")
    out["max_abs_err_mm"] = float(np.max(np.abs(e))) if len(e) else float("nan")
    # frame-to-frame scatter: pooled within-state standard deviation
    g = df.groupby(["cycle", "state"])[err_col]
    v = g.var(ddof=1).dropna()
    df_frame = g.size().reindex(v.index)-1
    out["dof_frame"] = int(df_frame.sum())
    out["sigma_frame_mm"] = float(np.sqrt(np.average(v, weights=df_frame))) if len(v) else float("nan")
    # cycle-to-cycle scatter: std across cycles of the state-mean error, pooled over states
    sm = g.mean().reset_index()
    vc = sm.groupby("state")[err_col].var(ddof=1).dropna()
    df_cycle = sm.groupby("state").size().reindex(vc.index)-1
    out["dof_cycle"] = int(df_cycle.sum())
    out["sigma_cycle_mm"] = float(np.sqrt(np.average(vc, weights=df_cycle))) if len(vc) else float("nan")
    # relative bias from the regression of camera on reference (state means)
    st = df.groupby(["cycle", "state"]).agg(ref=("ref_mm", "mean"), cam=("disp_mm", "mean")).reset_index()
    if st["ref"].nunique() >= 2:
        slope, intercept = np.polyfit(st["ref"], st["cam"], 1)
        out["slope"] = float(slope)
        out["intercept_mm"] = float(intercept)
        out["rel_bias"] = float(slope - 1.0)
        # scatter of the state-mean readings about that line: the random part of one
        # state's reading after the linear (systematic) part is removed. Feeds the Monte Carlo.
        res = st["cam"] - (slope * st["ref"] + intercept)
        dof = len(st) - 2
        out["sigma_state_mm"] = float(np.sqrt(np.sum(res ** 2) / dof)) if dof > 0 else float("nan")
        out["n_state_means"] = int(len(st))
        out["dof_state"] = max(0, len(st)-2)
    else:
        out["slope"] = out["intercept_mm"] = out["rel_bias"] = out["sigma_state_mm"] = float("nan")
        out["n_state_means"] = int(len(st))
        out["dof_state"] = max(0, len(st)-2)
    if scale_mm_per_px:
        for k in ["bias", "rmse", "max_abs_err", "sigma_frame", "sigma_cycle", "sigma_state"]:
            out[f"{k}_px"] = out[f"{k}_mm"] / scale_mm_per_px
        out["intercept_px"] = out["intercept_mm"] / scale_mm_per_px
    return out
