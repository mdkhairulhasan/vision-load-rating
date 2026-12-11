"""Fail-closed production checks; synthetic_mode is ONLY for the generated test fixtures."""
import re
import numpy as np
import pandas as pd
from .config import camera_spec
from .runs import parse_run_id, setup_name


def synthetic(cfg):
    return bool(cfg.get("validation", {}).get("synthetic_mode", False))


def run_info(run_id, cfg):
    info = parse_run_id(run_id)
    if info["test"] is None or info["lens_mm"] not in (55, 250) or not info["standoff_m"] > 0:
        raise ValueError(f"Invalid run ID: {run_id}")
    return info


def expected_keys(cycles, spc):
    return {(int(c), s) for c in cycles for s in range(spc)}


def validate_keys(df, expected=None):
    if not {"cycle", "state"}.issubset(df):
        raise ValueError("Missing cycle/state columns")
    for col in ("cycle", "state"):
        x = pd.to_numeric(df[col], errors="coerce")
        if not np.isfinite(x).all() or not (x == np.floor(x)).all():
            raise ValueError(f"Invalid {col} values")
    if df.duplicated(["cycle", "state"]).any():
        raise ValueError("Duplicate reference cycle/state rows")
    actual = set(map(tuple, df[["cycle", "state"]].astype(int).to_numpy()))
    if expected is not None and actual != expected:
        raise ValueError(f"Incomplete or unexpected cycle/state log: missing {sorted(expected-actual)}, extra {sorted(actual-expected)}")
    return actual


def focal_problem(rec, setup, cfg, allow_missing=False):
    if synthetic(cfg):
        return ""
    f = rec.get("focal_mm")
    if f is None or not np.isfinite(float(f)) or float(f) <= 0:
        return "" if allow_missing else "missing/invalid focal-length EXIF"
    spec = camera_spec(cfg, setup)
    target = spec["focal_mm"]
    tol = cfg["iphone"]["focal_tol_mm"] if setup == "IPHONE5X" else spec.get("focal_tol_mm", cfg["dslr"]["focal_jump_mm"])
    if abs(float(f)-target) > tol:
        return f"wrong focal length {f} mm (expected {target} +/- {tol})"
    model = str(rec.get("model") or "").lower()
    if model in ("nan", "none", "<na>"):
        model = ""
    if model and ((setup == "IPHONE5X" and "iphone 16 pro" not in model) or
                  (setup.startswith("DSLR") and "60d" not in model)):
        return f"unexpected camera model: {model}"
    return ""


def calibration_identity(folder, camera, standoff, cfg):
    m = re.fullmatch(r"(DSLR250|DSLR55|IPHONE5X)_(\d+(?:\.\d+)?)m", folder)
    if m:
        if camera and camera != m[1]:
            raise ValueError("Camera argument disagrees with calibration folder")
        if standoff is not None and abs(standoff-float(m[2])) > 1e-6:
            raise ValueError("Standoff argument disagrees with calibration folder")
        camera, standoff = m[1], float(m[2])
    if not synthetic(cfg) and (camera not in cfg["cameras"] or standoff is None or standoff <= 0):
        raise ValueError("Name the folder CAMERA_2m (etc.) or supply --camera and --standoff")
    return camera, standoff
