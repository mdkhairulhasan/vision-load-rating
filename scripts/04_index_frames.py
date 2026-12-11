#!/usr/bin/env python3
"""Assign every photo of a run to its cycle and state, and flag bad frames.

Folder convention: data/runs/<RUN_ID>/<CAMERA>/  with CAMERA = DSLR or IPHONE,
RUN_ID like A-2-250, B-4-55, P-A-2-250 (pilot, configured cycle count).

Grouping (first that applies)
  log   : reference.csv has a column first_<CAMERA> (first_DSLR / first_IPHONE) holding the
          first file of every state, copied from the run sheet. Grouping then follows the
          log exactly; this is the recommended method.
  time  : a pause longer than --gap seconds between shots starts a new state.
  count : every --per-state consecutive frames form one state.
With time or count, the run stops (grouping.strict) unless the number of groups and the
frames per state are exactly as expected; --force accepts it anyway.

Metadata checks
  phone : frames whose EXIF focal length is not the 5x module's are dropped; frames without
          a focal length are dropped, and if none has one the run stops
          (--allow-missing-exif to override, e.g. for TIFFs exported without metadata).
  DSLR  : frames with wrong absolute focal length or missing metadata are dropped.

Open the CSV afterwards and check it: set use=0 for any frame to drop, or fix a cycle/state.

Example:
    python scripts/04_index_frames.py data/runs/A-2-250/DSLR
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import re
import numpy as np
import pandas as pd

from vdm.config import load_config
from vdm.imageio import list_images
from vdm.exif import read_exif
from vdm.runs import parse_run_id, setup_name
from vdm.validation import validate_keys, expected_keys, focal_problem, run_info, synthetic


def _trailing_int(s: str):
    m = re.search(r"(\d+)\D*$", Path(str(s)).stem)
    return int(m.group(1)) if m else None


def _find_file(df: pd.DataFrame, key) -> int:
    """Row index of the file named in the log (full name, stem, or just its number)."""
    k = str(key).strip()
    stems = df["file"].map(lambda f: Path(f).stem)
    hit = df.index[(df["file"] == k) | (stems == k) | (stems == Path(k).stem)]
    if len(hit) == 1:
        return int(hit[0])
    n = _trailing_int(k)
    if n is not None:
        hit = df.index[df["file"].map(_trailing_int) == n]
        if len(hit) == 1:
            return int(hit[0])
    raise SystemExit(f"Log file '{key}' matches {len(hit)} images; type the full file name")


def group_from_log(df: pd.DataFrame, log: pd.DataFrame, col: str, expected=None) -> pd.DataFrame:
    validate_keys(log, expected)
    if col not in log or log[col].isna().any() or log[col].astype(str).str.strip().eq("").any():
        raise ValueError(f"Incomplete {col} log; every state needs its first filename")
    log = log[["cycle", "state", col]].sort_values(["cycle", "state"]).reset_index(drop=True)
    log["idx"] = [_find_file(df, v) for v in log[col]]
    if not log["idx"].is_monotonic_increasing or log["idx"].duplicated().any():
        raise SystemExit(f"{col} is not in shooting order:\n{log.to_string(index=False)}")
    df["cycle"] = 0
    df["state"] = -1
    for i, r in log.iterrows():
        end = log["idx"].iloc[i + 1] if i + 1 < len(log) else len(df)
        df.loc[r["idx"]:end - 1, ["cycle", "state"]] = [int(r["cycle"]), int(r["state"])]
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--config", default=None)
    ap.add_argument("--method", choices=["log", "time", "count"], default=None)
    ap.add_argument("--reference", default=None, help="default <run folder>/reference.csv")
    ap.add_argument("--gap", type=float, default=None, help="seconds; pause that starts a new state")
    ap.add_argument("--per-state", type=int, default=None)
    ap.add_argument("--states-per-cycle", type=int, default=None)
    ap.add_argument("--cycles", type=int, default=None, help="default: config cycles or pilot_cycles")
    ap.add_argument("--nominal", type=float, nargs="*", default=None, help="nominal mm per state")
    ap.add_argument("--iphone", action="store_true", help="force the phone focal-length check")
    ap.add_argument("--allow-missing-exif", action="store_true")
    ap.add_argument("--force", action="store_true", help="accept an unexpected grouping (not recommended)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--overwrite", action="store_true", help="explicitly replace an existing frame index")
    a = ap.parse_args()
    cfg = load_config(a.config)
    gcfg = cfg["grouping"]
    folder = Path(a.folder).resolve()
    info = run_info(folder.parent.name, cfg)
    gap = a.gap if a.gap is not None else gcfg["gap_s"]
    per_state = a.per_state or gcfg["frames_per_state"]
    spc = a.states_per_cycle or gcfg["states_per_cycle"]
    cycles = a.cycles or (gcfg.get("pilot_cycles", gcfg["cycles"]) if info["pilot"] else gcfg["cycles"])
    nominal = a.nominal or gcfg["nominal_mm"]
    strict = gcfg.get("strict", True) and not a.force
    if len(nominal) != spc:
        raise SystemExit(f"nominal has {len(nominal)} values but states_per_cycle = {spc}")

    files = list_images(folder)
    if not files:
        raise SystemExit(f"No images in {folder}")
    ex = read_exif(files)
    df = pd.DataFrame({
        "file": [p.name for p in files],
        "path": [str(p) for p in files],
        "time": [ex[p.name]["time"] for p in files],
        "time_source": [ex[p.name]["source"] for p in files],
        "focal_mm": [ex[p.name]["focal_mm"] for p in files],
        "model": [ex[p.name]["model"] for p in files],
    })
    df = df.sort_values(["time", "file"]).reset_index(drop=True)
    # Missing capture times can be reordered by file copies; for log mode use explicit
    # filename ordering when all times are unavailable, and refuse mixed time sources.
    if df["time_source"].eq("mtime").all():
        df = df.sort_values("file").reset_index(drop=True)
    elif df["time_source"].eq("mtime").any() and not synthetic(cfg):
        raise SystemExit("Mixed missing capture times; restore original EXIF or manually verify filename ordering")

    cam = folder.name.upper()
    ref_path = Path(a.reference) if a.reference else folder.parent / "reference.csv"
    log = pd.read_csv(ref_path) if ref_path.exists() else None
    log_col = f"first_{cam}"
    has_log = log is not None and log_col in log and log[log_col].notna().any()
    method = a.method or ("log" if has_log else gcfg["method"])
    if method == "log" and not has_log:
        raise SystemExit(f"--method log needs a {log_col} column in {ref_path}")

    df["use"] = 1
    df["note"] = ""
    expected = spc * cycles
    if method == "log":
        df = group_from_log(df, log, log_col, expected_keys(range(1, cycles+1), spc))
        sizes = df[df.state >= 0].groupby(["cycle", "state"]).size()
        if (sizes != per_state).any():
            if strict:
                raise SystemExit(f"Grouping problem: unexpected logged state counts {sizes[sizes != per_state].to_dict()}; verify log or use --force for documented deviations")
            print("WARNING: logged state counts differ from plan; verify before processing")
        pre = df["state"] < 0
        df.loc[pre, ["use", "note"]] = [0, "before the first logged state"]
        print(f"Grouping from the log ({log_col}); {int(pre.sum())} earlier frame(s) ignored")
    else:
        if method == "time":
            if (df["time_source"] == "mtime").any():
                print("Warning: some files have no EXIF time; file modification times used.")
            df["group"] = (df["time"].diff().fillna(0) > gap).cumsum()
        else:
            df = df.sort_values("file").reset_index(drop=True)
            df["group"] = np.arange(len(df)) // per_state
        sizes = df.groupby("group").size()
        problems = []
        if len(sizes) != expected:
            problems.append(f"{len(sizes)} groups found, {expected} expected ({cycles} cycles x {spc} states)")
        odd = sizes[sizes != per_state]
        if len(odd):
            problems.append(f"groups with other than {per_state} frames: {odd.to_dict()}")
        if problems:
            msg = "Grouping problem: " + "; ".join(problems)
            if strict:
                raise SystemExit(msg + f"\nA wrong grouping would pair photos with the wrong reference. "
                                 f"Fill {log_col} in {ref_path} from the run sheet (recommended), "
                                 "or check the photos and rerun with --force.")
            print("Warning (forced): " + msg)
        df["cycle"] = df["group"] // spc + 1
        df["state"] = df["group"] % spc
        df.loc[df["group"] >= expected, ["use", "note"]] = [0, "extra group"]
    ok_state = df["state"] >= 0
    df["nominal_mm"] = np.nan
    df.loc[ok_state, "nominal_mm"] = [nominal[int(s)] for s in df.loc[ok_state, "state"]]

    setup = setup_name(cam, info["lens_mm"])
    if setup not in cfg["cameras"]:
        raise SystemExit(f"Unknown camera folder: {cam}")
    allow = a.allow_missing_exif
    for i, r in df.iterrows():
        if not r["use"]:
            continue
        problem = focal_problem(r.to_dict(), setup, cfg, allow)
        if problem:
            df.loc[i, ["use", "note"]] = [0, problem]
    if not df["use"].any():
        raise SystemExit("No usable frames after focal length / camera checks")
    df["metadata_override"] = bool(allow)
    if allow:
        print("WARNING: missing metadata override; document independent lens verification")
    out = Path(a.out) if a.out else Path("results/runs") / folder.parent.name / folder.name / "frames.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; preserve manual edits or explicitly use --overwrite")
    df.to_csv(out, index=False)
    for name in ("track.csv", "track_meta.json", "analysis.json", "states.csv"):
        out.with_name(name).unlink(missing_ok=True)
    used = df[df["state"] >= 0]
    summary = used.groupby(["cycle", "state"]).agg(frames=("file", "size"), used=("use", "sum"),
                                                   first=("file", "first"), nominal=("nominal_mm", "first")).reset_index()
    print(summary.to_string(index=False))
    short = summary[summary["used"] < per_state]
    if len(short):
        print(f"Note: {len(short)} state(s) with fewer than {per_state} usable frames")
    print("wrote", out)


if __name__ == "__main__":
    main()
