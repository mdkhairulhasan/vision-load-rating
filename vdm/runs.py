"""Run naming: <P->TEST-STANDOFF-LENS, e.g. A-2-250, B-4-55, P-A-2-250 (pilot)."""
from __future__ import annotations

import re

RUN_RE = re.compile(r"^(?P<pilot>P-)?(?P<test>[AB])-(?P<standoff>\d+(?:\.\d+)?)-(?P<lens>\d+)$", re.I)


def parse_run_id(run_id: str) -> dict:
    m = RUN_RE.match(run_id)
    if not m:
        return {"run_id": run_id, "pilot": False, "test": None, "standoff_m": None, "lens_mm": None}
    return {"run_id": run_id, "pilot": bool(m.group("pilot")), "test": m.group("test").upper(),
            "standoff_m": float(m.group("standoff")), "lens_mm": int(m.group("lens"))}


def setup_name(camera_folder: str, lens_mm: int | None) -> str:
    c = camera_folder.upper()
    if "IPHONE" in c or "PHONE" in c:
        return "IPHONE5X"
    if "DSLR" in c and lens_mm:
        return f"DSLR{lens_mm}"
    return c
