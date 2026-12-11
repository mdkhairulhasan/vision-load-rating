"""Capture time, focal length and model from image metadata.

Uses exiftool when installed (fast, reads CR2 and Apple DNG), otherwise exifread,
otherwise the file modification time.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path


def _parse_dt(s: str | None, subsec: str | None = None) -> float | None:
    if not s:
        return None
    s = str(s).strip()
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(s[:19], fmt)
            t = dt.timestamp()
            if subsec:
                digits = "".join(ch for ch in str(subsec) if ch.isdigit())
                if digits:
                    t += float("0." + digits)
            return t
        except ValueError:
            continue
    return None


def read_exif(paths: list[Path]) -> dict[str, dict]:
    """Return {filename: {time, focal_mm, model, lens, source}} for each path."""
    out: dict[str, dict] = {}
    paths = [Path(p) for p in paths]
    if shutil.which("exiftool") and paths:
        chunk = 200
        for i in range(0, len(paths), chunk):
            part = paths[i:i + chunk]
            cmd = ["exiftool", "-j", "-n", "-DateTimeOriginal", "-SubSecTimeOriginal", "-FocalLength",
                   "-Model", "-LensModel"] + [str(p) for p in part]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                for d in json.loads(res.stdout or "[]"):
                    name = Path(d.get("SourceFile", "")).name
                    out[name] = {
                        "time": _parse_dt(d.get("DateTimeOriginal"), d.get("SubSecTimeOriginal")),
                        "focal_mm": float(d["FocalLength"]) if d.get("FocalLength") not in (None, "") else None,
                        "model": d.get("Model"),
                        "lens": d.get("LensModel"),
                        "source": "exiftool",
                    }
            except Exception:
                pass
    for p in paths:
        if p.name in out and out[p.name]["time"] is not None and out[p.name]["focal_mm"] is not None:
            continue
        rec = {"time": None, "focal_mm": None, "model": None, "lens": None, "source": "mtime"}
        try:
            import exifread
            with open(p, "rb") as f:
                tags = exifread.process_file(f, details=False)
            dt = tags.get("EXIF DateTimeOriginal")
            ss = tags.get("EXIF SubSecTimeOriginal")
            fl = tags.get("EXIF FocalLength")
            rec["time"] = _parse_dt(str(dt) if dt else None, str(ss) if ss else None)
            if fl:
                v = fl.values[0]
                rec["focal_mm"] = float(v.num) / float(v.den) if hasattr(v, "num") else float(v)
            rec["model"] = str(tags.get("Image Model")) if tags.get("Image Model") else None
            rec["lens"] = str(tags.get("EXIF LensModel")) if tags.get("EXIF LensModel") else None
            if rec["time"] is not None:
                rec["source"] = "exifread"
        except Exception:
            pass
        old = out.get(p.name, {})
        for key in ("time", "focal_mm", "model", "lens"):
            if old.get(key) is not None:
                rec[key] = old[key]
        if old.get("time") is not None:
            rec["source"] = old["source"]
        if rec["time"] is None:
            rec["time"] = p.stat().st_mtime
            rec["source"] = "mtime"
        out[p.name] = rec
    return out
