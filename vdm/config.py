"""Project configuration (YAML)."""
from __future__ import annotations

from pathlib import Path
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "project.yaml"


def load_config(path: str | Path | None = None) -> dict:
    """Load the project YAML. Integer-like keys of tags.edge_mm are normalised to int."""
    p = Path(path) if path else DEFAULT_CONFIG
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    edges = cfg.get("tags", {}).get("edge_mm", {})
    cfg["tags"]["edge_mm"] = {int(k): float(v) for k, v in edges.items()}
    cfg["_path"] = str(p)
    return cfg


def tag_edge_mm(cfg: dict, tag_id: int, test: str | None = None) -> float:
    """Caliper edge of a tag; for the moving tag, a per-test value overrides when given."""
    t = cfg["tags"]
    if test and int(tag_id) == int(t["moving_id"]):
        v = (t.get("moving_edge_by_test") or {}).get(str(test).upper())
        if v:
            return float(v)
    try:
        return cfg["tags"]["edge_mm"][int(tag_id)]
    except KeyError as e:
        raise KeyError(f"tags.edge_mm has no entry for tag {tag_id}; add the caliper value to the config") from e


def board_spec(cfg: dict, name: str) -> dict:
    try:
        return cfg["boards"][name]
    except KeyError as e:
        raise KeyError(f"Board '{name}' not in config boards: {list(cfg['boards'])}") from e


def camera_spec(cfg: dict, name: str) -> dict:
    try:
        return cfg["cameras"][name]
    except KeyError as e:
        raise KeyError(f"Camera '{name}' not in config cameras: {list(cfg['cameras'])}") from e


def nominal_mm_per_px(cfg: dict, camera: str, standoff_m: float) -> float:
    c = camera_spec(cfg, camera)
    return c["pixel_um"] * 1e-3 * standoff_m * 1000.0 / c["focal_mm"]
