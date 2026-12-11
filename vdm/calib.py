"""ChArUco calibration board (AprilTag 36h11 dictionary) and intrinsic calibration."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
import numpy as np
import cv2

from .tags import get_dictionary

MODELS = {
    # k1, k2, p1, p2, k3 all free
    "full": 0,
    # k1, k2 only; square pixels
    "simple": cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_ASPECT_RATIO,
    # telephoto: also hold the principal point at the image centre (narrow fields of view
    # cannot separate it from the pose)
    "tele": cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_ASPECT_RATIO
            | cv2.CALIB_FIX_PRINCIPAL_POINT,
}


def make_board(spec: dict) -> cv2.aruco.CharucoBoard:
    """spec: squares_x, squares_y, square_mm, marker_mm (as printed and measured)."""
    return cv2.aruco.CharucoBoard((int(spec["squares_x"]), int(spec["squares_y"])),
                                  float(spec["square_mm"]), float(spec["marker_mm"]), get_dictionary())


def board_xy_scale(spec: dict) -> np.ndarray:
    """Physical/nominal scale per axis; optional measured full pattern dimensions.

    The OpenCV board retains its original square layout and marker IDs for detection.
    A uniformly stretched/compressed print is handled by mapping the matched 3-D
    chessboard coordinates into the measured physical plane before fitting.
    """
    nominal = np.array([int(spec["squares_x"]) * float(spec["square_mm"]),
                        int(spec["squares_y"]) * float(spec["square_mm"])])
    measured = np.array([float(spec.get("measured_width_mm", nominal[0])),
                         float(spec.get("measured_height_mm", nominal[1]))])
    if not np.isfinite(nominal).all() or not np.isfinite(measured).all() or min(nominal) <= 0 or min(measured) <= 0:
        raise ValueError("Board dimensions must be finite and positive")
    return measured / nominal


class BoardDetector:
    def __init__(self, board: cv2.aruco.CharucoBoard, min_corners: int = 8, spec: dict | None = None):
        self.board = board
        self.min_corners = min_corners
        self.xy_scale = board_xy_scale(spec) if spec is not None else np.ones(2)
        dp = cv2.aruco.DetectorParameters()
        dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        cp = cv2.aruco.CharucoParameters()
        self._det = cv2.aruco.CharucoDetector(board, cp, dp)
        self._crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)

    def detect(self, gray: np.ndarray):
        """Return (object_points (N,3) mm, image_points (N,2) px) or None."""
        ch_corners, ch_ids, _, _ = self._det.detectBoard(gray)
        if ch_ids is None or len(ch_ids) < self.min_corners:
            return None
        ch_corners = cv2.cornerSubPix(gray, ch_corners.astype(np.float32), (5, 5), (-1, -1), self._crit)
        obj, img = self.board.matchImagePoints(ch_corners, ch_ids)
        if obj is None or len(obj) < self.min_corners:
            return None
        obj = obj.reshape(-1, 3).astype(np.float32).copy()
        obj[:, :2] *= self.xy_scale
        return obj, img.reshape(-1, 2).astype(np.float32)


def calibrate(obj_list, img_list, image_size, model="full", K_guess=None, reject_factor=2.5,
              min_views=8):
    """Calibrate with optional one-pass outlier-view rejection.

    Returns dict with K, dist, rms, per-view errors, kept indices and standard deviations.
    """
    flags = MODELS[model]
    K0 = None
    if K_guess is not None:
        K0 = np.array(K_guess, dtype=np.float64)
        flags |= cv2.CALIB_USE_INTRINSIC_GUESS
    elif flags & (cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO):
        w, h = image_size
        f0 = max(w, h)
        K0 = np.array([[f0, 0, (w - 1) / 2], [0, f0, (h - 1) / 2], [0, 0, 1]], dtype=np.float64)
        flags |= cv2.CALIB_USE_INTRINSIC_GUESS
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-10)

    def run(idx):
        res = cv2.calibrateCameraExtended([obj_list[i] for i in idx], [img_list[i] for i in idx],
                                          tuple(image_size), None if K0 is None else K0.copy(), None,
                                          flags=flags, criteria=crit)
        rms, K, dist, rvecs, tvecs, std_int, std_ext, per_view = res
        return rms, K, dist, rvecs, tvecs, std_int.ravel(), per_view.ravel()

    idx = list(range(len(obj_list)))
    if len(idx) < max(3, min_views):
        raise RuntimeError(f"Only {len(idx)} usable views; need at least {min_views}")
    rms, K, dist, rvecs, tvecs, std_int, pv = run(idx)
    rejected = []
    med = float(np.median(pv))
    bad = [i for i, e in zip(idx, pv) if e > reject_factor * med and e > 0.1]
    if bad and len(idx) - len(bad) >= max(min_views, 3):
        rejected = bad
        idx = [i for i in idx if i not in bad]
        rms, K, dist, rvecs, tvecs, std_int, pv = run(idx)
    return {
        "K": K, "dist": dist.ravel(), "rms": float(rms), "per_view": pv, "kept": idx,
        "rejected": rejected, "std_intrinsics": std_int, "rvecs": rvecs, "tvecs": tvecs,
        "flags_model": model,
    }


def save_calibration(path, result, image_size, files, board_name, board_spec, camera=None, notes="", standoff_m=None, raw=None, status="UNVERIFIED", synthetic=False):
    data = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "camera": camera, "standoff_m": standoff_m, "raw": raw,
        "status": status, "synthetic": synthetic,
        "image_size": [int(image_size[0]), int(image_size[1])],
        "K": np.asarray(result["K"]).tolist(),
        "dist": np.asarray(result["dist"]).ravel().tolist(),
        "rms_px": result["rms"],
        "model": result["flags_model"],
        "n_views_used": len(result["kept"]),
        "views_used": [Path(files[i]).name for i in result["kept"]],
        "views_rejected": [Path(files[i]).name for i in result["rejected"]],
        "per_view_rms_px": [float(x) for x in result["per_view"]],
        "std_intrinsics": [float(x) for x in result["std_intrinsics"][:9]],
        "board": {"name": board_name, **board_spec},
        "notes": notes,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return data


def load_calibration(path, cfg=None, setup=None, standoff=None):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    d["K"] = np.array(d["K"], dtype=np.float64)
    d["dist"] = np.array(d["dist"], dtype=np.float64)
    if cfg is not None:
        from .validation import synthetic
        if d.get("synthetic", False) and not synthetic(cfg):
            raise ValueError("Synthetic calibration is not valid for laboratory data")
        if d.get("status") != "PASS" or not np.isfinite(d.get("rms_px", np.nan)) or not 0 <= d["rms_px"] <= cfg["calibration"]["max_rms_px"] or d.get("n_views_used", 0) < cfg["calibration"]["min_views"]:
            raise ValueError("Calibration failed or is unverified; rerun 02_calibrate.py in V3")
        if d.get("raw") != cfg.get("raw"):
            raise ValueError("RAW development settings differ from calibration")
        if not synthetic(cfg):
            if d.get("camera") not in cfg["cameras"] or d.get("standoff_m") is None:
                raise ValueError("Calibration identity missing")
            if setup is not None and d["camera"] != setup:
                raise ValueError("Calibration camera mismatch")
            if standoff is not None and abs(d["standoff_m"]-standoff) > 1e-6:
                raise ValueError("Calibration standoff mismatch")
        if d["K"].shape != (3,3) or not np.isfinite(d["K"]).all() or not np.isfinite(d["dist"]).all() or min(d["K"][0,0],d["K"][1,1]) <= 0:
            raise ValueError("Invalid calibration parameters")
    return d
