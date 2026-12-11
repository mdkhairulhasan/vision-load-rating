"""Camera pose relative to the target plane: tilt, distance and coplanarity."""
from __future__ import annotations

import numpy as np
import cv2


def square_object_points(edge_mm: float) -> np.ndarray:
    s = edge_mm / 2.0
    # order required by SOLVEPNP_IPPE_SQUARE, matching image corners TL, TR, BR, BL
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)


def tag_pose(corners_distorted: np.ndarray, edge_mm: float, K: np.ndarray, dist: np.ndarray):
    ok, rvec, tvec = cv2.solvePnP(square_object_points(edge_mm), corners_distorted.reshape(4, 1, 2),
                                  K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    return rvec.ravel(), tvec.ravel()


def plane_pose(obj_pts: np.ndarray, img_pts: np.ndarray, K: np.ndarray, dist: np.ndarray):
    """Pose of a planar point set (e.g. a ChArUco board held in the target plane)."""
    ok, rvec, tvec = cv2.solvePnP(obj_pts.reshape(-1, 1, 3).astype(np.float64),
                                  img_pts.reshape(-1, 1, 2).astype(np.float64), K, dist,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    o = obj_pts.reshape(-1, 1, 3).astype(np.float64)
    im = img_pts.reshape(-1, 1, 2).astype(np.float64)
    rvec, tvec = cv2.solvePnPRefineLM(o, im, K, dist, rvec, tvec)
    # tilt uncertainty from the pose covariance (Gauss-Newton): sigma^2 (J^T J)^-1
    proj, J = cv2.projectPoints(o, rvec, tvec, K, dist)
    res = (proj - im).reshape(-1)
    n = len(res)
    s2 = float(res @ res) / max(n - 6, 1)
    J6 = J[:, :6]
    try:
        cov = s2 * np.linalg.inv(J6.T @ J6)
        tilt_std = float(np.degrees(np.sqrt(cov[0, 0] + cov[1, 1])))
    except np.linalg.LinAlgError:
        tilt_std = float("nan")
    return rvec.ravel(), tvec.ravel(), tilt_std, float(np.sqrt(np.mean(res ** 2) * 2))


def tilt_from_rvec(rvec: np.ndarray) -> dict:
    """Angles between the camera's optical axis and the target-plane normal.

    yaw   = rotation about the vertical axis (turn the tripod pan)
    pitch = rotation about the horizontal axis (tilt the tripod head)
    total = full angle; scale error of in-plane displacement is about 1 - cos(total).
    """
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    n = R[:, 2]
    if n[2] > 0:  # make the normal point towards the camera
        n = -n
    total = float(np.degrees(np.arccos(np.clip(-n[2], -1.0, 1.0))))
    yaw = float(np.degrees(np.arctan2(n[0], -n[2])))
    pitch = float(np.degrees(np.arctan2(n[1], -n[2])))
    return {"tilt_deg": total, "yaw_deg": yaw, "pitch_deg": pitch, "normal": n,
            "cos_scale_error_pct": float((1 - np.cos(np.radians(total))) * 100)}


def point_to_plane_mm(point: np.ndarray, plane_point: np.ndarray, normal: np.ndarray) -> float:
    n = normal / np.linalg.norm(normal)
    return float(np.dot(point - plane_point, n))
