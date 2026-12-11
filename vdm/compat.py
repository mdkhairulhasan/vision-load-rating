"""Small wrappers that behave the same on OpenCV 4.7+ and 5.x."""
from __future__ import annotations

import numpy as np
import cv2

CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)


def undistort_points(pts: np.ndarray, K: np.ndarray, dist: np.ndarray, P: np.ndarray | None = None,
                     criteria=CRITERIA) -> np.ndarray:
    """Iterative undistortion with explicit stopping criteria.

    OpenCV 5 accepts `criteria` in undistortPoints; OpenCV 4.x needs undistortPointsIter
    (its plain undistortPoints runs only a few fixed iterations).
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    try:
        return cv2.undistortPoints(pts, K, dist, P=P, criteria=criteria)
    except (cv2.error, TypeError):
        return cv2.undistortPointsIter(pts, K, dist, None, P, criteria)


def check_opencv() -> str:
    """Raise a clear error if the installed OpenCV lacks the APIs the pipeline needs."""
    v = cv2.__version__
    need = ["ArucoDetector", "CharucoDetector", "CharucoBoard", "DICT_APRILTAG_36h11", "generateImageMarker"]
    if not hasattr(cv2, "aruco") or any(not hasattr(cv2.aruco, n) for n in need):
        raise ImportError(f"OpenCV {v} is too old or lacks the contrib aruco module. "
                          "Run: pip uninstall opencv-python && pip install 'opencv-contrib-python>=4.8'")
    return v
