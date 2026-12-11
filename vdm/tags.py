"""AprilTag 36h11 detection and the geometric quantities used for tracking.

Corner order is normalised to clockwise in the image (y down), starting at the corner
closest to the image's top-left, for both back ends. For an upright tag this is
TL, TR, BR, BL, the order OpenCV's SOLVEPNP_IPPE_SQUARE expects.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import cv2

from .compat import undistort_points, check_opencv

check_opencv()


def get_dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def normalise_corner_order(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64).reshape(4, 2)
    x, y = c[:, 0], c[:, 1]
    area2 = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)  # >0 = clockwise on screen (y down)
    if area2 < 0:
        c = c[::-1]
    start = int(np.argmin(c[:, 0] + c[:, 1]))
    return np.roll(c, -start, axis=0)


def _intersect(m1, d1, m2, d2):
    A = np.column_stack([d1, -d2])
    a, _ = np.linalg.solve(A, m2 - m1)
    return m1 + a * d1


def refine_edges(gray: np.ndarray, corners: np.ndarray, step: float = 0.25, trim: float = 0.15):
    """Refine the 4 outer corners by fitting a line to each outer edge of the black border.

    Along each edge, intensity profiles are sampled across the edge and the edge point is
    the half-intensity crossing (unbiased for a symmetric blur of a step edge in linear
    intensity). Lines are fitted by total least squares; corners are their intersections.
    Returns refined corners (4,2) or the input corners if refinement fails.
    """
    c = np.asarray(corners, dtype=np.float64)
    ctr = c.mean(axis=0)
    edge_len = float(np.mean(np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)))
    cell = edge_len / 8.0
    w = float(np.clip(0.4 * cell, 1.5, 8.0))
    r = np.arange(-w, w + 1e-9, step)
    img = gray.astype(np.float32)
    lines = []
    for i in range(4):
        p0, p1 = c[i], c[(i + 1) % 4]
        L = np.linalg.norm(p1 - p0)
        t = (p1 - p0) / L
        n = np.array([-t[1], t[0]])
        if np.dot((p0 + p1) / 2 - ctr, n) < 0:
            n = -n  # outward
        ns = max(8, int(L * (1 - 2 * trim)))
        s = np.linspace(trim, 1 - trim, ns) * L
        base = p0[None, :] + s[:, None] * t[None, :]
        P = base[:, None, :] + r[None, :, None] * n[None, None, :]
        prof = cv2.remap(img, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        k_in = r <= -w / 2
        k_out = r >= w / 2
        I_in = np.median(prof[:, k_in])
        I_out = np.median(prof[:, k_out])
        if not I_out - I_in > 10:
            return c
        thr = 0.5 * (I_in + I_out)
        pts = []
        for j in range(ns):
            pr = prof[j]
            above = np.nonzero(pr >= thr)[0]
            if len(above) == 0 or above[0] == 0:
                continue
            k = above[0]
            f = (thr - pr[k - 1]) / (pr[k] - pr[k - 1] + 1e-12)
            rr = r[k - 1] + f * step
            pts.append(base[j] + rr * n)
        if len(pts) < 5:
            return c
        pts = np.array(pts)
        m = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - m)
        lines.append((m, vt[0]))
    out = np.array([_intersect(*lines[(i - 1) % 4], *lines[i]) for i in range(4)])
    if np.max(np.linalg.norm(out - c, axis=1)) > 0.25 * cell + 2:
        return c  # refinement went astray; keep detector corners
    return out


class TagDetector:
    """Detect AprilTag 36h11 markers.

    backend 'opencv' uses cv2.aruco (no extra dependency); 'pupil' uses pupil-apriltags.
    corner_refinement for opencv: 'subpix' (default), 'apriltag' or 'none'.
    edge_refine: refine corners by fitting the four outer edges (recommended; removes the
    small inward bias of corner-based refinement, which would otherwise bias the scale).
    All corners use the pixel-centre convention (pixel i has its centre at coordinate i).
    """

    def __init__(self, backend: str = "opencv", corner_refinement: str = "subpix", subpix_win: int = 5,
                 decimate: float = 1.0, edge_refine: bool = True):
        self.backend = backend
        self.edge_refine = edge_refine
        if backend == "opencv":
            params = cv2.aruco.DetectorParameters()
            ref = {"apriltag": cv2.aruco.CORNER_REFINE_APRILTAG,
                   "subpix": cv2.aruco.CORNER_REFINE_SUBPIX,
                   "none": cv2.aruco.CORNER_REFINE_NONE}[corner_refinement]
            params.cornerRefinementMethod = ref
            params.cornerRefinementWinSize = int(subpix_win)
            params.cornerRefinementMaxIterations = 100
            params.cornerRefinementMinAccuracy = 0.001
            params.aprilTagQuadDecimate = float(decimate)
            self._det = cv2.aruco.ArucoDetector(get_dictionary(), params)
        elif backend == "pupil":
            try:
                from pupil_apriltags import Detector
            except ImportError as e:
                raise ImportError("pip install pupil-apriltags, or use backend 'opencv'") from e
            self._det = Detector(families="tag36h11", quad_decimate=float(decimate), refine_edges=1)
        else:
            raise ValueError(f"Unknown backend {backend}")

    @classmethod
    def from_config(cls, cfg: dict) -> "TagDetector":
        d = cfg.get("detection", {})
        return cls(d.get("backend", "opencv"), d.get("corner_refinement", "subpix"),
                   d.get("subpix_win", 5), d.get("decimate", 1.0), d.get("edge_refine", True))

    def detect(self, gray: np.ndarray) -> dict[int, np.ndarray]:
        """Return {tag_id: corners (4,2) float64} in distorted image pixels."""
        out: dict[int, np.ndarray] = {}
        if self.backend == "opencv":
            corners, ids, _ = self._det.detectMarkers(gray)
            if ids is None:
                return out
            for c, i in zip(corners, ids.ravel()):
                out[int(i)] = normalise_corner_order(c)
        else:
            for d in self._det.detect(gray):
                # AprilTag library reports pixel-corner coordinates; shift to pixel centres
                out[int(d.tag_id)] = normalise_corner_order(np.asarray(d.corners) - 0.5)
        if self.edge_refine:
            out = {k: refine_edges(gray, v) for k, v in out.items()}
        return out


def undistort_pts(pts: np.ndarray, K: np.ndarray | None, dist: np.ndarray | None) -> np.ndarray:
    """Remove lens distortion, staying in pixel units (P = K)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    if K is None:
        return pts.reshape(-1, 2)
    und = undistort_points(pts, K, dist, P=K)
    return und.reshape(-1, 2)


def center_from_corners(c: np.ndarray) -> np.ndarray:
    """Intersection of the two diagonals (projective centre of the square)."""
    p0, p1, p2, p3 = [np.append(v, 1.0) for v in c]
    l1 = np.cross(p0, p2)
    l2 = np.cross(p1, p3)
    x = np.cross(l1, l2)
    return x[:2] / x[2]


def edge_px(c: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)))


def roll_down_vector(c: np.ndarray) -> np.ndarray:
    """Unit 'down' vector of the tag in the image, independent of corner order.

    Uses the four edge directions modulo 90 degrees (circular mean of 4*theta).
    """
    e = np.roll(c, -1, axis=0) - c
    ang = np.arctan2(e[:, 1], e[:, 0])
    m = np.angle(np.mean(np.exp(4j * ang))) / 4.0  # in (-45, 45] deg
    return np.array([-np.sin(m), np.cos(m)])


@dataclass
class TagObs:
    tag_id: int
    corners: np.ndarray      # undistorted pixels (4,2)
    center: np.ndarray       # undistorted pixels (2,)
    edge_px: float
    down: np.ndarray         # unit vector


def observe(det: dict[int, np.ndarray], tag_id: int, K=None, dist=None) -> TagObs | None:
    if tag_id not in det:
        return None
    c = undistort_pts(det[tag_id], K, dist)
    return TagObs(tag_id, c, center_from_corners(c), edge_px(c), roll_down_vector(c))
