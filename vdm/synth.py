"""Synthetic images with exactly known geometry, for verifying the code.

render_tag_shift   one tag on a plain background, shifted by an exactly known sub-pixel
                   amount (box-filtered supersampling; no lens model). Used by
                   01_synthetic_check.py to measure the detector's error floor.
render_plane_view  any planar texture (tags, ChArUco board) seen through a full camera
                   model (K, distortion, pose) by ray casting. Used by the self-test.
"""
from __future__ import annotations

import numpy as np
import cv2

from .tags import get_dictionary
from .compat import undistort_points

BLACK, WHITE = 40, 220


def tag_bits(tag_id: int) -> np.ndarray:
    """8x8 cells (1-cell black border + 6x6 code) as 0/1, 1 = white."""
    img = cv2.aruco.generateImageMarker(get_dictionary(), int(tag_id), 8, borderBits=1)
    return (img > 127).astype(np.uint8)


def _finish(img_f: np.ndarray, blur_sigma: float, noise_sigma: float, rng) -> np.ndarray:
    if blur_sigma > 0:
        img_f = cv2.GaussianBlur(img_f, (0, 0), blur_sigma)
    if noise_sigma > 0:
        img_f = img_f + rng.normal(0, noise_sigma, img_f.shape)
    return np.clip(img_f + 0.5, 0, 255).astype(np.uint8)


def render_tag_shift(edge_px: float, center_px, size=(400, 400), ss: int = 20, tag_id: int = 0,
                     blur_sigma: float = 0.7, noise_sigma: float = 2.0, rng=None):
    """Return (image uint8, true_center (x, y), true_edge_px).

    Pixel-centre convention: output pixel i has its centre at coordinate i.
    """
    rng = rng or np.random.default_rng()
    w, h = size
    cell = max(1, int(round(edge_px * ss / 8.0)))
    L = 8 * cell
    bits = tag_bits(tag_id)
    hi = np.full((h * ss, w * ss), WHITE, dtype=np.float32)
    tag = np.kron(bits, np.ones((cell, cell), dtype=np.uint8)).astype(np.float32)
    tag = np.where(tag > 0, WHITE, BLACK).astype(np.float32)
    cx, cy = center_px
    j0 = int(round((cx + 0.5) * ss - L / 2.0))
    i0 = int(round((cy + 0.5) * ss - L / 2.0))
    if i0 < 0 or j0 < 0 or i0 + L > h * ss or j0 + L > w * ss:
        raise ValueError("Tag does not fit in the image; enlarge size")
    hi[i0:i0 + L, j0:j0 + L] = tag
    img = cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA)
    true_c = np.array([(j0 + L / 2.0) / ss - 0.5, (i0 + L / 2.0) / ss - 0.5])
    return _finish(img, blur_sigma, noise_sigma, rng), true_c, L / ss


def make_tag_texture(tags: list[tuple[int, float, float]], edge_mm: float, x_range, y_range,
                     res_mm: float = 0.02):
    """Planar texture (y down) with tags centred at (x_mm, y_mm). Returns (texture, origin (x0, y0))."""
    x0, x1 = x_range
    y0, y1 = y_range
    W = int(round((x1 - x0) / res_mm))
    H = int(round((y1 - y0) / res_mm))
    tex = np.full((H, W), WHITE, dtype=np.uint8)
    cell = int(round(edge_mm / 8.0 / res_mm))
    for tid, xc, yc in tags:
        t = np.kron(tag_bits(tid), np.ones((cell, cell), dtype=np.uint8))
        t = np.where(t > 0, WHITE, BLACK).astype(np.uint8)
        L = t.shape[0]
        c0 = int(round((xc - x0) / res_mm - L / 2.0))
        r0 = int(round((yc - y0) / res_mm - L / 2.0))
        tex[r0:r0 + L, c0:c0 + L] = t
    return tex, (x0, y0)


def render_plane_view(texture: np.ndarray, res_mm: float, origin_mm, K, dist, rvec, tvec, size,
                      ss: int = 2, blur_sigma: float = 0.6, noise_sigma: float = 2.0, rng=None,
                      background: int = 128):
    """Ray-cast a planar texture (plane z = 0, x right, y down, mm) through a pinhole + distortion model.

    texture pixel (col, row) centre = (x0 + (col + 0.5) * res, y0 + (row + 0.5) * res).
    """
    rng = rng or np.random.default_rng()
    w, h = size
    # anti-alias: pre-filter the texture to the footprint of one supersampled pixel, so point
    # sampling does not snap edges to the sampling grid
    Z = float(np.linalg.norm(np.asarray(tvec, dtype=np.float64)))
    footprint_px = Z / (K[0, 0] * ss) / res_mm
    sigma_tex = 0.5 * footprint_px
    tex_f = texture.astype(np.float32)
    if sigma_tex > 0.3:
        tex_f = cv2.GaussianBlur(tex_f, (0, 0), sigma_tex)
    us = (np.arange(w * ss) + 0.5) / ss - 0.5
    vs = (np.arange(h * ss) + 0.5) / ss - 0.5
    uu, vv = np.meshgrid(us, vs)
    pts = np.stack([uu.ravel(), vv.ravel()], axis=1).reshape(-1, 1, 2)
    norm = undistort_points(pts, K, dist)
    norm = norm.reshape(-1, 2)
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    t = np.asarray(tvec, dtype=np.float64).ravel()
    d = np.column_stack([norm, np.ones(len(norm))])
    Rt_d = d @ R          # rows: (R^T d)^T
    Rt_t = R.T @ t
    s = Rt_t[2] / Rt_d[:, 2]
    Pw = s[:, None] * Rt_d - Rt_t[None, :]
    x0, y0 = origin_mm
    mapx = ((Pw[:, 0] - x0) / res_mm - 0.5).reshape(h * ss, w * ss).astype(np.float32)
    mapy = ((Pw[:, 1] - y0) / res_mm - 0.5).reshape(h * ss, w * ss).astype(np.float32)
    hi = cv2.remap(tex_f, mapx, mapy, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=float(background))
    img = cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA)
    return _finish(img, blur_sigma, noise_sigma, rng)
