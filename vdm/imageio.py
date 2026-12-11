"""Image loading: RAW (rawpy/LibRaw) or ordinary image files, returned as 8-bit grayscale.

The same loader must be used for calibration and for tracking, so that the image size
and orientation match the calibration.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import cv2

RAW_EXT = {".cr2", ".cr3", ".dng", ".nef", ".arw", ".raf", ".orf", ".rw2"}
IMG_EXT = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
ALL_EXT = RAW_EXT | IMG_EXT


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ALL_EXT and not p.name.startswith(".")]
    return sorted(files)


def _to_gray8(img: np.ndarray, stretch: bool = True) -> np.ndarray:
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = img[:, :, :3]
        g = img[..., 0] * 0.114 + img[..., 1] * 0.587 + img[..., 2] * 0.299  # BGR order (OpenCV)
    else:
        g = img.astype(np.float64)
    g = g.astype(np.float64)
    if stretch:
        lo, hi = np.percentile(g, [0.5, 99.5])
        if hi <= lo:
            hi = lo + 1.0
        g = (g - lo) / (hi - lo) * 255.0
    elif img.dtype == np.uint16:
        g = g / 257.0
    return np.clip(g + 0.5, 0, 255).astype(np.uint8)


def load_gray(path: str | Path, raw_cfg: dict | None = None) -> np.ndarray:
    """Return an 8-bit grayscale image.

    RAW files are demosaiced by LibRaw (rawpy) with camera white balance, no auto-brightening
    and no sharpening, 16-bit output, then converted to gray and contrast-stretched.
    """
    raw_cfg = raw_cfg or {}
    path = Path(path)
    ext = path.suffix.lower()
    if ext in RAW_EXT:
        try:
            import rawpy
        except ImportError as e:
            raise ImportError("rawpy is needed for RAW files: pip install rawpy") from e
        gamma = (1.0, 1.0) if raw_cfg.get("gamma", "srgb") == "linear" else (2.222, 4.5)
        try:
            with rawpy.imread(str(path)) as raw:
                rgb = raw.postprocess(
                    use_camera_wb=raw_cfg.get("use_camera_wb", True),
                    no_auto_bright=True,
                    output_bps=16,
                    gamma=gamma,
                    demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                )
        except Exception as e:  # e.g. JPEG-XL compressed ProRAW not supported by LibRaw
            raise RuntimeError(
                f"Could not decode {path.name} with LibRaw ({e}). For iPhone ProRAW choose "
                "'JPEG Lossless (Most Compatible)' in Settings > Camera > Formats, or convert to "
                "16-bit TIFF first (tools/convert_dng_to_tiff.sh)."
            ) from e
        bgr = rgb[..., ::-1]
        return _to_gray8(bgr, stretch=True)
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Could not read image {path}")
    return _to_gray8(img, stretch=img.dtype != np.uint8)
