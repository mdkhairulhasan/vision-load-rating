#!/usr/bin/env python3
"""Make print-ready AprilTags and ChArUco calibration boards (PDF at true scale, plus PNG).

Print at 100% / "Actual size" (no fit-to-page), then measure the printed tag edge and one
board square with the caliper and enter them in config/project.yaml.

Example:
    python scripts/00_make_targets.py --out print
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

from vdm.config import load_config
from vdm.tags import get_dictionary
from vdm.calib import make_board

PAPER_MM = {"A6": (105, 148), "A5": (148, 210), "A4": (210, 297), "A3": (297, 420), "LETTER": (215.9, 279.4)}


def font(size_px):
    try:
        return ImageFont.load_default(size=size_px)
    except TypeError:
        return ImageFont.load_default()


def page(paper, dpi, landscape=False):
    w_mm, h_mm = PAPER_MM[paper]
    if landscape:
        w_mm, h_mm = h_mm, w_mm
    ppm = dpi / 25.4
    return Image.new("L", (int(round(w_mm * ppm)), int(round(h_mm * ppm))), 255), ppm


def scale_bar(draw, x, y, ppm, length_mm=50, f=None):
    L = int(round(length_mm * ppm))
    t = max(2, int(round(0.3 * ppm)))
    draw.rectangle([x, y, x + L, y + t], fill=0)
    for k in range(0, length_mm + 1, 10):
        xx = x + int(round(k * ppm))
        draw.rectangle([xx, y - int(2 * ppm), xx + t // 2, y + t], fill=0)
    draw.text((x, y + int(2 * ppm)), f"{length_mm} mm scale bar: check with caliper", fill=0, font=f)


def make_tag_sheet(cfg, out, dpi, paper="A4"):
    img, ppm = page(paper, dpi)
    draw = ImageDraw.Draw(img)
    f = font(int(3.5 * ppm))
    edge = cfg["tags"]["print_edge_mm"]
    side = int(round(edge * ppm))
    d = get_dictionary()
    ids = [(cfg["tags"]["moving_id"], "moving"), (cfg["tags"]["fixed_id"], "fixed")]
    margin = int(25 * ppm)
    gap = int(30 * ppm)
    y = margin
    for row in range(2):  # row 0 = tags to use, row 1 = spares
        x = margin
        for tid, role in ids:
            m = cv2.aruco.generateImageMarker(d, int(tid), side, borderBits=1)
            img.paste(Image.fromarray(m), (x, y))
            label = f"ID {tid} ({role}){'  spare' if row else ''}  edge {edge:g} mm"
            draw.text((x, y + side + int(3 * ppm)), label, fill=0, font=f)
            # cut guide one cell outside the black edge (white quiet zone)
            q = int(round(edge / 8 * ppm))
            draw.rectangle([x - q, y - q, x + side + q, y + side + q], outline=160, width=2)
            x += side + gap + q
        y += side + int(40 * ppm)
    scale_bar(draw, margin, img.height - int(30 * ppm), ppm, 50, f)
    draw.text((margin, int(8 * ppm)), "AprilTag 36h11. Print at 100% (Actual size). Keep the white border.", fill=0, font=f)
    img.save(out / f"tags_{paper}.png", dpi=(dpi, dpi))
    img.save(out / f"tags_{paper}.pdf", resolution=dpi)
    return out / f"tags_{paper}.pdf"


def make_board_sheet(cfg, name, spec, out, dpi):
    board = make_board(spec)
    bw, bh = spec["squares_x"] * spec["square_mm"], spec["squares_y"] * spec["square_mm"]
    pw, ph = PAPER_MM[spec["paper"]]
    landscape = bw > bh and pw < ph
    img, ppm = page(spec["paper"], dpi, landscape)
    W, H = img.size
    bpx = (int(round(bw * ppm)), int(round(bh * ppm)))
    if bpx[0] > W or bpx[1] > H:
        raise SystemExit(f"Board {name} ({bw}x{bh} mm) does not fit on {spec['paper']}")
    b = board.generateImage(bpx, marginSize=0, borderBits=1)
    x0, y0 = (W - bpx[0]) // 2, (H - bpx[1]) // 2
    img.paste(Image.fromarray(b), (x0, y0))
    draw = ImageDraw.Draw(img)
    f = font(int(min(3.0, spec["square_mm"] / 6) * ppm))
    draw.text((int(4 * ppm), int(2 * ppm)),
              f"ChArUco {name}: {spec['squares_x']}x{spec['squares_y']} squares, square {spec['square_mm']} mm, "
              f"marker {spec['marker_mm']} mm, AprilTag 36h11. Print at 100%. Glue flat.", fill=0, font=f)
    img.save(out / f"board_{name}.png", dpi=(dpi, dpi))
    img.save(out / f"board_{name}.pdf", resolution=dpi)
    return out / f"board_{name}.pdf"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="print")
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    made = [make_tag_sheet(cfg, out, a.dpi), make_tag_sheet(cfg, out, a.dpi, "LETTER")]
    for name, spec in cfg["boards"].items():
        if "measured_width_mm" in spec or "measured_height_mm" in spec:
            print(f"Skipping {name}: measured existing print, not a new printable target")
            continue
        made.append(make_board_sheet(cfg, name, spec, out, a.dpi))
    for m in made:
        print("wrote", m)


if __name__ == "__main__":
    main()
