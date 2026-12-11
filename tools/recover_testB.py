"""Test B only: glare/illumination-normalized detection diagnostic and recovery.
Place in Code/tools/. Run from Code with the project's Python environment.
Original RAW files, primary results, calibration and configuration are not changed.
"""
import argparse
import sys
import runpy
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vdm.config import load_config
from vdm.imageio import load_gray
from vdm.tags import TagDetector, refine_edges


def normalize(gray):
    # Smooth illumination estimate, then remove the low-frequency component.
    # The full-resolution pixel grid is retained for detection and measurement.
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, w//4), max(1, h//4)), interpolation=cv2.INTER_AREA).astype(np.float32)
    bg = cv2.resize(cv2.GaussianBlur(small, (0, 0), 5.0), (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(gray.astype(np.float32) - bg + 128, 0, 255).astype(np.uint8)


original_detect = TagDetector.detect


def normalized_detect(self, gray):
    # Detect on normalized intensities, then refine edges on the original image.
    edge = self.edge_refine
    try:
        self.edge_refine = False
        found = original_detect(self, normalize(gray))
    finally:
        self.edge_refine = edge
    return {k: refine_edges(gray, v) for k, v in found.items()} if edge else found


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('camera', choices=['DSLR', 'IPHONE'])
    ap.add_argument('--track', action='store_true', help='run recovered tracking into separate results/recovery folder')
    args = ap.parse_args()
    cfg_path = ROOT / 'config/testB.yaml'
    cfg = load_config(cfg_path)
    camera = args.camera
    run = 'B-2-55'
    folder = ROOT / 'data/runs' / run / camera
    suffix = '.cr2' if camera == 'DSLR' else '.dng'
    if not args.track:
        det = TagDetector.from_config(cfg)
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() == suffix)
        if not files:
            raise SystemExit(f'No RAW files in {folder}')
        required = {cfg['tags']['moving_id'], cfg['tags']['fixed_id']}
        n0 = n1 = 0
        print('File | Original tag IDs | Normalized tag IDs')
        for p in files:
            try:
                g = load_gray(p, cfg.get('raw'))
                a = original_detect(det, g)
                b = normalized_detect(det, g)
                n0 += required.issubset(a)
                n1 += required.issubset(b)
                print(f'{p.name} | {sorted(a)} | {sorted(b)}', flush=True)
            except Exception as exc:
                print(f'{p.name}: ERROR {exc}', flush=True)
        print(f'Both tags: original {n0}/{len(files)}; normalized {n1}/{len(files)}')
        return
    frames = ROOT / 'results/runs' / run / camera / 'frames.csv'
    cal = ROOT / 'results/calib' / ('DSLR55_2m_full.json' if camera == 'DSLR' else 'IPHONE5X_2m_full.json')
    out = ROOT / 'results/recovery' / run / camera / 'track.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    TagDetector.detect = normalized_detect
    script = ROOT / 'scripts/05_track.py'
    sys.argv = [str(script), str(frames), '--calib', str(cal), '--config', str(cfg_path), '--jobs', '1', '--out', str(out)]
    print('Recovery sensitivity analysis: illumination normalization applied to ALL frames. Original results unchanged.')
    try:
        runpy.run_path(str(script), run_name='__main__')
    finally:
        TagDetector.detect = original_detect


if __name__ == '__main__':
    main()
