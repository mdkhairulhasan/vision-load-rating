#!/usr/bin/env python3
"""Audit EXIF focal length without decoding RAW images or modifying any files."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vdm.config import load_config
from vdm.exif import read_exif
from vdm.validation import focal_problem

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--camera', required=True, choices=['DSLR55','DSLR250','IPHONE5X'])
    ap.add_argument('--config')
    a = ap.parse_args()
    cfg = load_config(a.config)
    if not a.folder.is_dir():
        ap.error(f'Folder not found: {a.folder}')
    paths = sorted(p for p in a.folder.iterdir() if p.is_file() and p.suffix.lower() in ('.cr2','.dng','.tif','.tiff','.jpg','.jpeg','.png'))
    if not paths:
        ap.error('No supported image files found')
    records = read_exif(paths)
    bad = 0
    for p in paths:
        r = records[p.name]
        problem = focal_problem(r, a.camera, cfg)
        bad += bool(problem)
        print(f'{p.name}: {r.get("focal_mm")} mm | {problem or "OK"}')
    print(f'Accepted {len(paths)-bad}/{len(paths)}; rejected {bad}')
    return int(bool(bad))

if __name__ == '__main__':
    sys.exit(main())
