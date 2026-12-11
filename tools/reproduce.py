#!/usr/bin/env python3
"""Recompute the study from recorded processed measurements (no RAWs required).
Writes new outputs, leaving recorded results untouched. Computational reproduction,
not independent validation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import math
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]

def run(*args):
    cmd = [sys.executable, *map(str, args)]
    print('\n>', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)

def same_metrics(expected, actual, path=''):
    if isinstance(expected, dict):
        for k, v in expected.items():
            if k not in actual:
                raise AssertionError(f'Missing metric: {path}/{k}')
            same_metrics(v, actual[k], f'{path}/{k}')
    elif isinstance(expected, list):
        if len(expected) != len(actual): raise AssertionError(path)
        for i, (x, y) in enumerate(zip(expected, actual)):
            same_metrics(x, y, f'{path}/{i}')
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        if not (math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-10) or
                (math.isnan(expected) and math.isnan(actual))):
            raise AssertionError(f'{path}: {actual} != {expected}')
    elif expected != actual:
        raise AssertionError(f'{path}: {actual} != {expected}')

def compare_csv(recorded, produced, keys):
    a = pd.read_csv(recorded).sort_values(keys).reset_index(drop=True)
    b = pd.read_csv(produced).sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-10)
    return len(a)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='reproduced', help='new empty output directory (not results/ or data/)')
    args = ap.parse_args()
    out = (ROOT / args.out).resolve()
    if out == ROOT or any(out == ROOT / d or (ROOT / d) in out.parents for d in ['results','data','config','scripts','vdm','tools','tests','docs','.git']):
        ap.error('Choose an output directory outside the source and recorded data trees.')
    if out.exists() and any(out.iterdir()):
        ap.error('Output directory must be empty; choose a new --out or remove the previous generated output.')
    out.mkdir(parents=True, exist_ok=True)
    results = ROOT/'results'; runs = out/'runs'; summary = out/'summary'; add = out/'additional_analysis'
    for rid in ['A-2-55','A-4-55']:
        for cam in ['DSLR','IPHONE']:
            src = results/'runs'/rid/cam; dest = runs/rid/cam
            dest.mkdir(parents=True, exist_ok=True)
            for name in ['track.csv','track_meta.json']:
                shutil.copy2(src/name,dest/name)
            run('scripts/06_analyze_run.py',dest,'--reference',ROOT/'data/runs'/rid/'reference.csv','--config','config/testA.yaml')
            same_metrics(json.loads((src/'analysis.json').read_text()),json.loads((dest/'analysis.json').read_text()),rid+'/'+cam)
    run('scripts/07_summarize.py','--results',runs,'--config','config/testA.yaml','--mc-test','A','--out',summary)
    run('scripts/08_monte_carlo.py','--config','config/testA.yaml','--inputs',summary/'mc_inputs.csv','--out',summary)
    run('tools/final_findings.py','--results',runs,'--recovery',results/'recovery','--summary',summary,'--out',add)
    snap=results/'additional_analysis'
    n=compare_csv(snap/'rating_coverage_tested_distances.csv',add/'rating_coverage_tested_distances.csv',['scenario','configuration','delta_mm'])
    nr=compare_csv(snap/'decision_risk.csv',add/'decision_risk.csv',['configuration'])
    same_metrics(json.loads((snap/'findings.json').read_text()),json.loads((add/'findings.json').read_text()),'supplemental findings')
    if n != 24 or nr != 4:
        raise AssertionError('Unexpected coverage/risk table dimensions')
    print(f'PASS: four Test A run analyses, supplemental findings, {n} coverage probabilities, and {nr} risk pairs reproduced.')
    print(f'Generated outputs: {out}')

if __name__ == '__main__':
    main()
