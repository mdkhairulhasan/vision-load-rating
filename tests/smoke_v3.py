#!/usr/bin/env python3
"""Additional CLI smoke checks using the generated tests/_work fixtures. Run selftest first."""
from pathlib import Path
import subprocess,sys,tempfile,shutil,json
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; WORK=ROOT/'tests/_work'
assert (WORK/'results/runs/B-2-55/DSLR/analysis.json').exists(), 'Run tests/selftest.py first'
with tempfile.TemporaryDirectory() as tmp:
    w=Path(tmp);cfg=WORK/'config.yaml';cal=WORK/'results/calib/SYN_RUN.json'
    def run(script,*args,ok=True):
        r=subprocess.run([sys.executable,str(ROOT/script),*map(str,args),'--config',str(cfg)],cwd=w,capture_output=True,text=True)
        if (r.returncode==0)!=ok:raise AssertionError(f'{script}: {r.stdout}\n{r.stderr}')
        return r.stdout+r.stderr
    # Real command path, custom source directory, index-only without calibration.
    src=w/'custom_data/B-2-55';shutil.copytree(WORK/'data/runs/B-2-55',src)
    run('tools/process_run.py','B-2-55','--data','custom_data','--index-only')
    p=w/'results/runs/B-2-55/DSLR/frames.csv'; f=pd.read_csv(p); f['note']=f['note'].fillna('').astype(str); f.loc[0,'use']=0; f.loc[0,'note']='manual exclusion';f.to_csv(p,index=False)
    before=p.read_bytes()
    # remove one secondary load measurement and one crosshead baseline; independent reference unchanged.
    r=pd.read_csv(src/'reference.csv');r.loc[1,'load_N']=np.nan;r.loc[0,'crosshead_mm']=np.nan;r.to_csv(src/'reference.csv',index=False)
    run('tools/process_run.py','B-2-55','--data','custom_data','--calib-dslr',cal,'--calib-iphone',cal,'--jobs',1)
    assert before==p.read_bytes();print('PASS: custom data directory, index-only and manual index preserved')
    an=json.loads((p.parent/'analysis.json').read_text());assert np.isfinite(an['beam']['k_measured_N_per_mm']);assert np.isfinite(an['crosshead']['slope_vs_reference']);print('PASS: missing secondary load and crosshead readings handled')
    # Final V3 summary with DSLR-only data (no phone). No Q2 KeyError.
    shutil.rmtree(w/'results/runs/B-2-55/IPHONE');run('scripts/07_summarize.py');q=pd.read_csv(w/'results/summary/q2_paired.csv');assert q.empty;print('PASS: no paired runs, summary succeeds')
    run('scripts/08_monte_carlo.py');s=pd.read_csv(w/'results/summary/spec_chart_all.csv');assert set(s.scenario)=={'representative','worst_sensitivity'};c=pd.read_csv(w/'results/summary/mc_curves_all.csv');assert (c.p_flip+c.p_invalid<=1+1e-12).all();assert (~c.resolution_ok).any();print('PASS: both rating scenarios, distinct invalid and flip rates, tag-size screening')
    # Complete failed detection with a valid index (not a malformed dataframe).
    f=pd.read_csv(p);bad=w/'corrupt.png';bad.write_text('not an image');f['path']=[str(w/f'bad_{i}.png') for i in range(len(f))];
    for path in f.path: Path(path).write_text('not an image')
    f.to_csv(p,index=False)
    msg=run('scripts/05_track.py',p,'--calib',cal,'--jobs',1,ok=False);assert 'No frames with both tags detected' in msg;assert (p.parent/'failed_tracking.csv').exists();assert not (p.parent/'analysis.json').exists();print('PASS: corrupted images / complete detection failure stop safely, stale analysis removed')
print('5/5 CLI smoke checks passed')
