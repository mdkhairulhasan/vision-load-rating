#!/usr/bin/env python3
"""Focused regressions for V2 audit; no lab data or RAW decoding required."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import cv2
from vdm.config import load_config
from vdm.calib import load_calibration,calibrate
from vdm.validation import focal_problem,expected_keys,calibration_identity,validate_keys
from vdm.pose import point_to_plane_mm
from vdm.stats import run_metrics
from vdm.exif import read_exif

def mod(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
idx=mod('04_index_frames');trk=mod('05_track');an=mod('06_analyze_run');summary=mod('07_summarize');mc=mod('08_monte_carlo')

class Regression(unittest.TestCase):
    def setUp(self): self.cfg=load_config()
    def test_calibration_rejects_bad_rms_view_count_identity(self):
        base=dict(K=[[2200,0,800],[0,2200,600],[0,0,1]],dist=[0]*5,camera='DSLR250',standoff_m=2.,raw=self.cfg['raw'],status='PASS',rms_px=.15,n_views_used=18,image_size=[1600,1200],synthetic=False)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'cal.json'
            for change in [dict(rms_px=1.2),dict(n_views_used=3),dict(status='FAIL'),dict(camera='DSLR55'),dict(standoff_m=3),dict(synthetic=True),dict(raw={}),dict(K=[[0,0,0],[0,1,0],[0,0,1]])]:
                p.write_text(json.dumps(dict(base,**change)))
                with self.subTest(change=change),self.assertRaises(ValueError):load_calibration(p,self.cfg,'DSLR250',2.)
            p.write_text(json.dumps(base));self.assertEqual(load_calibration(p,self.cfg,'DSLR250',2.)['camera'],'DSLR250')
    def test_min_calibration_views(self):
        with self.assertRaises(RuntimeError):calibrate([None]*3,[None]*3,(800,600),min_views=12)
    def test_identity_mismatch(self):
        with self.assertRaises(ValueError):calibration_identity('DSLR250_2m','DSLR55',None,self.cfg)
    def test_metadata_wrong_lens_missing_and_model(self):
        for f in [60,None,float('nan')]:self.assertTrue(focal_problem({'focal_mm':f},'DSLR250',self.cfg))
        self.assertTrue(focal_problem({'focal_mm':6.7},'IPHONE5X',self.cfg,True))
        self.assertFalse(focal_problem({'focal_mm':250,'model':float('nan')},'DSLR250',self.cfg))
    def test_55mm_setup(self):
        from vdm.validation import run_info
        from vdm.config import nominal_mm_per_px
        from vdm.runs import setup_name
        self.assertEqual(calibration_identity('DSLR55_2m', None, None, self.cfg), ('DSLR55', 2.0))
        self.assertEqual(setup_name('DSLR', run_info('A-2-55',self.cfg)['lens_mm']), 'DSLR55')
        self.assertAlmostEqual(nominal_mm_per_px(self.cfg,'DSLR55',2), 8.6/55)
        self.assertFalse(focal_problem({'focal_mm':55,'model':'Canon EOS 60D'},'DSLR55',self.cfg))
        for f in [56,60,89,250,None]:
            self.assertTrue(focal_problem({'focal_mm':f},'DSLR55',self.cfg))
        with self.assertRaises(ValueError): run_info('A-2-60',self.cfg)
        with self.assertRaises(ValueError): calibration_identity('DSLR60_2m',None,None,self.cfg)
        self.assertFalse(focal_problem({'focal_mm':250},'DSLR250',self.cfg))
        self.assertFalse(focal_problem({'focal_mm':15.66},'IPHONE5X',self.cfg))
    def test_paired_mm_vs_px(self):
        a=pd.DataFrame({'cycle':[1,1],'state':[1,2],'ref_mm':[2,4],'cam_mm':[2.1,4.2],'err_mm':[.1,.2]})
        r=summary.paired_metrics(a,a,.1563636364,.1430395913)
        self.assertAlmostEqual(r['rmse_ratio_mm'],1.)
        self.assertAlmostEqual(r['rmse_ratio'],.1563636364/.1430395913)
    def test_exif_keeps_valid_focal_when_time_missing(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'img.cr2';p.touch()
            result=type('Result',(),{'stdout':json.dumps([{'SourceFile':str(p),'FocalLength':250,'Model':'Canon EOS 60D'}])})()
            with patch('vdm.exif.shutil.which',return_value='exiftool'),patch('vdm.exif.subprocess.run',return_value=result):
                self.assertEqual(read_exif([p])[p.name]['focal_mm'],250)
    def test_log_rejects_missing_boundary_and_row(self):
        df=pd.DataFrame({'file':[f'IMG_{i:04d}.CR2' for i in range(6)]})
        log=pd.DataFrame({'cycle':[1]*3,'state':[0,1,2],'first':['IMG_0000.CR2',None,'IMG_0004.CR2']})
        for l in [log,log.drop(index=1),pd.concat([log,log.iloc[[0]]])]:
            with self.assertRaises(ValueError):idx.group_from_log(df.copy(),l,'first',expected_keys([1],3))
        log.loc[1,'first']='IMG_0002.CR2';out=idx.group_from_log(df.copy(),log,'first',expected_keys([1],3));self.assertEqual(out.state.tolist(),[0,0,1,1,2,2])
    def test_reference_baseline_and_duplicates(self):
        r=pd.DataFrame({'cycle':[1,1,2,2],'state':[0,1,0,1],'gauge_mm':[50,52,60,63]})
        for bad in [r.drop(index=2),pd.concat([r,r.iloc[[0]]]),r.assign(gauge_mm=[50,52,np.nan,63])]:
            with self.assertRaises(ValueError):an.build_reference(bad,'B',self.cfg,2,[1,2],1)
        out,_,_=an.build_reference(r,'B',self.cfg,2,[1,2],1);self.assertEqual(out.ref_mm.tolist(),[0,2,0,3])
    def test_nominal_or_measured_plates_alone_not_ground_truth(self):
        with self.assertRaises(SystemExit):an.build_reference(None,'A',self.cfg,7,[1],1)
        self.cfg['test_a']['plates_measured']=True
        with self.assertRaises(ValueError):an.build_reference(None,'A',self.cfg,7,[1],1)
    def test_normal_offset_not_depth_difference(self):
        a=np.radians(2);normal=np.array([-np.sin(a),0,np.cos(a)]);p=np.array([0,0,2000]);q=p+60*np.array([np.cos(a),0,np.sin(a)])
        self.assertGreater(abs(q[2]-p[2]),2.);self.assertAlmostEqual(point_to_plane_mm(q,p,normal),0.,places=9)
    def test_corrupted_image_recoverable(self):
        with patch.object(trk,'_measure_inner',side_effect=RuntimeError('bad raw')):
            r=trk._measure('bad.CR2');self.assertEqual(r['detected'],0);self.assertIn('bad raw',r['error'])
    def test_pooled_rmse(self):
        g=pd.DataFrame({'x':[.1,.5],'n':[100,10]});self.assertAlmostEqual(summary.weighted(g,'x','n',True),np.sqrt(3.5/110))
    def test_paired_uses_only_common_loading_states(self):
        a=pd.DataFrame({'cycle':[1]*4,'state':[0,1,2,6],'ref_mm':[0,2,4,0],'cam_mm':[0,2.1,5,3],'err_mm':[0,.1,1,3]})
        b=a.iloc[[0,1,3]].copy();b.loc[b.state.eq(1),'err_mm']=.2
        r=summary.paired_metrics(a,b,1.,1.);self.assertEqual(r['n_common_states'],1);self.assertAlmostEqual(r['rmse_ratio'],2.)
    def test_additive_error_and_weighted_dof(self):
        d=pd.DataFrame({'cycle':[1]*5+[2]*5,'state':list(range(1,6))*2,'ref_mm':[2,4,6,8,10]*2});d['disp_mm']=d.ref_mm+.3;d['err_mm']=.3
        r=run_metrics(d,scale_mm_per_px=.1);self.assertAlmostEqual(r['intercept_mm'],.3);self.assertAlmostEqual(r['rel_bias'],0.);self.assertEqual(r['dof_state'],8)
    def test_invalid_not_decision_flip(self):
        z=np.zeros(10);case=dict(self.cfg['monte_carlo'],RF_C=.5,K_b=1.,R_true=1.)
        p,f,i,_=mc.simulate(5,-2,0,0,0,np.array([.1]),case,z,z);self.assertEqual((p[0],f[0],i[0]),(0,0,1))
    def test_nonmonotonic_grid(self):
        d=np.arange(1,6);mask=np.array([False,True,True,True,False]);self.assertEqual(mc.max_pass(d,mask),4);self.assertEqual(mc.passing_intervals(d,mask),[[2.,4.]])
    def test_additive_spread_lowers_probability(self):
        rng=np.random.default_rng(1);z,zb,zo=rng.normal(size=(3,10000));case=self.cfg['monte_carlo'];m=np.array([.2])
        a=mc.simulate(5,0,0,0,0,m,case,z,zb)[0][0];b=mc.simulate(5,0,0,0,0,m,case,z,zb,offset_sd=5,zo=zo)[0][0];self.assertLess(b,a)
    def test_extra_reference_sensitivity(self):
        rng=np.random.default_rng(1);z,zb,zr=rng.normal(size=(3,10000));case=self.cfg['monte_carlo'];m=np.array([.2]);a=mc.simulate(5,0,0,0,0,m,case,z,zb)[0][0];b=mc.simulate(5,0,0,0,0,m,case,z,zb,ref_std=.5,zr=zr)[0][0];self.assertLess(b,a)
    def test_worst_sensitivity(self):
        z=np.zeros(10);m=np.array([.1]);case=self.cfg['monte_carlo'];a=mc.simulate(5,.065,0,0,0,m,case,z,z)[0][0];b=mc.simulate(5,.065,0,0,0,m,dict(case,K_b=1),z,z)[0][0];self.assertEqual((a,b),(1,0))

if __name__=='__main__':unittest.main(verbosity=2)
