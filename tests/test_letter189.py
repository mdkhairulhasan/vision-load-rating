"""Test rectangular measured board geometry with synthetic images/points (no RAW required)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import cv2
import numpy as np
from vdm.calib import make_board, BoardDetector, board_xy_scale, calibrate
from vdm.config import load_config
from vdm.pose import plane_pose

class MeasuredBoard(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.spec = self.cfg['boards']['Letter189']
        self.board = make_board(self.spec)

    def test_config_and_nominal(self):
        np.testing.assert_allclose(board_xy_scale(self.spec), [1, 189/192])
        np.testing.assert_allclose(board_xy_scale(self.cfg['boards']['Letter']), [1, 1])
        with self.assertRaises(ValueError):
            board_xy_scale(dict(self.spec, measured_height_mm=0))
        trial = load_config(Path(__file__).resolve().parents[1]/'config/trial.yaml')
        self.assertEqual(trial['boards']['Letter189'], self.spec)
        self.assertEqual(self.cfg['calibration']['max_rms_px'], .3)
        self.assertEqual(trial['calibration']['max_rms_px'], 1.)

    def test_detector_scaled_geometry_same_ids_and_pixels(self):
        # Compress physical board vertically, pad to simulate a clean photograph.
        im = self.board.generateImage((1320, 960), marginSize=0, borderBits=1)
        im = cv2.resize(im, (1320,945), interpolation=cv2.INTER_LINEAR)
        im = cv2.copyMakeBorder(im,100,100,100,100,cv2.BORDER_CONSTANT,value=255)
        obj0,img0=BoardDetector(self.board).detect(im)
        obj,img=BoardDetector(self.board,spec=self.spec).detect(im)
        self.assertEqual(len(obj),70)
        np.testing.assert_allclose(img,img0)
        np.testing.assert_allclose(obj[:,0],obj0[:,0])
        np.testing.assert_allclose(obj[:,1],obj0[:,1]*189/192)
        np.testing.assert_allclose(np.unique(obj[:,1]),np.arange(1,8)*23.625)
        np.testing.assert_allclose(np.unique(obj[:,0]),np.arange(1,11)*24)

    def test_calibration_and_pose_known_truth(self):
        nominal=self.board.getChessboardCorners().astype(np.float32)
        actual=nominal.copy();actual[:,:2]*=board_xy_scale(self.spec)
        K=np.array([[13982.,0,2015.5],[0,13982.,1511.5],[0,0,1.]])
        d=np.zeros(5); rng=np.random.default_rng(123)
        imgs=[]; poses=[]
        for i in range(20):
            rv=rng.uniform(-.4,.4,3);R=cv2.Rodrigues(rv)[0]
            tv=np.array([rng.uniform(-90,90),rng.uniform(-65,65),rng.uniform(1900,2150)])-R@np.array([132,94.5,0])
            imgs.append(cv2.projectPoints(actual,rv,tv,K,d)[0].reshape(-1,2).astype(np.float32));poses.append((rv,tv))
        corrected=calibrate([actual]*20,imgs,(4032,3024),'full',K,min_views=12)
        original=calibrate([nominal]*20,imgs,(4032,3024),'full',K,min_views=12)
        print(f'Known-truth synthetic RMS: nominal {original["rms"]:.6f} px; corrected {corrected["rms"]:.6f} px')
        self.assertLess(corrected['rms'],.001)
        self.assertGreater(original['rms'], corrected['rms']*10)
        np.testing.assert_allclose(corrected['K'],K,atol=1)
        rv,tv,sd,rms=plane_pose(actual,imgs[0],K,d)
        np.testing.assert_allclose(tv,poses[0][1],atol=.01)
        np.testing.assert_allclose(rv,poses[0][0],atol=1e-5)
        self.assertLess(rms,.001)

if __name__=='__main__':unittest.main(verbosity=2)
