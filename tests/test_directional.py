import json, unittest
from pathlib import Path
import numpy as np
from arim import k5_shape, acg_score, conditional_score, bca_ci, exact_signflip

class TestDirectional(unittest.TestCase):
    def test_invariance(self):
        K=np.diag([2.,.7,.3]); u=np.array([1.,2.,3.]);u/=np.linalg.norm(u)
        self.assertAlmostEqual(acg_score(K,u),acg_score(10*K,u),places=12)
        self.assertAlmostEqual(acg_score(K,u),acg_score(K,-u),places=12)
        self.assertAlmostEqual(acg_score(np.eye(3),u),-np.log(4*np.pi),places=12)
        self.assertAlmostEqual(conditional_score(K,u,0),-np.log(4*np.pi),places=12)
    def test_shape(self):
        p=json.loads((Path(__file__).resolve().parents[1]/'config'/'frozen_directional_parameters.json').read_text())['iLK']
        K=k5_shape(np.array([1.,2.,3.]),np.diag([200.,20.,4.]),np.diag([.2,.02,0.]),p)
        self.assertAlmostEqual(np.trace(K),3.)
        self.assertGreater(np.linalg.eigvalsh(K)[0],0)
    def test_stats(self):
        x=np.arange(1.,11.)
        self.assertAlmostEqual(exact_signflip(x),2/1024)
        lo,hi=bca_ci(x)
        self.assertLess(lo,x.mean());self.assertGreater(hi,x.mean())
if __name__=='__main__':unittest.main()
