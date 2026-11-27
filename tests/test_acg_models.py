import unittest
import numpy as np
from arim.acg_models import acg_logpdf, motion_shape, equal_weight_composite

class TestACGModels(unittest.TestCase):
    def test_uniform_and_axis_symmetry(self):
        u=np.array([1.,2.,-1.]); u/=np.linalg.norm(u)
        self.assertAlmostEqual(acg_logpdf(np.eye(3),u),-np.log(4*np.pi),places=12)
        s=np.diag([2.,.7,.3])
        self.assertAlmostEqual(acg_logpdf(s,u),acg_logpdf(s,-u),places=12)

    def test_motion_zero_and_trace(self):
        self.assertTrue(np.allclose(motion_shape(np.zeros(3),2.),np.eye(3)))
        s=motion_shape(np.array([1.,2.,3.]),1.4)
        self.assertAlmostEqual(float(np.trace(s)),3.,places=12)

    def test_fixed_composite(self):
        a=np.diag([2.,.7,.3]); b=np.diag([.5,1.,1.5])
        c=equal_weight_composite(a,b)
        self.assertAlmostEqual(float(np.trace(c)),3.,places=12)
        self.assertGreater(np.linalg.eigvalsh(c)[0],0)

if __name__=="__main__": unittest.main()
