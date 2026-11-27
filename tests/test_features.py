import unittest
import numpy as np
from arim.features import mind_probe_design, fit_mind_landscape

class TestFeatures(unittest.TestCase):
    def test_probe_design_and_quadratic_recovery(self):
        d=mind_probe_design(1.)
        self.assertEqual(d.shape,(27,3))
        self.assertTrue(np.any(np.all(d==0,axis=1)))
        h=np.array([[2.,.2,0.],[.2,1.,.1],[0.,.1,.5]])
        g=np.array([.3,-.2,.1])
        y=1.2+d@g+.5*np.einsum("ni,ij,nj->n",d,h,d)
        fit=fit_mind_landscape(d,y)
        self.assertTrue(np.allclose(fit["gradient"],g,atol=1e-12))
        self.assertTrue(np.allclose(fit["hessian"],h,atol=1e-12))
        self.assertTrue(np.allclose(fit["hessian_positive"],h,atol=1e-12))

if __name__=="__main__": unittest.main()
