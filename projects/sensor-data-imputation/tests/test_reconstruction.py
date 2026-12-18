import unittest
import numpy as np
from experiment import reconstruct,make_mask
class TestReconstruction(unittest.TestCase):
    def test_linear(self):
        x=np.array([0.,np.nan,np.nan,3.]);m=np.isnan(x)
        np.testing.assert_array_equal(reconstruct(x,m,"linear"),np.arange(4.))
    def test_preserve_observed(self):
        x=np.array([0.,np.nan,2.,4.]);m=np.isnan(x)
        for method in ["linear","median","forward_fill"]:
            r=reconstruct(x,m,method)
            np.testing.assert_array_equal(r[~m],x[~m])
            self.assertTrue(np.isfinite(r).all())
    def test_masks(self):
        for kind in ["random","burst"]:
            m=make_mask(128,kind,np.random.default_rng(1))
            self.assertEqual(m.sum(),26)
            self.assertFalse(m[0] or m[-1])
if __name__=="__main__": unittest.main()
