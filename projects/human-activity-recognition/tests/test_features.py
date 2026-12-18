import unittest
import numpy as np
from experiment import features
class TestFeatures(unittest.TestCase):
    def test_constant(self):
        x=features(np.ones((4,6,128)))
        self.assertEqual(x.shape,(4,54))
        self.assertTrue(np.isfinite(x).all())
    def test_frequency(self):
        wave=np.sin(2*np.pi*5*np.arange(128)/50)
        x=features(wave.reshape(1,1,-1))
        self.assertAlmostEqual(x[0,7],5,delta=.4)
    def test_invalid(self):
        with self.assertRaises(ValueError): features(np.zeros((1,2,12)))
if __name__=="__main__": unittest.main()
