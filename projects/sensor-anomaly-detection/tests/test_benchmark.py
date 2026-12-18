import unittest
from pathlib import Path
import tempfile
import numpy as np
from benchmark import generate, features, make_split, robust_scores, evaluate, KINDS, N, FEATURES

class BenchmarkTests(unittest.TestCase):
    def test_generation_repeatable(self):
        for kind in KINDS:
            np.testing.assert_array_equal(generate(kind, np.random.default_rng(42)), generate(kind, np.random.default_rng(42)))
    def test_features(self):
        self.assertEqual(len(features(np.ones(N))), len(FEATURES))
        self.assertTrue(np.isfinite(features(np.ones(N))).all())
        with self.assertRaises(ValueError):
            features(np.zeros(4))
    def test_split_counts(self):
        wave, labels, x = make_split(np.random.default_rng(7), {"normal": 5, "spike": 3})
        self.assertEqual(wave.shape, (8,N))
        self.assertEqual(x.shape, (8,len(FEATURES)))
        self.assertEqual(sum(labels == "spike"), 3)
    def test_baseline(self):
        train = np.array([[0.,0.],[1.,1.],[-1.,-1.]])
        s = robust_scores(train,np.array([[0.,0.],[10.,10.]]))
        self.assertGreater(s[1],s[0])
    def test_full_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            r = evaluate(42,d)
            self.assertEqual(len(r),2)
            self.assertTrue(((r.f1 >= 0) & (r.f1 <= 1)).all())
            self.assertTrue((r[["tn","fp","fn","tp"]].sum(axis=1) == 500).all())
            self.assertTrue((Path(d)/"benchmark.png").is_file())

if __name__ == "__main__":
    unittest.main()
