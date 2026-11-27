import json
from pathlib import Path
import unittest

import numpy as np

from arim.arim_v3 import ARIMV3


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "arim" / "frozen_v3" / "arim_v3_full_data_model.json"


class TestFrozenARIMV3Assets(unittest.TestCase):
    def test_both_frozen_radial_assets_score(self):
        spec = json.loads(MODEL.read_text(encoding="utf-8"))
        J = np.diag([3.0, 2.0, 1.0])
        Hpos = np.eye(3)
        d = np.array([1.0, 0.0, 0.0])
        e = np.array([1.0, 0.0, 0.0])
        for algorithm in ("iLK", "Elastix"):
            with self.subTest(algorithm=algorithm):
                predictor = ARIMV3(MODEL, algorithm)
                features = {
                    name: 0.0
                    for name in spec["algorithm_models"][algorithm]["feature_names"]
                }
                scale, nu = predictor._radial_parameters(features)
                risk = predictor.norm_risk(features, 2.0)
                score = predictor.score_residual(features, d, J, Hpos, e)
                self.assertGreater(scale, 0.0)
                self.assertGreater(nu, 0.0)
                self.assertGreaterEqual(risk, 0.0)
                self.assertLessEqual(risk, 1.0)
                self.assertTrue(np.isfinite(score["conditional_direction_logp"]))
                self.assertTrue(np.isfinite(score["logp"]))


if __name__ == "__main__":
    unittest.main()
