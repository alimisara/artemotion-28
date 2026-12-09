"""Check the statistical estimands on small worked examples."""
import unittest

import numpy as np
import pandas as pd

from research.metrics import vote_log_loss
from research.st2_multilingual.evaluation import (
    BASELINE, CATBOOST, LOGISTIC, MODELS, bootstrap_metrics, entropy, omission_summaries,
)


class StatisticalChecks(unittest.TestCase):
    def test_entropy_identity_boundaries(self):
        p = np.array([0., .2, .5, 1.])
        np.testing.assert_allclose(entropy(p), [0, .7219280948873623, 1, 0])
        np.testing.assert_allclose(vote_log_loss(p * 10, np.full(len(p), 10), np.full(len(p), .5)), 1)

    def test_bootstrap_point_value_preserves_hierarchy(self):
        # Target X has two source partners with unequal painting counts.
        # Target Y has one source and must still weigh as much as X.
        frame = pd.DataFrame({
            "painting": ["a", "b", "a", "c"],
            "target_language": ["X", "X", "X", "Y"],
            "source_language": ["S", "S", "T", "S"],
            "k": [5, 5, 5, 5], "n": [5, 5, 5, 5],
        })
        for model in MODELS:
            frame[model] = .5
        frame[LOGISTIC] = [0.5, 0.5, 0.25, 0.25]
        result = bootstrap_metrics(frame, 200, 42)
        global_row = result.query("scope == 'All targets' and candidate == @LOGISTIC and reference == @BASELINE").iloc[0]
        self.assertEqual(global_row["delta_bits"], .75)
        self.assertEqual(global_row["source_target_pairs"], 3)
        self.assertTrue(global_row["replicates_missing_targets"] > 0)
        self.assertTrue(np.isnan(global_row["lower_95_bits"]))

    def test_source_global_summary_gives_equal_weight_to_observed_targets(self):
        frame = pd.DataFrame({
            "model": [CATBOOST] * 4,
            "source_language": ["S"] * 4,
            "target_language": ["X", "X", "X", "Y"],
            "n_remaining": [1, 1, 1, 0],
            "full_loss_bits": [.5] * 4,
            "ablated_loss_bits": [.5, .5, .5, 1.5],
            "delta_bits": [0, 0, 0, 1],
        })
        pairs, summary = omission_summaries(frame, 200, 42)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs["zero_source_paintings"].sum(), 1)
        self.assertTrue(pairs["lower_95_bits"].isna().all())
        self.assertEqual(summary.iloc[0]["mean_delta_bits"], .5)


if __name__ == "__main__":
    unittest.main()
