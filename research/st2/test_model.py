import unittest

import numpy as np
import pandas as pd

from research.st2.model import features, from_phase, priors, simulate


class ST2Checks(unittest.TestCase):
    def setUp(self):
        self.groups = pd.DataFrame({
            "painting": ["one"] * 4 + ["two"] * 4,
            "language": ["Swahili", "A", "B", "C"] * 2,
            "k": [3, 2, 4, 1, 1, 3, 2, 4],
            "n": [5] * 8,
        })
        self.groups["p_positive"] = self.groups["k"] / self.groups["n"]

    def test_masks_are_disjoint_reproducible_and_half_revealed(self):
        model_inputs = simulate(self.groups, 3, 42)
        again = simulate(self.groups.sample(frac=1, random_state=1), 3, 42)
        pd.testing.assert_frame_equal(model_inputs.sources, again.sources)
        pd.testing.assert_frame_equal(model_inputs.targets, again.targets)
        self.assertTrue(model_inputs.sources.groupby(["painting", "mask"]).size().eq(2).all())
        intersection = model_inputs.sources.merge(
            model_inputs.targets.rename(columns={"target_language": "source_language"}),
            on=["painting", "mask", "source_language"])
        self.assertTrue(intersection.empty)

    def test_reveal_deduplication_and_centered_features(self):
        phase = pd.DataFrame({"painting": ["new"] * 3, "source_language": ["A", "B", "A"],
                              "target_language": ["Swahili", "Swahili", "C"],
                              "source_p_positive": [.2, .8, .2]})
        scenarios = from_phase(phase)
        prior, overall = priors(self.groups)
        frame = features(scenarios, prior, overall)
        self.assertEqual(len(scenarios.sources), 2)
        np.testing.assert_allclose(frame["center"], ((.2-prior["A"]) + (.8-prior["B"]))/2)
        np.testing.assert_allclose(features(scenarios, prior, overall, omit="A")["center"],
                                   .8-prior["B"])
        self.assertTrue(frame["revealed"].eq(2).all())

    def test_reject_inconsistent_or_leaked_reveals(self):
        phase = pd.DataFrame({"painting": ["new", "new"], "source_language": ["A", "A"],
                              "target_language": ["Swahili", "C"],
                              "source_p_positive": [.2, .8]})
        with self.assertRaises(ValueError):
            from_phase(phase)
        phase.loc[1, "source_language"] = "Swahili"
        with self.assertRaises(ValueError):
            from_phase(phase)
