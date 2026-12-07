from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from research.data import emotion_rows, load_annotations, load_phase, painting_folds, sentiment_groups
from research.metrics import st1_decoy_check, st1_scores, st2_scores, st3_scores, vote_log_loss
from research.submission import validate_submission, validate_zip, write_submission

ROOT = Path(__file__).resolve().parents[1]


class ResearchChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.annotations = load_annotations(ROOT)
        cls.groups = sentiment_groups(cls.annotations)

    def test_data_and_folds(self):
        self.assertEqual(len(emotion_rows(self.annotations)), 160504)
        self.assertEqual(self.groups.groupby("split").size().to_dict(),
                         {"train": 16019, "val": 849})
        train = self.annotations.loc[self.annotations["split"].eq("train")]
        folds = painting_folds(train)
        pd.testing.assert_frame_equal(folds.reset_index(drop=True),
                                      painting_folds(train.iloc[::-1]).reset_index(drop=True))
        self.assertEqual(folds["painting"].nunique(), 1572)
        self.assertEqual(folds["fold"].nunique(), 5)
        with self.assertRaises(ValueError):
            painting_folds(self.annotations)

    def test_st1_scores(self):
        rows = pd.DataFrame({"language": ["A", "A", "B"], "emotion": ["awe", "awe", "fear"],
                             "label": ["awe", "anger", "fear"]})
        self.assertAlmostEqual(st1_scores(rows)["macro"]["macro_f1"], 5 / 6)
        self.assertEqual(st1_decoy_check(["awe"], ["awe"], ["awe"])["agreement"], 1)
        self.assertLess(st1_decoy_check(["awe"] * 5, ["awe"] * 5, ["fear"] * 5)["p_value"], .05)

    def test_st2_reference_development_score(self):
        train = self.groups.loc[self.groups["split"].eq("train")]
        val = self.groups.loc[self.groups["split"].eq("val")]
        pooled = train.groupby("language")[["k", "n"]].sum()
        prior = pooled["k"] / pooled["n"]
        phase = load_phase(ROOT, "st2")
        rows = phase.merge(val.rename(columns={"language": "target_language"}),
                           on=["painting", "target_language"], validate="many_to_one")
        self.assertEqual(len(rows), len(phase))
        rows["p_positive"] = .55 * rows["source_p_positive"] + .45 * rows["target_language"].map(prior)
        self.assertAlmostEqual(st2_scores(rows)["log_loss"], .795384, places=5)
        self.assertAlmostEqual(st2_scores(rows, evaluation=True)["log_loss"], .788533, places=5)
        self.assertAlmostEqual(vote_log_loss(5, 5, 1), -np.log2(.99))

    def test_st3_prior_control(self):
        train = self.groups.loc[self.groups["split"].eq("train")]
        pooled = train.groupby("language")[["k", "n"]].sum()
        rows = load_phase(ROOT, "st3").merge(
            self.groups.loc[self.groups["split"].eq("val")], on=["painting", "language"],
            suffixes=("", "_gold"), validate="one_to_one")
        rows["p_positive"] = rows["language"].map(pooled["k"] / pooled["n"])
        scores = st3_scores(rows)
        self.assertAlmostEqual(scores["contrast"], .364394, places=5)
        self.assertAlmostEqual(scores["log_loss"], .867758, places=5)

    def test_archive_contracts(self):
        with TemporaryDirectory() as directory:
            for task in ("st1", "st2", "st3"):
                with self.subTest(task=task):
                    phase = load_phase(ROOT, task)
                    if task == "st1":
                        frame = phase[["id"]].assign(label="awe")
                        predictions = {"predictions_text.csv": frame,
                                       "predictions_multimodal.csv": frame}
                    else:
                        columns = (["source_language", "target_language"] if task == "st2"
                                   else ["language"])
                        frame = phase[["painting", *columns]].assign(p_positive=.5)
                        predictions = {"predictions.csv": frame}
                    path = write_submission(Path(directory) / f"{task}.zip", task, phase, predictions)
                    validate_zip(path, task, phase)
                    broken = {key: value.iloc[:-1] for key, value in predictions.items()}
                    with self.assertRaises(ValueError):
                        validate_submission(task, phase, broken)
