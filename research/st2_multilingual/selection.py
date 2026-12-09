"""Verify the historical ST2 run and package its multilingual CV winner."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from research.data import KEYS, load_annotations, load_phase, painting_folds, sentiment_groups
from research.runtime import save_manifest
from research.st2.run import FOCUS, METHODS, MULTILINGUAL, select_candidate, selection_metric, summary
from research.submission import validate_submission, validate_zip, write_submission


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize_cv(cv):
    """Mean and sample SD across the same three original painting-disjoint folds."""
    if set(cv["fold"]) != {0, 1, 2} or set(cv["model"]) != set(METHODS):
        raise ValueError("Expected all six archived ST2 models on the original three folds")
    if cv.duplicated(["fold", "model"]).any() or len(cv) != len(METHODS) * 3:
        raise ValueError("Expected exactly one CV result for each model and fold")
    table = cv.groupby("model", as_index=False).agg(
        all_target_mean_bits=("all_target_log_loss", "mean"),
        all_target_sample_sd_bits=("all_target_log_loss", "std"),
        swahili_mean_bits=("swahili_log_loss", "mean"),
        swahili_sample_sd_bits=("swahili_log_loss", "std"),
    )
    table["all_target_rank"] = table["all_target_mean_bits"].rank(method="min").astype(int)
    table["swahili_rank"] = table["swahili_mean_bits"].rank(method="min").astype(int)
    return table.sort_values(["all_target_rank", "model"]).reset_index(drop=True)


def verify_original_predictions(source, phase, groups, scored, model_names):
    key = KEYS["st2"]
    by_key = phase.merge(scored, on=key, how="outer", validate="one_to_one", indicator=True,
                         suffixes=("_official_input", ""))
    if (not by_key["_merge"].eq("both").all()
            or not np.array_equal(by_key["source_p_positive_official_input"],
                                  by_key["source_p_positive"])):
        raise ValueError("Archived scored rows must match every official Development input")

    validation = groups.loc[groups["split"].eq("val")].rename(
        columns={"language": "target_language"})
    by_target = scored.merge(validation[["painting", "target_language", "k", "n"]],
                             on=["painting", "target_language"], how="left",
                             validate="many_to_one", suffixes=("", "_gold"))
    if not (by_target["k"].eq(by_target["k_gold"]).all()
            and by_target["n"].eq(by_target["n_gold"]).all()):
        raise ValueError("Archived target vote counts disagree with public Development gold")

    predictions = {}
    for name in model_names:
        path = source / f"predictions_{name}.csv"
        frame = pd.read_csv(path, float_precision="round_trip")
        validate_submission("st2", phase, {"predictions.csv": frame})
        match = scored[key + [name]].merge(frame, on=key, validate="one_to_one")
        if not np.allclose(match[name], match["p_positive"], rtol=0, atol=1e-12):
            raise ValueError(f"{path.name} disagrees with archived scored predictions")
        predictions[name] = frame
    return predictions


def build_selection(root, source, out):
    """Re-rank with Train CV alone and export verified, unchanged candidate values."""
    root, source, out = (Path(path).resolve() for path in (root, source, out))
    if out == source or source in out.parents:
        raise ValueError("Use an output directory outside the historical run")
    archived_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    phase_file = "phase_inputs/dev/st2_test.csv"
    annotation_file = "annotations/artelingo28_train_val.csv"
    expected = {file: sha256(root / file) for file in (phase_file, annotation_file)}
    if archived_manifest.get("phase") != "dev" or archived_manifest["inputs_sha256"] != expected:
        raise ValueError("Archive and official input digests do not match")

    cv = pd.read_csv(source / "training_cv.csv")
    table = summarize_cv(cv)
    multilingual = select_candidate(cv)
    swahili = select_candidate(cv, FOCUS)
    if swahili != archived_manifest["selected"]:
        raise ValueError("Archived Swahili selection does not match the original fold scores")

    groups = sentiment_groups(load_annotations(root))
    train = groups.loc[groups["split"].eq("train")]
    actual_folds = pd.read_csv(source / "painting_folds.csv").sort_values("painting")
    expected_folds = painting_folds(train, n_splits=3, seed=archived_manifest["seed"])
    pd.testing.assert_frame_equal(actual_folds.reset_index(drop=True),
                                  expected_folds.reset_index(drop=True))
    phase = load_phase(root, "st2", "dev")
    scored = pd.read_csv(source / "scored_development.csv", float_precision="round_trip")
    predictions = verify_original_predictions(source, phase, groups, scored, METHODS)
    scores = pd.concat([
        summary(scored, METHODS).assign(protocol="development"),
        summary(scored, METHODS, evaluation=True).assign(protocol="evaluation_support_emulation"),
    ], ignore_index=True)
    archived_scores = pd.read_csv(source / "metrics.csv")
    pd.testing.assert_frame_equal(scores, archived_scores, atol=1e-12, rtol=0)
    best_development = scores.loc[scores["protocol"].eq("development")].sort_values(
        "all_target_log_loss")["model"].iat[0]

    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "training_cv_ranking.csv", index=False)
    copyfile(source / "training_cv.csv", out / "training_cv.csv")
    copyfile(source / "painting_folds.csv", out / "painting_folds.csv")
    scores.to_csv(out / "metrics.csv", index=False)
    copyfile(source / f"predictions_{multilingual}.csv", out / "predictions_selected.csv")
    archive = write_submission(out / "st2_dev_submission.zip", "st2", phase,
                               {"predictions.csv": predictions[multilingual]})
    validate_zip(archive, "st2", phase)
    submitted = pd.read_csv(archive, float_precision="round_trip")
    pd.testing.assert_frame_equal(submitted, predictions[multilingual], check_exact=True)

    files = ("manifest.json", "training_cv.csv", "painting_folds.csv", "metrics.csv",
             "scored_development.csv", *(f"predictions_{name}.csv" for name in METHODS))
    manifest = {
        "selection": "Mean all-target log loss across three painting-disjoint Train folds",
        "selection_scope": MULTILINGUAL,
        "selection_metric": selection_metric(MULTILINGUAL),
        "selection_source": "Archived Train cross-validation",
        "selected": multilingual,
        "historical_swahili_selected": swahili,
        "development_best_descriptive": str(best_development),
        "development_rows": len(phase),
        "candidate_refits": 0,
        "source_experiment": source.name,
        "source_fit_commit": archived_manifest["git_commit"],
        "source_fit_seed": archived_manifest["seed"],
        "source_fit_manifest": archived_manifest,
        "source_artifact_sha256": {file: sha256(source / file) for file in files},
        "inputs_sha256": expected,
        "submission_file": archive.name,
        "submission_csv_sha256": sha256(out / "predictions_selected.csv"),
        "submission_zip_validated": True,
    }
    save_manifest(out / "manifest.json", manifest)
    return table, manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    ranking, report = build_selection(
        args.root, args.source or args.root / "results/original-st2",
        args.out or args.root / "results/st2-multilingual-selection",
    )
    print(ranking.to_string(index=False))
    print("Selected from archived Train folds:", report["selected"])
