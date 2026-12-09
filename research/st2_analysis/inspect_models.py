"""Fit full-training ST2 candidates for coefficient/importance diagnostics."""

from pathlib import Path
import argparse
import json
import tempfile

import numpy as np
import pandas as pd

from research.data import load_annotations, sentiment_groups
from research.st2.model import (
    CATBOOST, LOGISTIC, TARGET, catboost_matrix, features, fit_candidates, priors, simulate,
)


def inspect_models(repository, output):
    output.mkdir(parents=True, exist_ok=True)
    groups = sentiment_groups(load_annotations(repository))
    train = groups.loc[groups["split"].eq("train")]
    prior, pooled = priors(train)
    scenarios = simulate(train, n_masks=3, seed=42)
    rows = features(scenarios, prior, pooled)
    fitted = fit_candidates(scenarios, prior, pooled, seed=42, use_catboost=True)
    numeric_names = rows.drop(columns=TARGET + ["k", "n"]).columns.tolist()
    logistic_names = numeric_names + [f"target_{x}" for x in prior.index] + [
        f"target_{x}:center" for x in prior.index
    ]
    logistic = fitted[LOGISTIC]
    coefficients = pd.DataFrame({
        "feature": ["(intercept)", *logistic_names],
        "coefficient": np.r_[logistic.intercept_, logistic.coef_[0]],
    })
    coefficients["coefficient_abs"] = coefficients["coefficient"].abs()
    coefficients = coefficients.sort_values("coefficient_abs", ascending=False)
    tree = fitted[CATBOOST]
    importance = pd.DataFrame({
        "feature": catboost_matrix(rows).columns,
        "prediction_values_change": tree.get_feature_importance(),
    }).sort_values("prediction_values_change", ascending=False)
    with tempfile.TemporaryDirectory() as tmp:
        exported = Path(tmp) / "model.json"
        tree.save_model(str(exported), format="json")
        model_description = json.loads(exported.read_text())

    split_types = pd.Series(
        [split["split_type"] for fitted_tree in model_description["oblivious_trees"]
         for split in fitted_tree.get("splits", []) or []],
        dtype="str",
    ).value_counts().to_dict()
    config = tree.get_all_params()
    details = {
        "source": "fresh full-Train inspection fit",
        "seed": 42,
        "masks_per_painting": 3,
        "target_rows": len(rows),
        "logistic_matrix_columns": len(logistic_names),
        "logistic_iterations": int(logistic.n_iter_[0]),
        "catboost_matrix_columns": importance.shape[0],
        "catboost_one_hot_max_size": config.get("one_hot_max_size"),
        "catboost_boosting_type": config.get("boosting_type"),
        "catboost_split_types": split_types,
    }
    coefficients.to_csv(output / "logistic_coefficients.csv", index=False)
    importance.to_csv(output / "catboost_feature_importance.csv", index=False)
    (output / "training_feature_inspection.json").write_text(json.dumps(details, indent=2) + "\n")
    return details, coefficients, importance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    details, coefficients, importance = inspect_models(args.repository, args.output)
    print(json.dumps(details, indent=2))
    print(coefficients.head(10).to_string(index=False))
    print(importance.head(10).to_string(index=False))
