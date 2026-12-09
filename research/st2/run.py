"""Compare ST2 models with grouped training selection and official Development inputs."""
import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import KEYS, load_annotations, load_phase, painting_folds, sentiment_groups
from research.metrics import st2_scores, vote_log_loss
from research.runtime import run_manifest, save_manifest
from research.submission import validate_zip, write_submission
from research.st2.model import (
    BASELINE, CATBOOST, LOGISTIC, SHRINKAGES, Scenarios,
    fit_candidates, from_phase, make_predictions, ordered_training_blend, priors, simulate,
)

FOCUS = "Swahili"
MULTILINGUAL = "multilingual"
METHODS = [BASELINE, *SHRINKAGES, LOGISTIC, CATBOOST]


def subset(scenarios, paintings):
    return Scenarios(*(frame.loc[frame["painting"].isin(paintings)]
                       if not frame.empty else frame
                       for frame in [scenarios.sources, scenarios.targets, scenarios.triples]))


def selection_metric(selection_scope):
    """Map the scope to a training CV column, keeping historical column names."""
    return {
        MULTILINGUAL: "all_target_log_loss",
        FOCUS: "swahili_log_loss",
    }.get(selection_scope, "selection_target_log_loss")


def select_candidate(cv, selection_scope=MULTILINGUAL):
    """Minimize mean fold loss over nonbaseline models supported on every fold."""
    metric = selection_metric(selection_scope)
    if metric not in cv.columns:
        raise ValueError(f"CV does not contain the {selection_scope} selection metric")
    if metric == "selection_target_log_loss" and (
        "selection_target_language" not in cv.columns
        or not cv["selection_target_language"].eq(selection_scope).all()
    ):
        raise ValueError(f"CV metrics do not match the requested target {selection_scope}")
    candidates = cv.loc[cv["model"].ne(BASELINE), ["model", "fold", metric]]
    if candidates.empty or candidates.duplicated(["model", "fold"]).any():
        raise ValueError("Expected one result per candidate and painting fold")
    expected_folds = cv["fold"].nunique()
    if (not candidates.groupby("model")["fold"].nunique().eq(expected_folds).all()
            or not np.isfinite(candidates[metric]).all()):
        raise ValueError(f"Every candidate needs a finite {selection_scope} score on every fold")
    # groupby sorts names, and idxmin retains their order when losses tie.
    return str(candidates.groupby("model")[metric].mean().idxmin())


def summary(rows, candidates, evaluation=False, selection_scope=MULTILINGUAL):
    results = []
    for name in candidates:
        scored = st2_scores(rows.assign(p_positive=rows[name]), evaluation=evaluation)
        targets = scored["by_target"]
        swahili = targets.loc[FOCUS] if FOCUS in targets.index else {}
        result = {"model": name, "all_target_log_loss": scored["log_loss"],
                  "swahili_log_loss": swahili.get("log_loss", np.nan),
                  "swahili_source_partners": int(swahili.get("sources", 0)),
                  "swahili_ranked": bool(swahili.get("ranked", False))}
        if selection_scope not in (MULTILINGUAL, FOCUS):
            result["selection_target_language"] = selection_scope
            result["selection_target_log_loss"] = (
                targets["log_loss"].get(selection_scope, np.nan))
        results.append(result)
    return pd.DataFrame(results)


def choose_candidate(train, scenarios, candidates, folds, seed, use_catboost,
                     selection_scope=MULTILINGUAL):
    scores = []
    for fold, group in folds.groupby("fold"):
        holdout = set(group["painting"])
        fitting = train.loc[~train["painting"].isin(holdout)]
        prior, pooled = priors(fitting)
        models = fit_candidates(subset(scenarios, set(fitting["painting"])), prior, pooled,
                                seed, use_catboost)
        weight = ordered_training_blend(fitting, prior)
        rows = make_predictions(subset(scenarios, holdout), prior, pooled, models, weight)
        scores.append(summary(rows, candidates, selection_scope=selection_scope)
                      .assign(fold=int(fold)))
    cv = pd.concat(scores, ignore_index=True)
    return select_candidate(cv, selection_scope), cv


def leave_one_source_out(scenarios, scored, chosen, prior, pooled, models, weight):
    """Ablate one revealed language while keeping the same Swahili target paintings."""
    swahili = scored.loc[scored["target_language"].eq(FOCUS)].drop_duplicates("painting")
    rows = []
    for source, group in scenarios.sources.groupby("source_language"):
        subset_rows = swahili[swahili["painting"].isin(group["painting"])].copy()
        if subset_rows.empty:
            continue
        one_source = subset(scenarios, set(subset_rows["painting"]))
        ablated = make_predictions(one_source, prior, pooled, models, weight, omit=source)
        ablated = ablated.loc[ablated["target_language"].eq(FOCUS)].drop_duplicates("painting")
        data = subset_rows.merge(ablated[["painting", chosen]], on="painting", validate="one_to_one",
                                 suffixes=("", "_ablated"))
        base = vote_log_loss(data["k"], data["n"], data[chosen]).mean()
        omit = vote_log_loss(data["k"], data["n"], data[f"{chosen}_ablated"]).mean()
        rows.append((source, len(data), base, omit, omit - base))
    return pd.DataFrame(rows, columns=["omitted_source", "swahili_paintings", "full_loss",
                                        "ablated_loss", "delta_bits"]).sort_values(
                                            "delta_bits", ascending=False)


def swahili_bootstrap(scored, candidate, seed):
    """Paired painting bootstrap of the Swahili source-macro loss difference."""
    target = scored.loc[scored["target_language"].eq(FOCUS)]
    loss = vote_log_loss(target["k"], target["n"], target[candidate])
    reference = vote_log_loss(target["k"], target["n"], target[BASELINE])
    deltas = target.assign(delta=loss - reference).pivot(
        index="painting", columns="source_language", values="delta").to_numpy()
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(deltas), np.full(len(deltas), 1 / len(deltas)), size=2000)
    present = counts @ np.isfinite(deltas).astype(float)
    summed = counts @ np.nan_to_num(deltas)
    sample = np.nanmean(np.divide(summed, present, out=np.full_like(summed, np.nan),
                                  where=present > 0), axis=1)
    lo, hi = np.quantile(sample, [.025, .975])
    return {"delta_bits": float(np.nanmean(np.nanmean(deltas, axis=0))),
            "percentile_95_lower": float(lo), "percentile_95_upper": float(hi),
            "n_paintings": len(deltas), "bootstrap_replicates": len(sample)}


def run(root, out, seed=42, phase="dev", use_catboost=False, selection_scope=MULTILINGUAL):
    root, out = Path(root).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = load_phase(root, "st2", phase)
    revealed = from_phase(inputs)
    groups = sentiment_groups(load_annotations(root))
    train = groups.loc[groups["split"].eq("train")]
    if selection_scope != MULTILINGUAL and selection_scope not in set(train["language"]):
        raise ValueError(f"No eligible training groups for target {selection_scope}")
    scenarios = simulate(train, n_masks=3, seed=seed)
    candidates = METHODS if use_catboost else METHODS[:-1]
    folds = painting_folds(train, n_splits=3, seed=seed)
    folds.to_csv(out / "painting_folds.csv", index=False)
    selected, cv = choose_candidate(train, scenarios, candidates, folds, seed, use_catboost,
                                    selection_scope)
    cv.to_csv(out / "training_cv.csv", index=False)
    print(f"Selected on three painting folds using {selection_scope} log loss: {selected}",
          flush=True)

    prior, pooled = priors(train)
    weight = ordered_training_blend(train, prior)
    models = fit_candidates(scenarios, prior, pooled, seed, use_catboost)
    predictions = make_predictions(revealed, prior, pooled, models, weight)
    if phase == "dev":
        gold = groups.loc[groups["split"].eq("val")].rename(columns={"language": "target_language"})
        scored = predictions.merge(gold[["painting", "target_language", "k", "n"]],
                                   on=["painting", "target_language"], validate="many_to_one")
        if len(scored) != len(inputs):
            raise ValueError("Development gold lacks one or more phase targets")
        scores = pd.concat([summary(scored, candidates, selection_scope=selection_scope)
                            .assign(protocol="development"),
                            summary(scored, candidates, evaluation=True,
                                    selection_scope=selection_scope).assign(
                                protocol="evaluation_support_emulation")], ignore_index=True)
        scores.to_csv(out / "metrics.csv", index=False)
        scored.to_csv(out / "scored_development.csv", index=False)
        print(scores.to_string(index=False), flush=True)
        if scored["target_language"].eq(FOCUS).any():
            leave_one_source_out(revealed, scored, selected, prior, pooled, models, weight).to_csv(
                out / "swahili_source_ablation.csv", index=False)
            save_manifest(out / "swahili_paired_bootstrap.json",
                          swahili_bootstrap(scored, selected, seed))
    key = KEYS["st2"]
    for name in candidates:
        predictions[key + [name]].rename(columns={name: "p_positive"}).to_csv(
            out / f"predictions_{name}.csv", index=False)
    official = predictions[key + [selected]].rename(columns={selected: "p_positive"})
    archive = write_submission(out / f"st2_{phase}_submission.zip", "st2", inputs,
                               {"predictions.csv": official})
    validate_zip(archive, "st2", inputs)
    manifest = run_manifest(root, seed=seed, inputs=[
        "annotations/artelingo28_train_val.csv", f"phase_inputs/{phase}/st2_test.csv"])
    manifest.update({"selected": selected, "reference_weight": weight, "phase": phase,
                     "selection": f"Mean {selection_scope} log loss across 3 training painting folds",
                     "selection_scope": selection_scope,
                     "selection_metric": selection_metric(selection_scope),
                     "training_masks_per_painting": 3,
                     "shrinkage_lambda": SHRINKAGES, "binomial_C": .03,
                     "catboost": {"version": version("catboost"), "iterations": 120,
                                  "depth": 4, "learning_rate": .05} if use_catboost else None})
    save_manifest(out / "manifest.json", manifest)
    return scores if phase == "dev" else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phase", choices=["dev", "test"], default="dev")
    parser.add_argument("--catboost", action="store_true")
    parser.add_argument(
        "--selection-scope", default=MULTILINGUAL,
        help="multilingual (default), or the exact target language name, e.g. Swahili",
    )
    args = parser.parse_args()
    run(args.root, args.out, args.seed, args.phase, args.catboost, args.selection_scope)
