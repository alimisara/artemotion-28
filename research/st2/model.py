"""Mask-aware ST2 models trained only on eligible groups from training paintings."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from research.data import KEYS
from research.metrics import vote_log_loss

SCENARIO = ["painting", "mask"]
TARGET = SCENARIO + ["target_language"]
BASELINE = "official_blend"
CATBOOST = "catboost"
LOGISTIC = "binomial"
SHRINKAGES = {"shrinkage_0.5": .5, "shrinkage_2": 2, "shrinkage_5": 5}


@dataclass
class Scenarios:
    sources: pd.DataFrame
    targets: pd.DataFrame
    triples: pd.DataFrame


def simulate(groups, n_masks, seed):
    """Reveal floor(L / 2) languages uniformly for each eligible training painting."""
    rng = np.random.default_rng(seed)
    sources, targets = [], []
    for painting, group in groups.sort_values(["painting", "language"]).groupby("painting"):
        if len(group) < 2:
            continue
        languages = group["language"].to_numpy()
        p = group["p_positive"].to_numpy()
        k, n = group["k"].to_numpy(), group["n"].to_numpy()
        for mask in range(n_masks):
            perm = rng.permutation(len(group))
            revealed, hidden = np.split(perm, [len(group) // 2])
            sources.extend((painting, mask, languages[i], p[i]) for i in revealed)
            targets.extend((painting, mask, languages[i], k[i], n[i]) for i in hidden)
    source = pd.DataFrame(sources, columns=SCENARIO + ["source_language", "source_p_positive"])
    target = pd.DataFrame(targets, columns=TARGET + ["k", "n"])
    return Scenarios(source, target, pd.DataFrame())


def from_phase(phase):
    """Read all revealed sources without consulting any annotation labels."""
    if not phase["source_p_positive"].between(0, 1).all():
        raise ValueError("Expected finite source probabilities in [0, 1]")
    triples = phase.assign(mask=0)
    sources = triples[SCENARIO + ["source_language", "source_p_positive"]].drop_duplicates()
    if sources.duplicated(SCENARIO + ["source_language"]).any():
        raise ValueError("Revealed source shares disagree within a painting")
    targets = triples[TARGET].drop_duplicates()
    hidden_as_sources = targets.merge(sources, left_on=TARGET,
                                      right_on=SCENARIO + ["source_language"])
    if not hidden_as_sources.empty:
        raise ValueError("A target language is simultaneously revealed on the painting")
    return Scenarios(sources, targets, triples)


def priors(groups):
    totals = groups.groupby("language")[["k", "n"]].sum()
    pooled = float(totals["k"].sum() / totals["n"].sum())
    return totals["k"] / totals["n"], pooled


def features(scenarios, prior, pooled, omit=None):
    """Construct target rows from all permitted sources in the same mask."""
    sources = scenarios.sources.loc[scenarios.sources["source_language"].ne(omit)].copy()
    sources["residual"] = (
        sources["source_p_positive"] - sources["source_language"].map(prior).fillna(pooled))
    summary = sources.groupby(SCENARIO).agg(
        revealed=("residual", "size"),
        center=("residual", "mean"),
        spread=("residual", "std"),
        positive_share=("source_p_positive", "mean"),
    )
    slots = sources.pivot(index=SCENARIO, columns="source_language", values="residual")
    slots = slots.reindex(columns=prior.index).add_prefix("residual_")
    presence = slots.notna().astype(float)
    presence.columns = presence.columns.str.replace("residual_", "present_", regex=False)
    rows = (scenarios.targets.join(summary, on=SCENARIO).join(slots, on=SCENARIO)
            .join(presence, on=SCENARIO))
    rows["target_prior"] = rows["target_language"].map(prior).fillna(pooled)
    rows["positive_share"] = rows["positive_share"].fillna(pooled)
    return rows.fillna(0)


def logistic_matrix(rows, languages):
    targets = pd.Categorical(rows["target_language"], categories=languages)
    indicators = pd.get_dummies(targets, dtype=float).to_numpy()
    center = rows["center"].to_numpy()
    numeric = rows.drop(columns=TARGET + ["k", "n"], errors="ignore").to_numpy(dtype=float)
    return np.column_stack([numeric, indicators, indicators * center[:, None]])


def catboost_matrix(rows):
    return rows.drop(columns=SCENARIO + ["k", "n"], errors="ignore")


def fit_candidates(train_scenarios, prior, pooled, seed, use_catboost):
    rows = features(train_scenarios, prior, pooled)
    x = logistic_matrix(rows, prior.index)
    model = LogisticRegression(C=.03, max_iter=150, random_state=seed)
    # Two weighted Bernoulli rows per target give exactly the grouped binomial
    # likelihood. The optimizer never sees hidden labels as input features.
    model.fit(np.vstack((x, x)), np.repeat([1, 0], len(x)),
              sample_weight=np.r_[rows["k"], rows["n"] - rows["k"]])
    models = {LOGISTIC: model}
    if use_catboost:
        from catboost import CatBoostClassifier
        booster = CatBoostClassifier(loss_function="CrossEntropy", iterations=120, depth=4,
                                     learning_rate=.05, random_seed=seed, thread_count=2,
                                     allow_writing_files=False, verbose=False)
        booster.fit(catboost_matrix(rows), rows["k"] / rows["n"], sample_weight=rows["n"],
                    cat_features=["target_language"])
        models[CATBOOST] = booster
    return models


def predict_target_rows(rows, models, languages):
    q = {}
    for name, regularizer in SHRINKAGES.items():
        m = rows["revealed"]
        q[name] = np.clip(rows["target_prior"] + m / (m + regularizer) * rows["center"], .01, .99)
    q[LOGISTIC] = models[LOGISTIC].predict_proba(logistic_matrix(rows, languages))[:, 1]
    if CATBOOST in models:
        q[CATBOOST] = models[CATBOOST].predict_proba(catboost_matrix(rows))[:, 1]
    return q


def ordered_training_blend(groups, prior):
    """Reproduce the reference baseline grid and pooled eligible-language priors."""
    pairs = groups.merge(groups, on="painting", suffixes=("_s", "_t"))
    pairs = pairs.loc[pairs["language_s"].ne(pairs["language_t"])]
    weights = np.linspace(0, 1, 21)
    target = pairs["language_t"].map(prior)
    losses = [vote_log_loss(pairs["k_t"], pairs["n_t"],
                            w * pairs["p_positive_s"] + (1 - w) * target).mean()
              for w in weights]
    return float(weights[np.argmin(losses)])


def make_predictions(scenarios, prior, pooled, models, blend_weight, *, omit=None):
    rows = features(scenarios, prior, pooled, omit=omit)
    columns = rows[TARGET].assign(**predict_target_rows(rows, models, prior.index))
    triples = scenarios.triples
    if triples.empty:
        triples = scenarios.sources.merge(scenarios.targets, on=SCENARIO, validate="many_to_many")
    result = triples.merge(columns, on=TARGET, validate="many_to_one", sort=False)
    baseline_prior = result["target_language"].map(prior).fillna(pooled)
    result[BASELINE] = (blend_weight * result["source_p_positive"]
                        + (1 - blend_weight) * baseline_prior).round(6)
    if result.duplicated(KEYS["st2"] + ["mask"]).any():
        raise ValueError("Duplicate output triple in a mask")
    return result
