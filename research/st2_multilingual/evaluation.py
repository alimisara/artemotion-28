"""Replay archived ST2 scores, then measure multilingual uncertainty and source omission."""
import argparse
from pathlib import Path
from importlib.metadata import version
import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.special import xlogy

from research.data import KEYS, load_annotations, load_phase, sentiment_groups
from research.metrics import st2_scores, vote_log_loss
from research.st2.model import (
    BASELINE, CATBOOST, LOGISTIC, SHRINKAGES, Scenarios, features, fit_candidates,
    from_phase, predict_target_rows, priors, simulate,
)

KEY = KEYS["st2"]
PAIR = ["target_language", "source_language"]
TARGET = ["painting", "target_language"]
MODELS = [BASELINE, *SHRINKAGES, LOGISTIC, CATBOOST]
LABELS = {
    BASELINE: "Official blend", "shrinkage_0.5": "Shrinkage 0.5",
    "shrinkage_2": "Shrinkage 2", "shrinkage_5": "Shrinkage 5",
    LOGISTIC: "Binomial logistic", CATBOOST: "CatBoost",
}
COLORS = {
    BASELINE: "#52616F", "shrinkage_0.5": "#217A64", "shrinkage_2": "#5D8766",
    "shrinkage_5": "#978445", LOGISTIC: "#285F9C", CATBOOST: "#983955",
}
AFRICAN = frozenset({"Hausa", "Igbo", "IsiZulu", "Setswana", "Swahili", "Yoruba"})
SOURCE = "source_language"
TARGET_LANGUAGE = "target_language"


def entropy(p):
    """Binary Shannon entropy in bits with the endpoint limit 0 log(0) = 0."""
    p = np.asarray(p)
    return -(xlogy(p, p) + xlogy(1 - p, 1 - p)) / np.log(2)


def verified_archive(root, archive, eligible):
    """Independently validate phase coverage, source shares, gold and prediction interchange."""
    phase = load_phase(root, "st2")
    scored = pd.read_csv(archive / "scored_development.csv")
    joined = scored.merge(phase, on=KEY, how="outer", indicator=True, validate="one_to_one",
                          suffixes=("", "_phase"))
    if not joined["_merge"].eq("both").all():
        raise ValueError("Archived scores and official Development key sets differ")
    np.testing.assert_allclose(joined["source_p_positive"], joined["source_p_positive_phase"],
                               atol=1e-12, rtol=0)
    gold = eligible.loc[eligible["split"].eq("val")].rename(columns={"language": TARGET_LANGUAGE})
    joined = scored.merge(gold[TARGET + ["k", "n"]], on=TARGET, how="left",
                          validate="many_to_one", suffixes=("", "_gold"))
    if not (joined["k"].eq(joined["k_gold"]) & joined["n"].eq(joined["n_gold"])).all():
        raise ValueError("Archived labels do not match released Development gold")
    for model in MODELS:
        predictions = pd.read_csv(archive / f"predictions_{model}.csv")
        joined = scored.merge(predictions, on=KEY, validate="one_to_one", how="outer", indicator=True)
        if not joined["_merge"].eq("both").all():
            raise ValueError(f"Archived predictions for {model} have mismatched keys")
        np.testing.assert_allclose(joined[model], joined["p_positive"], atol=.500001e-6, rtol=0)
    return phase, scored


def pearson(a, b):
    """Undefined correlations are recorded as missing in local diagnostics."""
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return np.corrcoef(a, b)[0, 1]


def language_metrics(scored, archive):
    """Recompute all Development and Evaluation-support-emulated scores per model."""
    global_rows = []
    language_rows = []
    mask = scored.groupby(PAIR)["painting"].transform("nunique").ge(3)
    pairs = scored.loc[mask, PAIR].drop_duplicates()
    ranked = pairs[TARGET_LANGUAGE].value_counts().loc[lambda n: n.ge(5)].index
    filtered = scored.loc[mask & scored[TARGET_LANGUAGE].isin(ranked)]
    protocols = {"development": scored, "evaluation_support_emulation": filtered}
    aggregate_columns = ["loss_bits", "entropy_bits", "excess_loss_bits", "jsd_bits",
                         "group_brier", "vote_brier", "mae", "bias"]
    for protocol, frame in protocols.items():
        p = frame["k"] / frame["n"]
        support = frame.groupby(TARGET_LANGUAGE).agg(paintings=("painting", "nunique"),
                                                    source_partners=(SOURCE, "nunique"),
                                                    triples=("painting", "size"))
        for model in MODELS:
            q = frame[model]
            loss = vote_log_loss(frame["k"], frame["n"], q)
            jsd = entropy((p + q) / 2) - (entropy(p) + entropy(q)) / 2
            values = frame.assign(loss_bits=loss, entropy_bits=entropy(p),
                                  excess_loss_bits=loss - entropy(p), jsd_bits=jsd,
                                  group_brier=(q - p)**2, vote_brier=p * (1 - q)**2 + (1 - p) * q**2,
                                  mae=(q - p).abs(), bias=q - p)
            table = (values.groupby(PAIR)[aggregate_columns].mean().groupby(level=0).mean()
                     .join(support))
            table["pooled_shift_pearson"] = [
                pearson(g[model] - g["source_p_positive"], g["k"] / g["n"] - g["source_p_positive"])
                for _, g in frame.groupby(TARGET_LANGUAGE)
            ]
            reference = st2_scores(scored.assign(p_positive=scored[model]),
                                   evaluation=protocol != "development")
            np.testing.assert_allclose(table["loss_bits"].mean(), reference["log_loss"], atol=1e-12)
            np.testing.assert_allclose(table["jsd_bits"].mean(), reference["jsd"], atol=1e-12)
            global_rows.append(dict(protocol=protocol, model=model, target_languages=len(table),
                                    paintings=frame["painting"].nunique(), triples=len(frame),
                                    source_target_pairs=frame[PAIR].drop_duplicates().shape[0],
                                    pooled_shift_pearson=pearson(q - frame["source_p_positive"],
                                                                 p - frame["source_p_positive"]),
                                    **table[aggregate_columns].mean().to_dict()))
            language_rows.append(table.reset_index().assign(protocol=protocol, model=model))
    languages = pd.concat(language_rows, ignore_index=True)
    baseline = (languages.query("model == @BASELINE").set_index(["protocol", TARGET_LANGUAGE])
                ["loss_bits"].rename("baseline_loss_bits"))
    languages = languages.join(baseline, on=["protocol", TARGET_LANGUAGE], validate="many_to_one")
    languages["improvement_bits"] = languages["baseline_loss_bits"] - languages["loss_bits"]
    languages["relative_improvement_pct"] = 100 * languages["improvement_bits"] / languages["baseline_loss_bits"]
    global_results = pd.DataFrame(global_rows)
    baseline_global = (global_results.query("model == @BASELINE").set_index("protocol")["loss_bits"]
                       .rename("baseline_loss_bits"))
    global_results = global_results.join(baseline_global, on="protocol", validate="many_to_one")
    global_results["improvement_bits"] = global_results["baseline_loss_bits"] - global_results["loss_bits"]
    global_results["relative_improvement_pct"] = 100 * global_results["improvement_bits"] / global_results["baseline_loss_bits"]
    improvements = languages.groupby(["protocol", "model"])["improvement_bits"].agg(
        improved_languages=lambda x: (x > 0).sum(), worse_languages=lambda x: (x < 0).sum(),
        unchanged_languages=lambda x: (x == 0).sum(),
    )
    global_results = global_results.join(improvements, on=["protocol", "model"], validate="one_to_one")
    recorded = pd.read_csv(archive / "metrics.csv").set_index(["protocol", "model"])
    np.testing.assert_allclose(global_results.set_index(["protocol", "model"])["loss_bits"],
                               recorded["all_target_log_loss"], atol=1e-12)
    sw = languages.query("target_language == 'Swahili'").set_index(["protocol", "model"])
    np.testing.assert_allclose(sw["loss_bits"], recorded["swahili_log_loss"], atol=1e-12)
    return global_results, languages


def bootstrap_metrics(scored, repetitions, seed):
    """Resample paintings; recompute each supported source/target mean inside each draw."""
    comparisons = [(m, BASELINE) for m in MODELS if m != BASELINE]
    comparisons.extend([(CATBOOST, "shrinkage_0.5"), (CATBOOST, LOGISTIC)])
    losses = scored[KEY].assign(**{
        model: vote_log_loss(scored["k"], scored["n"], scored[model]) for model in MODELS
    })
    data = []
    scopes = [("All targets", losses), *losses.groupby(TARGET_LANGUAGE)]
    for scope, rows in scopes:
        order = rows[PAIR].drop_duplicates().sort_values(PAIR).set_index(PAIR).index
        paintings = sorted(rows["painting"].unique())
        n = len(paintings)
        counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=repetitions)
        reference = rows.pivot(index="painting", columns=PAIR, values=BASELINE).reindex(
            index=paintings, columns=order).to_numpy()
        observed = ~np.isnan(reference)
        support = counts @ observed.astype(float)
        by_language = pd.get_dummies(order.get_level_values(0), dtype=float).to_numpy()
        n_pairs = (support > 0) @ by_language
        n_targets = (n_pairs > 0).sum(axis=1)
        for candidate, baseline in comparisons:
            difference = rows[candidate] - rows[baseline]
            wide = rows.assign(delta=difference).pivot(index="painting", columns=PAIR, values="delta")
            values = wide.reindex(index=paintings, columns=order).to_numpy()
            pair_mean = np.divide(counts @ np.nan_to_num(values), support,
                                  out=np.zeros_like(support), where=support > 0)
            language_mean = np.divide(pair_mean @ by_language, n_pairs,
                                      out=np.zeros_like(n_pairs), where=n_pairs > 0)
            samples = language_mean.sum(axis=1) / n_targets
            point = rows.assign(delta=difference).groupby(PAIR)["delta"].mean().groupby(level=0).mean().mean()
            eligible = n >= 10 and len(order) >= 5
            lo, hi = np.quantile(samples, [.025, .975]) if eligible else [np.nan, np.nan]
            data.append(dict(scope=scope, candidate=candidate, reference=baseline, paintings=n,
                             source_target_pairs=len(order), delta_bits=point,
                             lower_95_bits=lo, upper_95_bits=hi, replicates=repetitions, seed=seed,
                             replicates_missing_pairs=int((support == 0).any(axis=1).sum()),
                             replicates_missing_targets=int((n_pairs == 0).any(axis=1).sum())))
    return pd.DataFrame(data)


def compute_omission(archive, phase, scored, eligible):
    """Fit each required head once on Train, then pair full/ablated losses per painting."""
    manifest = json.loads((archive / "manifest.json").read_text())
    seed = manifest["seed"]
    train = eligible.query("split == 'train'")
    prior, pooled = priors(train)
    train_scenarios = simulate(train, manifest["training_masks_per_painting"], seed)
    revealed = from_phase(phase)
    models = fit_candidates(train_scenarios, prior, pooled, seed, True)
    affected = [LOGISTIC, CATBOOST, "shrinkage_0.5"]
    if scored.groupby(TARGET)[affected].nunique().gt(1).any().any():
        raise ValueError("Multi-source archived probabilities vary across partners for a target")
    frame = scored.drop_duplicates(TARGET)[TARGET + ["k", "n", *affected]]
    full_features = features(revealed, prior, pooled)
    whole = full_features[["painting", "mask", TARGET_LANGUAGE, "revealed"]].rename(columns={"revealed": "n_revealed"})
    whole = whole.assign(**predict_target_rows(full_features, models, prior.index))
    verified = whole.merge(frame, on=TARGET, validate="one_to_one", suffixes=("", "_archived"))
    reproduction = {}
    for model in affected:
        maximum = float((verified[model] - verified[f"{model}_archived"]).abs().max())
        reproduction[model] = maximum
        tolerance = 2e-5 if model == LOGISTIC else 1e-12
        np.testing.assert_allclose(verified[model], verified[f"{model}_archived"], atol=tolerance, rtol=0)
    gold = frame[TARGET + ["k", "n"]]
    whole = whole.merge(gold, on=TARGET, validate="one_to_one")
    ablation = []
    for source, rows in phase.groupby(SOURCE):
        reduced = features(revealed, prior, pooled, omit=source)
        predictions = reduced[TARGET + ["revealed"]].rename(columns={"revealed": "n_remaining"})
        predictions = predictions.assign(**predict_target_rows(reduced, models, prior.index))
        matched = (rows[KEY].merge(whole, on=TARGET, validate="one_to_one")
                   .merge(predictions, on=TARGET, validate="one_to_one", suffixes=("", "_ablated")))
        for model in affected:
            ablation.append(paired_losses(matched, model))
    comparisons = pd.concat(ablation, ignore_index=True)
    original = pd.read_csv(archive / "swahili_source_ablation.csv")
    shrink = (comparisons.query("target_language == 'Swahili' and model == 'shrinkage_0.5'")
              .groupby(SOURCE)["delta_bits"].mean())
    np.testing.assert_allclose(shrink, original.set_index("omitted_source").loc[shrink.index, "delta_bits"],
                               atol=1e-12)
    metadata = {
        "method": "Fit unchanged ST2 model heads on Train once; omit sources at inference only.",
        "fit_seed": seed, "simulation_masks": manifest["training_masks_per_painting"],
        "comparison_phase": "public Development", "max_abs_refit_vs_archive_probability": reproduction,
        "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "catboost")},
        "no_source_policy": (
            "Use the existing feature encoding: pooled training vote share as source mean, zero "
            "source count, centered mean, spread, slots and presence, known target identity/prior. "
            "Shrinkage returns clipped target prior. Learned heads use their fitted prediction."),
    }
    geography = region_omission(revealed, whole, prior, pooled, models, affected)
    return comparisons, metadata, geography


def paired_losses(matched, model):
    result = matched[KEY + ["n_revealed", "n_remaining", "k", "n"]].copy()
    result["model"] = model
    result["q_full"] = matched[model]
    result["q_ablated"] = matched[f"{model}_ablated"]
    result["full_loss_bits"] = vote_log_loss(matched["k"], matched["n"], result["q_full"])
    result["ablated_loss_bits"] = vote_log_loss(matched["k"], matched["n"], result["q_ablated"])
    result["delta_bits"] = result["ablated_loss_bits"] - result["full_loss_bits"]
    return result


def region_omission(scenarios, whole, prior, pooled, models, affected):
    """Exploratory all-source-region drops on the same doubly supported Swahili paintings."""
    sources = scenarios.sources
    grouped = sources.assign(african=sources[SOURCE].isin(AFRICAN)).groupby("painting")["african"]
    mixed = grouped.agg(["sum", "size"]).query("sum > 0 and sum < size").index
    matched_targets = whole.query("target_language == 'Swahili' and painting in @mixed")
    summaries = []
    for name, omit in [("Predominantly African source set", sources[SOURCE].isin(AFRICAN)),
                       ("Other observed source set", ~sources[SOURCE].isin(AFRICAN))]:
        retained = Scenarios(sources.loc[~omit], scenarios.targets, scenarios.triples)
        reduced = features(retained, prior, pooled)
        predictions = reduced[TARGET + ["revealed"]].assign(
            **predict_target_rows(reduced, models, prior.index))
        matched = matched_targets.merge(predictions, on=TARGET, validate="one_to_one",
                                        suffixes=("", "_ablated"))
        for model in affected:
            full = vote_log_loss(matched["k"], matched["n"], matched[model])
            ablated = vote_log_loss(matched["k"], matched["n"], matched[f"{model}_ablated"])
            summaries.append(dict(omitted_set=name, model=model, paintings=len(matched),
                                  mean_sources_removed=(matched["n_revealed"] - matched["revealed"]).mean(),
                                  full_loss_bits=full.mean(), ablated_loss_bits=ablated.mean(),
                                  delta_bits=(ablated - full).mean()))
    return pd.DataFrame(summaries)


def omission_summaries(rows, repetitions, seed):
    """Give every painting equal weight within pair and every observed target equal weight within source."""
    summaries = []
    for (model, source, target), group in rows.groupby(["model", SOURCE, TARGET_LANGUAGE]):
        n = len(group)
        differences = group["delta_bits"].to_numpy()
        if n >= 5:
            draws = np.random.default_rng(seed).integers(0, n, (repetitions, n))
            lo, hi = np.quantile(differences[draws].mean(axis=1), [.025, .975])
        else:
            lo, hi = np.nan, np.nan
        summaries.append(dict(model=model, source_language=source, target_language=target,
                              paintings=n, zero_source_paintings=group["n_remaining"].eq(0).sum(),
                              full_loss_bits=group["full_loss_bits"].mean(),
                              ablated_loss_bits=group["ablated_loss_bits"].mean(),
                              delta_bits=differences.mean(), lower_95_bits=lo, upper_95_bits=hi))
    pairs = pd.DataFrame(summaries)
    pairs["target_rank"] = pairs.groupby(["model", TARGET_LANGUAGE])["delta_bits"].rank(
        method="min", ascending=False).astype(int)
    global_summary = pairs.groupby(["model", SOURCE]).agg(
        target_partners=(TARGET_LANGUAGE, "size"), painting_target_pairs=("paintings", "sum"),
        mean_delta_bits=("delta_bits", "mean"), positive_targets=("delta_bits", lambda x: x.gt(0).sum()),
        negative_targets=("delta_bits", lambda x: x.lt(0).sum()),
    ).reset_index()
    return pairs, global_summary


def omission_model_agreement(pairs):
    """Compare signs and ranks on exactly the same observed directed language pairs."""
    values = pairs.pivot(index=[TARGET_LANGUAGE, SOURCE], columns="model", values="delta_bits")
    support = pairs.groupby(PAIR)["paintings"].first().reindex(values.index)
    models = [LOGISTIC, CATBOOST, "shrinkage_0.5"]
    comparison = []
    for i, first in enumerate(models):
        for second in models[i + 1:]:
            for threshold in [1, 5]:
                subset = values.loc[support.ge(threshold)]
                a, b = subset[first], subset[second]
                comparison.append(dict(model_a=first, model_b=second, min_paintings=threshold,
                                       source_target_pairs=len(subset),
                                       same_sign_pairs=int((np.sign(a) == np.sign(b)).sum()),
                                       spearman_delta=pearson(a.rank(), b.rank())))
    return pd.DataFrame(comparison)


def centering_comparison(scored, phase, eligible):
    """Contrast two fixed shrinkage rules with and without language-specific source priors."""
    prior, pooled = priors(eligible.query("split == 'train'"))
    state = features(from_phase(phase), prior, pooled)
    m = state["revealed"]
    revealed = state[TARGET].copy()
    for model, weight in SHRINKAGES.items():
        factor = m / (m + weight)
        revealed[model] = (state["target_prior"] + factor * state["center"]).clip(.01, .99)
        revealed[f"pooled_{model}"] = (
            state["target_prior"] + factor * (state["positive_share"] - pooled)).clip(.01, .99)
    rows = scored.merge(revealed, on=TARGET, validate="many_to_one", suffixes=("", "_recomputed"))
    result = []
    for model, regularization in SHRINKAGES.items():
        np.testing.assert_allclose(rows[model], rows[f"{model}_recomputed"], atol=1e-12)
        array = rows.assign(specific=vote_log_loss(rows["k"], rows["n"], rows[model]),
                            pooled=vote_log_loss(rows["k"], rows["n"], rows[f"pooled_{model}"]))
        by_target = array.groupby(PAIR)[["specific", "pooled"]].mean().groupby(level=0).mean()
        by_target.loc["All targets"] = by_target.mean()
        result.append(by_target.rename(columns={"specific": "language_centered_loss_bits",
                                                  "pooled": "pooled_centered_loss_bits"})
                      .reset_index().assign(shrinkage_lambda=regularization))
    comparison = pd.concat(result, ignore_index=True)
    comparison["language_centering_gain_bits"] = (
        comparison["pooled_centered_loss_bits"] - comparison["language_centered_loss_bits"])
    return comparison


def multilingual_size_diagnostic(scored):
    """Describe reveal-set size with equal weight per unique painting–target."""
    painting_rows = scored.groupby(TARGET, as_index=False).agg(
        k=("k", "first"), n=("n", "first"), n_revealed=(SOURCE, "nunique"),
        **{model: (model, "mean") for model in MODELS},
    )
    results = []
    p = painting_rows["k"] / painting_rows["n"]
    for model in MODELS:
        q = painting_rows[model]
        quantitative = painting_rows.assign(mae=(q - p).abs(),
                                           loss_bits=vote_log_loss(painting_rows["k"], painting_rows["n"], q))
        summary = quantitative.groupby("n_revealed").agg(
            paintings=("painting", "nunique"), target_groups=("painting", "size"),
            target_languages=(TARGET_LANGUAGE, "nunique"), mae=("mae", "mean"),
            loss_bits=("loss_bits", "mean"),
        ).reset_index().assign(model=model)
        results.append(summary)
    return pd.concat(results, ignore_index=True)


def swahili_diagnostics(scored):
    """Publication-reliability bins count distinct paintings, with one forecast per painting."""
    sw = scored.query("target_language == 'Swahili'")
    aggregations = {model: (model, "mean") for model in MODELS}
    paintings = (sw.groupby("painting", as_index=False).agg(k=("k", "first"), n=("n", "first"),
                  n_revealed=(SOURCE, "nunique"), **aggregations))
    paintings["empirical_share"] = paintings["k"] / paintings["n"]
    diagnostics, counts, bins = [], [], []
    for model in MODELS:
        p, q = paintings["empirical_share"], paintings[model]
        painting_values = paintings.assign(loss_bits=vote_log_loss(paintings["k"], paintings["n"], q),
                                           signed_error=q-p, absolute_error=(q-p).abs(),
                                           group_brier=(q-p)**2, vote_brier=p * (1-q)**2 + (1-p) * q**2,
                                           bin=pd.cut(q, bins=[0, .2, .4, .6, .8, 1], include_lowest=True))
        counts.append(painting_values.groupby("n_revealed").agg(
            paintings=("painting", "size"), loss_bits=("loss_bits", "mean"), mae=("absolute_error", "mean"),
        ).reset_index().assign(model=model))
        bin_table = (painting_values.groupby("bin", observed=True)
                     .agg(paintings=("painting", "size"), forecast=(model, "mean"),
                          observed=("empirical_share", "mean")))
        bins.append(bin_table.reset_index().assign(model=model))
        diagnostics.append(dict(model=model, paintings=len(painting_values),
                                group_brier=painting_values["group_brier"].mean(),
                                vote_brier=painting_values["vote_brier"].mean(),
                                mae=painting_values["absolute_error"].mean(),
                                bias=painting_values["signed_error"].mean(),
                                painting_mean_loss_bits=painting_values["loss_bits"].mean(),
                                source_count_absolute_error_pearson=pearson(
                                    painting_values["n_revealed"], painting_values["absolute_error"])))
    return paintings, pd.DataFrame(diagnostics), pd.concat(counts), pd.concat(bins)


def save_figure(fig, out, stem, caption):
    """Export slide-ready PNG, vector PDF and a caption with provenance."""
    fig.savefig(out / f"{stem}.png", dpi=250, bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    (out / f"{stem}.txt").write_text(caption + "\n", encoding="utf-8")
    plt.close(fig)


def language_plots(languages, out):
    shown = languages.query("protocol == 'development' and model != @BASELINE")
    table = shown.pivot(index=TARGET_LANGUAGE, columns="model", values="improvement_bits")
    plot_heatmap(table.reindex(columns=MODELS[1:]).rename(columns=LABELS), out,
                 "language_improvement", "Development improvement by target language",
                 "Official blend minus candidate log loss (bits)", "Estimator",
                 "Original ST2 Development probabilities; each cell compares on the same target support.")


def plot_heatmap(table, out, stem, title, color_label, x_label, caption, *,
                 diverging=True, limit=None):
    size = (max(8.5, min(12, .44 * len(table.columns) + 3)), min(10, .32 * len(table) + 2.2))
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    matrix = table.to_numpy()
    cmap = matplotlib.colormaps["RdBu" if diverging else "cividis"].copy()
    cmap.set_bad("#B1B8BF")
    max_value = limit if limit is not None else np.nanmax(np.abs(matrix))
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap,
                      vmin=-max_value if diverging else 0, vmax=max_value, aspect="auto")
    ax.set_xticks(np.arange(len(table.columns)), table.columns, rotation=58, ha="right")
    ax.set_yticks(np.arange(len(table)), table.index)
    ax.grid(False)
    ax.set_xticks(np.arange(-.5, len(table.columns), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(table), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=.3)
    ax.tick_params(which="minor", bottom=False, left=False)
    if np.isnan(matrix).any():
        ax.legend(handles=[Patch(facecolor="#B1B8BF", label="Unavailable")],
                  loc="upper right", bbox_to_anchor=(1, 1.055), frameon=False)
    ax.set_title(title, loc="left", weight="bold")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Hidden target language")
    fig.colorbar(image, ax=ax, label=color_label, shrink=.80)
    save_figure(fig, out, stem, caption)


def omission_plots(pairs, out):
    shown = [LOGISTIC, CATBOOST, "shrinkage_0.5"]
    shared_limit = pairs["delta_bits"].abs().max()
    for model in shown:
        values = pairs.loc[pairs["model"].eq(model)]
        plot_heatmap(values.pivot(index=TARGET_LANGUAGE, columns=SOURCE, values="delta_bits"), out,
                     f"source_ablation_{model}", f"{LABELS[model]} · revealed-source omissions",
                     "Omitted minus full log loss (bits)", "Omitted source language",
                     "Train-only head refit; matched Development paintings. Gray means unavailable. "
                     "All models share the same color scale.", limit=shared_limit)
    plot_heatmap(values.pivot(index=TARGET_LANGUAGE, columns=SOURCE, values="paintings"), out,
                 "source_target_omission_support", "Development support by source and target",
                 "Affected paintings", "Revealed source language",
                 "Public Development triples; support common to all three omission analyses. Gray means unavailable.",
                 diverging=False)
    sw = pairs.query("target_language == 'Swahili'")
    order = sw.loc[sw["model"].eq(LOGISTIC)].sort_values("delta_bits", ascending=False)
    labels = [f"{row.source_language}  ({row.paintings})" for row in order.itertuples(index=False)]
    plot_range = max(sw["delta_bits"].abs().max(), sw["lower_95_bits"].abs().max(),
                     sw["upper_95_bits"].abs().max()) * 1.08
    fig, axes = plt.subplots(1, len(shown), figsize=(12.4, 7), sharey=True, layout="constrained")
    y = np.arange(len(labels))
    for i, (ax, model) in enumerate(zip(axes, shown)):
        model_rows = sw.loc[sw["model"].eq(model)].set_index(SOURCE).loc[order[SOURCE]]
        d = model_rows["delta_bits"]
        ax.barh(y, d, color=np.where(d >= 0, "#257F94", "#BD5B38"), height=.70)
        valid = model_rows["lower_95_bits"].notna()
        ax.hlines(y[valid], model_rows.loc[valid, "lower_95_bits"],
                  model_rows.loc[valid, "upper_95_bits"], colors="#1A2633", linewidth=1.1)
        ax.axvline(0, lw=1, color="#52616F")
        ax.set_yticks(y, labels)
        ax.set_xlim(-plot_range, plot_range)
        ax.set_title(LABELS[model], weight="bold", color=COLORS[model])
        ax.tick_params(axis="y", labelleft=(i == 0), length=0)
    axes[0].invert_yaxis()
    fig.suptitle("Swahili Development · all revealed-source partners", x=.10, ha="left", weight="bold")
    fig.supxlabel("Change after source omission (bits per vote) · n affected paintings in parentheses")
    save_figure(fig, out, "swahili_source_omission",
                "Matched public Development omission. Intervals are exploratory 95% painting percentile intervals for n ≥ 5. "
                "Positive bars indicate a loss increase after removal. Each source uses its own matched painting subset.")


def calibration_plots(bins, source_counts, out):
    chosen = [BASELINE, LOGISTIC, CATBOOST, "shrinkage_0.5"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.2), sharex=True, sharey=True, layout="constrained")
    for ax, model in zip(axes.flat, chosen):
        group = bins.query("model == @model")
        ax.plot([0, 1], [0, 1], "--", linewidth=1, color="#81909A")
        ax.scatter(group["forecast"], group["observed"], s=25 + 8 * group["paintings"],
                   color=COLORS[model])
        for row in group.itertuples(index=False):
            ax.annotate(str(row.paintings), (row.forecast, row.observed), xytext=(6, 7),
                        textcoords="offset points", fontsize=9)
        ax.set_title(LABELS[model], loc="left", weight="bold")
        ax.set(xlim=(-.04, 1.04), ylim=(-.04, 1.04))
    fig.suptitle("Swahili calibration on Development", x=.02, ha="left", weight="bold")
    fig.supxlabel("Mean forecast per probability bin")
    fig.supylabel("Mean observed positive share")
    save_figure(fig, out, "swahili_calibration",
                "Original ST2 Development. Labels are integer counts of distinct paintings; 28 total per panel. "
                "Blend forecasts are averaged across sources within each painting for this diagnostic.")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for model in chosen:
        subset = source_counts.query("model == @model")
        ax.plot(subset["n_revealed"], subset["mae"], "o-", color=COLORS[model], label=LABELS[model])
    reference = source_counts.query("model == @BASELINE")
    ax.set_xticks(reference["n_revealed"], [f"{r.n_revealed}\n(n={r.paintings})" for r in
                                            reference.itertuples(index=False)])
    ax.set_xlabel("Revealed languages per painting")
    ax.set_ylabel("Mean absolute error in positive share")
    ax.set_title("Swahili prediction error by reveal-set size", loc="left", weight="bold")
    ax.legend(frameon=False)
    save_figure(fig, out, "swahili_reveal_count_error",
                "Public Development paintings, grouped by reveal-set size. Counts are integer painting counts. "
                "Size varies with painting and language composition, so this is a descriptive association.")


def bootstrap_plot(bootstrap, out):
    group = bootstrap.query("scope == 'All targets'").copy()
    labels = group.apply(lambda r: f"{LABELS[r['candidate']]} vs {LABELS[r['reference']]}", axis=1)
    fig, ax = plt.subplots(figsize=(8.3, 4.3), layout="constrained")
    y = np.arange(len(group))
    ax.axvline(0, lw=1, color="#52616F")
    for (_, row), yi in zip(group.iterrows(), y):
        color = COLORS[row["candidate"]]
        ax.hlines(yi, row["lower_95_bits"], row["upper_95_bits"], lw=2, color=color)
        ax.plot(row["delta_bits"], yi, "o", color=color)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Candidate minus reference log loss (bits per vote)")
    ax.set_title("Global paired painting-bootstrap estimates", loc="left", weight="bold")
    save_figure(fig, out, "global_bootstrap",
                "Public Development; 83 paintings, paired percentile intervals from 2,000 resamples. "
                "Pair and target averages use represented groups within every resample; comparisons are exploratory.")


def cv_development_plot(summary, archive, out):
    """Display fold variability separately from official Development evaluation."""
    folds = pd.read_csv(archive / "training_cv.csv")
    cv = folds.pivot(index="model", columns="fold", values="all_target_log_loss").reindex(MODELS)
    cv.columns = [f"cv_fold_{fold}_loss_bits" for fold in cv.columns]
    archived_dev = summary.query("protocol == 'development'").set_index("model")["loss_bits"]
    plot_data = cv.assign(cv_mean_loss_bits=cv.mean(axis=1), cv_sample_sd_bits=cv.std(axis=1, ddof=1),
                          development_loss_bits=archived_dev)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), sharey=True, layout="constrained")
    y = np.arange(len(plot_data))
    for yi, (model, row) in zip(y, plot_data.iterrows()):
        color = COLORS[model]
        axes[0].scatter(row[cv.columns], [yi-.15, yi-.15, yi-.15],
                        s=28, facecolors="white", edgecolors=color, linewidths=1.25, zorder=3)
        axes[0].scatter(row["cv_mean_loss_bits"], yi+.12, s=75, color=color,
                        marker="D", edgecolors="white", linewidths=.6, zorder=4)
        score = row["development_loss_bits"]
        axes[1].scatter(score, yi, s=75, color=color, marker="D", edgecolors="white",
                        linewidths=.6, zorder=4)
        axes[1].annotate(f"{score:.4f}", (score, yi), xytext=(9, 0), va="center",
                         textcoords="offset points", color=color, fontsize=9)
    axes[0].set_yticks(y, [LABELS[m] for m in plot_data.index])
    axes[0].invert_yaxis()
    axes[0].set_title("Training CV · three painting-disjoint folds", loc="left", weight="bold")
    axes[1].set_title("Development · 21 target languages", loc="left", weight="bold")
    axes[1].set_xlim(.714, .827)
    for ax in axes:
        ax.set_xlabel("Hierarchical log loss (bits per vote)")
    axes[0].scatter([], [], s=28, facecolors="white", edgecolors="#52616F", label="Individual fold")
    axes[0].scatter([], [], s=60, color="#52616F", marker="D", label="Fold mean")
    axes[0].legend(loc="best", frameon=True, fontsize=9)
    fig.suptitle("Multilingual model selection and held-out performance", x=.10, ha="left", weight="bold")
    save_figure(fig, out, "cv_development_comparison",
                "Original ST2 training_cv.csv and verified Development probabilities. "
                "Train-fold points use simulated reveals and fold-specific fitting. "
                "Development uses official reveals and full-Train fits. Lower is better within each panel.")
    return plot_data.reset_index()


def seed_sensitivity(root, archive):
    runs = [archive, *(root / "results/st2-seeds").glob("seed-*")]
    model_rows = []
    for run in runs:
        if not (run / "training_cv.csv").exists():
            continue
        seed = json.loads((run / "manifest.json").read_text())["seed"]
        scores = pd.read_csv(run / "training_cv.csv")
        means = scores.groupby("model")[["all_target_log_loss", "swahili_log_loss"]].mean()
        rank = means.drop(index=BASELINE).rank(method="min").add_suffix("_rank")
        dev = pd.read_csv(run / "metrics.csv").query("protocol == 'development'").set_index("model")
        model_rows.append(means.add_prefix("cv_").join(rank).join(
            dev[["all_target_log_loss", "swahili_log_loss"]].add_prefix("development_")).reset_index().assign(
                seed=seed, archive=run.name))
    return pd.concat(model_rows, ignore_index=True).sort_values(["seed", "all_target_log_loss_rank"])


def run(root, out, archive=None, *, reuse_omissions=None, repetitions=2000, seed=42):
    """Write fully traceable result tables and figures, leaving experiment snapshots intact."""
    root, out = Path(root).resolve(), Path(out).resolve()
    archive = Path(archive) if archive else root / "results/original-st2"
    tables = out / "tables/multilingual"
    figures = out / "figures/multilingual"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    eligible = sentiment_groups(load_annotations(root))
    phase, scored = verified_archive(root, archive, eligible)
    summary, languages = language_metrics(scored, archive)
    bootstrap = bootstrap_metrics(scored, repetitions, seed)
    paintings, reliability, source_counts, bins = swahili_diagnostics(scored)
    if reuse_omissions is None:
        omissions, provenance, geography = compute_omission(archive, phase, scored, eligible)
    else:
        cached = Path(reuse_omissions)
        omissions = pd.read_csv(cached / "source_omission_paintings.csv")
        provenance = json.loads((cached / "source_omission_provenance.json").read_text())
        geography = pd.read_csv(cached / "swahili_source_geography.csv")
        expected = {tuple(r) for r in phase[KEY].itertuples(index=False, name=None)}
        differences = provenance["max_abs_refit_vs_archive_probability"]
        for model in [LOGISTIC, CATBOOST, "shrinkage_0.5"]:
            cached_model = omissions.loc[omissions["model"].eq(model)]
            keys = cached_model[KEY]
            actual = {tuple(r) for r in keys.itertuples(index=False, name=None)}
            if keys.duplicated().any() or actual != expected:
                raise ValueError(f"Saved {model} omission coverage differs from phase data")
            aligned = cached_model.merge(scored[KEY + [model]], on=KEY, validate="one_to_one")
            tolerance = float(differences[model])
            maximum_allowed = 2e-5 if model == LOGISTIC else 1e-12
            if not 0 <= tolerance <= maximum_allowed:
                raise ValueError(f"Invalid saved refit tolerance for {model}")
            np.testing.assert_allclose(aligned["q_full"], aligned[model], atol=tolerance + 1e-12, rtol=0,
                                       err_msg=f"Saved {model} full forecasts differ from the selected archive")
    pairs, global_omissions = omission_summaries(omissions, repetitions, seed)

    outputs = {
        "global_results": summary, "language_results": languages, "bootstrap": bootstrap,
        "cv_development_plot_data": cv_development_plot(summary, archive, figures),
        "shrinkage_centering_comparison": centering_comparison(scored, phase, eligible),
        "multilingual_reveal_count_error": multilingual_size_diagnostic(scored),
        "source_omission_paintings": omissions, "source_omission_pairs": pairs,
        "source_omission_global": global_omissions,
        "source_omission_model_agreement": omission_model_agreement(pairs),
        "swahili_source_geography": geography,
        "swahili_painting_predictions": paintings, "swahili_reliability_summary": reliability,
        "swahili_calibration_bins": bins, "swahili_reveal_count_error": source_counts,
        "seed_sensitivity": seed_sensitivity(root, archive),
    }
    for name, table in outputs.items():
        table.to_csv(tables / f"{name}.csv", index=False)
    provenance["bootstrap_repetitions"] = repetitions
    provenance["bootstrap_seed"] = seed
    provenance["comparison_note"] = (
        "Positive means removal worsens loss. Pair summaries use equal-weighted affected paintings. "
        "Global source summaries average eligible observed target-pair means equally and include sparse pairs. "
        "Omission CIs are descriptive percentile intervals for at least 5 affected paintings; no multiplicity adjustment."
    )
    provenance["source_region_grouping"] = {
        "predominantly_african_observed_source_labels": sorted(AFRICAN.intersection(set(phase[SOURCE]))),
        "definition": "Languages predominantly associated with sub-Saharan African communities in this corpus. "
                      "Arabic is transregional and is assigned to the other set by convention. "
                      "The other observed sources are not a homogeneous linguistic or cultural category.",
        "comparison": "Both deletion directions use the same Swahili paintings with at least one "
                      "revealed source from each set. Number removed can differ, so contrasts are descriptive.",
    }
    (tables / "source_omission_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    language_plots(languages, figures)
    omission_plots(pairs, figures)
    calibration_plots(bins, source_counts, figures)
    bootstrap_plot(bootstrap, figures)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--reuse-omissions", type=Path, help="Reuse matched omission predictions and metadata.")
    args = parser.parse_args()
    outputs = run(args.root, args.out, args.archive, reuse_omissions=args.reuse_omissions)
    print(outputs["global_results"].to_string(index=False))
