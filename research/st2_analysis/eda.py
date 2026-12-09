"""Dataset and scenario accounting for the released ArtEmotion-28 inputs."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from research.data import KEYS, emotion_rows, load_annotations, load_phase, painting_folds, sentiment_groups
from research.st2.model import SCENARIO, catboost_matrix, features, from_phase, logistic_matrix, priors, simulate
from research.st2.run import subset

SWAHILI = "Swahili"


def build_data(root, seed=42, n_masks=3, n_folds=3):
    """Use the experiment's original functions and retain all intermediate units."""
    raw = load_annotations(root)
    valid = emotion_rows(raw)
    valid_groups = sentiment_groups(raw, min_votes=1)
    eligible = sentiment_groups(raw)
    train = eligible.loc[eligible["split"].eq("train")]
    val = eligible.loc[eligible["split"].eq("val")]
    phase = load_phase(root, "st2")
    dev = from_phase(phase)
    gold = val.rename(columns={"language": "target_language"})
    matched = dev.targets.merge(gold, on=["painting", "target_language"], how="left",
                                indicator=True, validate="one_to_one")
    assert matched["_merge"].eq("both").all()
    assert not phase.duplicated(KEYS["st2"]).any()
    training = simulate(train, n_masks=n_masks, seed=seed)
    folds = painting_folds(train, n_splits=n_folds, seed=seed)
    return raw, valid, valid_groups, eligible, train, val, phase, dev, training, folds


def dataset_tables(raw, valid, valid_groups, eligible):
    def profile(frame):
        return frame.groupby("language").agg(rows=("painting", "size"), paintings=("painting", "nunique"))

    split_rows = []
    for split, raw_split in raw.groupby("split"):
        valid_split = valid.loc[valid["split"].eq(split)]
        valid_groups_split = valid_groups.loc[valid_groups["split"].eq(split)]
        groups = eligible.loc[eligible["split"].eq(split)]
        split_rows.append({
            "split": split,
            "annotations": len(raw_split),
            "paintings": raw_split["painting"].nunique(),
            "raw_languages": raw_split["language"].nunique(),
            "valid_annotations": len(valid_split),
            "excluded_annotations": len(raw_split) - len(valid_split),
            "all_painting_language_groups": len(raw_split[["painting", "language"]].drop_duplicates()),
            "groups_with_valid_votes": len(valid_groups_split),
            "groups_with_1_to_4_valid_votes": int(valid_groups_split["n"].lt(5).sum()),
            "eligible_annotations": int(groups["n"].sum()),
            "eligible_groups": len(groups),
            "eligible_paintings": groups["painting"].nunique(),
            "eligible_languages": groups["language"].nunique(),
            "swahili_eligible_groups": int(groups["language"].eq(SWAHILI).sum()),
        })

    dtype_table = pd.DataFrame({
        "dtype": raw.dtypes.astype(str),
        "missing_parsed": raw.isna().sum(),
        "empty_or_whitespace": raw.astype(str).apply(lambda col: col.str.strip().eq("").sum()),
        "distinct_values": raw.nunique(dropna=False),
    }).rename_axis("column").reset_index()
    quality = pd.DataFrame([{
        "raw_exact_duplicate_rows_beyond_first": int(raw.duplicated().sum()),
        "paintings_in_multiple_splits": int(raw.groupby("painting")["split"].nunique().gt(1).sum()),
        "painting_ids_with_multiple_image_names": int(raw.groupby("painting")["image_name"].nunique().gt(1).sum()),
        "image_names_with_multiple_painting_ids": int(raw.groupby("image_name")["painting"].nunique().gt(1).sum()),
        "image_ids_with_multiple_painting_ids": int(raw.groupby("image_id")["painting"].nunique().gt(1).sum()),
        "paintings_with_multiple_image_ids": int(raw.groupby("painting")["image_id"].nunique().gt(1).sum()),
        "language_spellings_changed_by_baseline_mapping": int(raw["language"].isin(["arabic", "chinese", "english"]).sum()),
    }])
    by_language = profile(raw).add_prefix("raw_").join(profile(valid).add_prefix("valid_"))
    by_language = by_language.join(eligible.groupby("language").size().rename("eligible_groups")).fillna(0)
    by_language = by_language.join(
        raw.groupby(["language", "split"]).size().unstack(fill_value=0).add_prefix("raw_rows_"))
    by_language = by_language.join(
        eligible.groupby(["language", "split"]).size().unstack(fill_value=0).add_prefix("eligible_groups_")).fillna(0)
    sentiments = valid.groupby("language")["positive"].agg(positive_votes="sum", valid_votes="size")
    sentiments["negative_votes"] = sentiments["valid_votes"] - sentiments["positive_votes"]
    sentiments["positive_vote_share"] = sentiments["positive_votes"] / sentiments["valid_votes"]
    emotion_counts = pd.crosstab(raw["language"], raw["emotion"])
    coverage = pd.crosstab(eligible["painting"], eligible["language"]).astype(int)
    return {
        "dataset_split_accounting": pd.DataFrame(split_rows),
        "annotation_schema": dtype_table,
        "annotation_quality_checks": quality,
        "annotation_counts_by_language": by_language.reset_index(),
        "language_sentiment": sentiments.reset_index(),
        "emotion_counts_by_language": emotion_counts.reset_index(),
        "votes_per_painting": raw.groupby(["split", "painting"]).size().rename("raw_votes").reset_index(),
        "votes_per_painting_language": raw.groupby(["split", "painting", "language"]).size().rename("raw_votes").reset_index(),
        "eligible_group_votes": eligible,
        "eligible_coverage": coverage.reset_index(),
        "language_cooccurrence": coverage.T.dot(coverage).rename_axis("language").reset_index(),
    }


def scenario_counts(groups, scenarios):
    sources = scenarios.sources.groupby(SCENARIO).size().rename("source_count")
    targets = scenarios.targets.groupby(SCENARIO).size().rename("target_count")
    assert sources.index.equals(targets.index)
    target_rows = scenarios.targets
    prior, pooled = priors(groups)
    rows = features(scenarios, prior, pooled)
    logistic = logistic_matrix(rows, prior.index)
    catboost = catboost_matrix(rows)
    sizes = groups.groupby("painting").size()
    return {
        "eligible_groups": len(groups),
        "eligible_paintings": len(sizes),
        "eligible_languages": len(prior),
        "eligible_swahili_groups": int(groups["language"].eq(SWAHILI).sum()),
        "eligible_paintings_with_one_language": int(sizes.eq(1).sum()),
        "scenario_paintings": scenarios.sources["painting"].nunique(),
        "masks": len(sources),
        "revealed_source_rows": len(scenarios.sources),
        "hidden_target_rows": len(target_rows),
        "swahili_target_rows": int(target_rows["target_language"].eq(SWAHILI).sum()),
        "source_target_triplets": int(sources.dot(targets)),
        "multisource_feature_wide_rows": rows.shape[0],
        "multisource_feature_wide_columns": rows.shape[1],
        "logistic_matrix_rows": logistic.shape[0],
        "logistic_matrix_columns": logistic.shape[1],
        "logistic_implementation_bernoulli_rows": 2 * len(target_rows),
        "logistic_nonzero_weight_rows": int(target_rows["k"].gt(0).sum() + target_rows["n"].gt(target_rows["k"]).sum()),
        "logistic_total_vote_weight": int(target_rows["n"].sum()),
        "catboost_soft_label_rows": catboost.shape[0],
        "catboost_matrix_columns": catboost.shape[1],
        "catboost_total_vote_weight": int(target_rows["n"].sum()),
        "ordered_reference_blend_pairs": int((sizes * (sizes - 1)).sum()),
    }


def fold_accounting(train, training, folds):
    rows = []
    for fold, holdout in folds.groupby("fold"):
        in_validation = train["painting"].isin(holdout["painting"])
        fitting = train.loc[~in_validation]
        validation = train.loc[in_validation]
        fitting_scenarios = subset(training, set(fitting["painting"]))
        validation_scenarios = subset(training, set(validation["painting"]))
        fit = scenario_counts(fitting, fitting_scenarios)
        # Validation matrices align to fitting languages, even if a validation language
        # does not appear in fitting, so use fitting priors for their dimensions.
        prior, pooled = priors(fitting)
        validation_rows = features(validation_scenarios, prior, pooled)
        held_source = validation_scenarios.sources.groupby(SCENARIO).size()
        held_target = validation_scenarios.targets.groupby(SCENARIO).size()
        rows.extend([
            {"fold": fold, "role": "fit", **fit},
            {"fold": fold, "role": "validation",
             "eligible_groups": len(validation),
             "eligible_paintings": validation["painting"].nunique(),
             "eligible_languages": validation["language"].nunique(),
             "eligible_swahili_groups": int(validation["language"].eq(SWAHILI).sum()),
             "eligible_paintings_with_one_language": int(validation.groupby("painting").size().eq(1).sum()),
             "scenario_paintings": validation_scenarios.sources["painting"].nunique(),
             "masks": len(held_source),
             "revealed_source_rows": len(validation_scenarios.sources),
             "hidden_target_rows": len(validation_rows),
             "swahili_target_rows": int(validation_rows["target_language"].eq(SWAHILI).sum()),
             "source_target_triplets": int(held_source.dot(held_target)),
             "multisource_feature_wide_rows": validation_rows.shape[0],
             "multisource_feature_wide_columns": validation_rows.shape[1],
             "logistic_matrix_rows": len(validation_rows),
             "logistic_matrix_columns": logistic_matrix(validation_rows, prior.index).shape[1],
             "catboost_matrix_columns": catboost_matrix(validation_rows).shape[1]},
        ])
    return pd.DataFrame(rows)


def development_tables(phase, dev, val):
    support = pd.crosstab(phase["target_language"], phase["source_language"])
    dev_counts = pd.DataFrame([{
        "triplets": len(phase),
        "paintings": phase["painting"].nunique(),
        "unique_revealed_source_rows": len(dev.sources),
        "unique_hidden_target_rows": len(dev.targets),
        "source_languages": phase["source_language"].nunique(),
        "target_languages": phase["target_language"].nunique(),
        "duplicate_triplets": int(phase.duplicated(KEYS["st2"]).sum()),
        "swahili_target_triplets": int(phase["target_language"].eq(SWAHILI).sum()),
        "swahili_target_paintings": int(dev.targets["target_language"].eq(SWAHILI).sum()),
        "swahili_source_paintings": int(dev.sources["source_language"].eq(SWAHILI).sum()),
        "val_groups_not_targeted": len(val) - len(dev.targets),
    }])
    target_support = phase.groupby("target_language").agg(
        paintings=("painting", "nunique"), source_partners=("source_language", "nunique"),
        triplets=("painting", "size"))
    by_painting = dev.sources.groupby("painting").size().rename("revealed_languages").reset_index()
    return {
        "development_accounting": dev_counts,
        "development_source_target_support": support.reset_index(),
        "development_target_support": target_support.reset_index(),
        "development_revealed_counts": by_painting,
    }


def examples(raw, valid, eligible):
    """Choose real Swahili paintings from opposite ends of the eligible range."""
    spread = eligible.groupby(["split", "painting"]).agg(
        min_positive=("p_positive", "min"),
        max_positive=("p_positive", "max"),
        languages=("language", "size"),
    )
    spread["range"] = spread["max_positive"] - spread["min_positive"]
    candidates = spread.reset_index().merge(
        eligible.loc[eligible["language"].eq(SWAHILI), ["painting", "n"]],
        on="painting", validate="one_to_one")
    candidates = candidates.loc[candidates["languages"].ge(5)].sort_values(
        ["range", "languages", "painting"], ascending=[True, False, True])
    perov = "vasily-perov_children-sleeping-1870"
    strongest = candidates.loc[candidates["painting"].ne(perov)].sort_values(
        ["range", "languages", "painting"], ascending=[False, False, True]).iloc[0]["painting"]
    picks = [candidates.iloc[0]["painting"], perov, strongest]
    all_captions = raw.loc[raw["painting"].isin(picks)].copy()
    vote_labels = valid["positive"].map({0: "negative", 1: "positive"})
    all_captions["binary_mapping"] = vote_labels.reindex(all_captions.index).fillna("excluded")
    shares = eligible.loc[eligible["painting"].isin(picks)].assign(negative_votes=lambda d: d["n"] - d["k"])
    sample_rows = candidates.loc[candidates["painting"].isin(picks)].set_index("painting").loc[picks].reset_index()
    return picks, all_captions, shares, spread.reset_index(), sample_rows


def make_figures(root, out, tables, raw, eligible, val, picks, captions, disagreement, show=False):
    colors = {"blue": "#245E86", "orange": "#C1693A", "green": "#238177"}
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.savefig(fig_dir / f"eda_{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)

    languages = tables["annotation_counts_by_language"].set_index("language")
    ordered = languages.sort_values("raw_rows")
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), constrained_layout=True, sharey=True)
    for ax, column, label in zip(axes, ["raw_rows", "raw_paintings"], ["Annotation rows", "Distinct paintings"]):
        ax.barh(ordered.index, ordered[column], color=[colors["orange"] if x == SWAHILI else colors["blue"] for x in ordered.index])
        ax.set_xlabel(label)
    fig.suptitle("ArtELingo-28 annotation coverage by language · Train and Validation")
    save(fig, "language_coverage")

    emotion = tables["emotion_counts_by_language"].set_index("language")
    emotion_order = emotion.sum().sort_values().index
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True, sharey=True)
    populations = [("All languages", emotion.sum()), (SWAHILI, emotion.loc[SWAHILI]),
                   ("Swahili minus pooled other languages", emotion.loc[SWAHILI] / emotion.loc[SWAHILI].sum()
                    - emotion.drop(SWAHILI).sum() / emotion.drop(SWAHILI).sum())]
    for idx, (ax, (label, values)) in enumerate(zip(axes, populations)):
        values = values.reindex(emotion_order)
        if idx < 2:
            ax.barh(values.index, 100 * values / values.sum(), color=colors["blue" if idx == 0 else "orange"])
            ax.set_title(f"{label} (n={values.sum():,})")
            ax.set_xlabel("Share of raw annotations (%)")
        else:
            ax.barh(values.index, 100 * values, color=colors["green"])
            ax.axvline(0, color="0.4", linewidth=1)
            ax.set_title(label)
            ax.set_xlabel("Difference (percentage points)")
    save(fig, "emotion_distributions")

    sentiment = tables["language_sentiment"].set_index("language").sort_values("positive_vote_share")
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    labels = [f"{name} ({n:,})" for name, n in sentiment["valid_votes"].items()]
    ax.barh(labels, sentiment["positive_vote_share"] * 100, color=colors["blue"], label="Positive")
    ax.barh(labels, (1 - sentiment["positive_vote_share"]) * 100, left=sentiment["positive_vote_share"] * 100,
            color=colors["orange"], label="Negative")
    ax.set(xlabel="Share of mappable annotation votes (%)", title="Binary sentiment by language · valid votes in parentheses")
    ax.legend(loc="lower right")
    save(fig, "language_sentiment")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    group_votes = tables["votes_per_painting_language"].groupby("raw_votes").size()
    axes[0, 0].scatter(group_votes.index, group_votes, color=colors["blue"], s=14)
    axes[0, 0].set(xlabel="Raw annotation rows per group", ylabel="Painting–language groups", yscale="log")
    bins = np.linspace(0, 1, 21)
    axes[0, 1].hist(eligible["p_positive"], bins=bins, color=colors["blue"])
    axes[0, 1].set(xlabel="Empirical positive share", ylabel="Eligible painting–language groups")
    for split, part in eligible.loc[eligible["language"].eq(SWAHILI)].groupby("split"):
        axes[1, 0].hist(part["p_positive"], bins=bins, weights=np.full(len(part), 100 / len(part)),
                       histtype="step", linewidth=2, label=f"{split} (n={len(part):,})")
    axes[1, 0].set(xlabel="Swahili empirical positive share", ylabel="Eligible Swahili groups per split (%)")
    axes[1, 0].legend()
    raw_languages = raw.groupby("painting")["language"].nunique()
    eligible_languages = eligible.groupby("painting")["language"].nunique().reindex(raw_languages.index, fill_value=0)
    axes[1, 1].hist([raw_languages, eligible_languages], bins=np.arange(-0.5, 29.5), label=["Raw", "Eligible"])
    axes[1, 1].set(xlabel="Languages per painting", ylabel="Paintings")
    axes[1, 1].legend()
    save(fig, "group_support_and_sentiment")

    coverage = tables["eligible_coverage"].set_index("painting")
    coverage = coverage.loc[coverage.sum(axis=1).sort_values(ascending=False).index]
    cooccurrence = tables["language_cooccurrence"].set_index("language")
    support = tables["development_source_target_support"].set_index("target_language")
    for frame, name, title, ylabel, size in [
        (coverage, "eligible_coverage", "Eligible painting–language coverage · paintings sorted by coverage", "Eligible paintings", (12, 7)),
        (cooccurrence, "language_cooccurrence", "Paintings shared by pairs of eligible annotation languages", "Language", (12, 10)),
        (support, "development_support", "Development triplets by target and revealed source", "Target language", (12, 10)),
    ]:
        fig, ax = plt.subplots(figsize=size, constrained_layout=True)
        heat = ax.imshow(frame, cmap="Blues", aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(frame.columns)), frame.columns, rotation=60, ha="right", fontsize=8)
        if len(frame) < 50:
            ax.set_yticks(range(len(frame)), frame.index, fontsize=8)
        ax.set(xlabel="Language" if name != "development_support" else "Revealed source language", ylabel=ylabel, title=title)
        fig.colorbar(heat, ax=ax, label="Present (1) or absent (0)" if name == "eligible_coverage" else "Paintings")
        save(fig, name)

    target = tables["development_target_support"].sort_values("paintings")
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), constrained_layout=True)
    axes[0].barh(target["target_language"], target["paintings"], color=colors["blue"])
    axes[0].set(xlabel="Distinct Development paintings", title="Development support by target language")
    sources = tables["development_revealed_counts"]["revealed_languages"].value_counts().sort_index()
    axes[1].bar(sources.index, sources, color=colors["green"])
    axes[1].set(xlabel="Distinct revealed source languages per painting", ylabel="Development paintings", title="Sources revealed to multi-source models")
    save(fig, "development_coverage")

    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    comparable = disagreement.loc[disagreement["languages"].ge(2)]
    ax.hist(comparable["range"], bins=bins, color=colors["blue"])
    ax.set(xlabel="Largest minus smallest eligible language positive share", ylabel="Paintings",
           title=f"Cross-language sentiment range · at least two eligible languages (n={len(comparable):,})")
    save(fig, "disagreement")

    fig, axes = plt.subplots(1, len(picks), figsize=(12, 4), constrained_layout=True)
    any_image = False
    for ax, painting in zip(axes, picks):
        image_name = captions.loc[captions["painting"].eq(painting), "image_name"].iat[0]
        path = Path(root) / "images" / image_name
        if path.is_file():
            with Image.open(path) as image:
                ax.imshow(image.convert("RGB"))
            any_image = True
        else:
            ax.text(.5, .5, "Image file unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(painting.replace("_", "\n"), fontsize=9)
        ax.axis("off")
    if any_image:
        save(fig, "artwork_examples")
    else:
        plt.close(fig)


def draw_flow(out, split, training, dev, show=False):
    """Snapshot the units and actual cardinalities in the main ST2 workflow."""
    train = split.set_index("split").loc["train"]
    stages = [
        ("Raw Train annotations", train["annotations"]),
        ("Mappable Train annotations", train["valid_annotations"]),
        ("Eligible Train painting–language groups", train["eligible_groups"]),
        ("Simulated Train painting–mask scenarios", training["masks"]),
        ("Revealed Train painting–mask–source rows", training["revealed_source_rows"]),
        ("Hidden Train painting–mask–target rows", training["hidden_target_rows"]),
        ("Ordered Train scenario triplets", training["source_target_triplets"]),
    ]
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    ax.axis("off")
    locations = np.linspace(.93, .07, len(stages))
    for idx, ((label, count), y) in enumerate(zip(stages, locations)):
        x = .5
        if idx == 4 or idx == 5:
            y = locations[4] - .07
            x = .25 if idx == 4 else .75
        ax.text(x, y, f"{label}\n{count:,}", ha="center", va="center", fontsize=9,
                bbox={"boxstyle": "round,pad=.45", "facecolor": "#EDF4F9", "edgecolor": "#6190B0"})
        if idx in {1, 2, 3, 4, 5}:
            ax.annotate("", xy=(x, y + .044), xytext=(.5, locations[3 if idx >= 4 else idx - 1] - .044),
                        arrowprops={"arrowstyle": "->", "color": "#4C6B82"})
        if idx == 6:
            for x_start in (.25, .75):
                ax.annotate("", xy=(x, y + .042), xytext=(x_start, locations[4] - .115),
                            arrowprops={"arrowstyle": "->", "color": "#4C6B82"})
    fig.savefig(out / "figures" / "eda_training_flow.png", dpi=180, facecolor="white")
    if show:
        plt.show()
    plt.close(fig)


def run_eda(root, out, seed=42, n_masks=3, n_folds=3, show=False):
    """Generate tables and figures without retraining or accessing hidden Evaluation gold."""
    root, out = Path(root), Path(out)
    raw, valid, valid_groups, eligible, train, val, phase, dev, training, folds = build_data(
        root, seed=seed, n_masks=n_masks, n_folds=n_folds)
    tables = dataset_tables(raw, valid, valid_groups, eligible)
    tables.update(development_tables(phase, dev, val))
    training_counts = scenario_counts(train, training)
    tables["training_scenario_accounting"] = pd.DataFrame([training_counts])
    tables["training_fold_accounting"] = fold_accounting(train, training, folds)
    tables["reconstructed_painting_folds"] = folds
    picks, captions, shares, disagreement, sample_spread = examples(raw, valid, eligible)
    tables["real_example_annotations"] = captions
    tables["real_example_eligible_groups"] = shares
    tables["painting_disagreement"] = disagreement
    tables["example_painting_disagreement"] = sample_spread
    (out / "tables").mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out / "tables" / f"{name}.csv", index=False)
    make_figures(root, out, tables, raw, eligible, val, picks, captions, disagreement, show=show)
    draw_flow(out, tables["dataset_split_accounting"], training_counts,
              tables["development_accounting"], show=show)
    return tables
