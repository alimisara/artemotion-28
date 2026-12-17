"""Audit the released Train/Development data using the existing ST2 pipeline."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy.special import xlogy

from research.data import NEGATIVE, POSITIVE
from research.st2.model import SCENARIO, SHRINKAGES, TARGET, catboost_matrix, features, logistic_matrix, priors
from research.st2_analysis.eda import (
    build_data, dataset_tables, development_tables, fold_accounting, scenario_counts,
)

MASK_EXAMPLE = "giorgio-morandi_cortile-di-via-fondazza-1956"
MASK_ARTIST = "Giorgio Morandi"
MASK_TITLE = "Cortile di Via Fondazza"
MASK_YEAR = 1956
INK = "#142933"
GREEN = "#117870"
BLUE = "#385C85"
COPPER = "#B24D2E"
NEUTRAL = "#65757B"
GRID = "#CED6D7"
SEQUENTIAL = LinearSegmentedColormap.from_list("st2_sequential", ["#EBF2F3", "#137770", "#112E55"])
EMOTIONS = sorted(POSITIVE) + sorted(NEGATIVE)


def _entropy(p):
    """Binary entropy, including its continuous limits at zero and one."""
    return -(xlogy(p, p) + xlogy(1 - p, 1 - p)) / np.log(2)


def _language_roles(raw, valid, eligible, train, phase, scenarios):
    levels = sorted(raw.language.unique())
    roles = pd.DataFrame(index=pd.Index(levels, name="language"))
    for split in ("train", "val"):
        roles[f"{split}_raw_captions"] = raw.loc[raw.split.eq(split)].groupby("language").size()
        roles[f"{split}_valid_captions"] = valid.loc[valid.split.eq(split)].groupby("language").size()
        roles[f"{split}_eligible_groups"] = eligible.loc[eligible.split.eq(split)].groupby("language").size()
    roles["train_revealed_rows"] = scenarios.sources.groupby("source_language").size()
    roles["train_hidden_rows"] = scenarios.targets.groupby("target_language").size()
    roles["dev_revealed_paintings"] = phase.groupby("source_language").painting.nunique()
    roles["dev_target_paintings"] = phase.groupby("target_language").painting.nunique()
    roles["dev_target_triples"] = phase.groupby("target_language").size()
    roles = roles.fillna(0).astype(int)
    language_prior, _ = priors(train)
    roles["train_pooled_prior"] = language_prior
    is_public = roles.index.isin(["Arabic", "Chinese", "English"])
    roles["dev_target_source_partners"] = (
        phase.groupby("target_language").source_language.nunique()
        .reindex(roles.index, fill_value=0)
    )
    pair_support = phase.groupby(["source_language", "target_language"]).painting.nunique()
    common_partners = pair_support[pair_support.ge(3)].groupby("target_language").size()
    roles["dev_partners_with_three_paintings"] = common_partners.reindex(roles.index, fill_value=0)
    roles["dev_meets_eval_support_threshold"] = roles["dev_partners_with_three_paintings"].ge(5)
    roles["organizer_excludes_evaluation_target"] = is_public
    roles["evaluation_target_eligibility"] = np.where(
        is_public, "excluded publicly available test annotations",
        "depends on released official Evaluation inputs and support rules",
    )
    return roles.reset_index()


def _annotation_distributions(raw, valid, valid_groups, eligible):
    votes = valid.groupby(["language", "split"]).positive.agg(k="sum", n="size").reset_index()
    votes["negative"] = votes.n - votes.k
    votes["positive_share"] = votes.k / votes.n
    emo = valid.groupby(["language", "emotion"]).size().unstack(fill_value=0).reindex(columns=EMOTIONS)
    emo = emo.stack().rename("valid_votes").reset_index()
    emo["share_within_language"] = emo.valid_votes / emo.groupby("language").valid_votes.transform("sum")
    emo["polarity"] = np.where(emo.emotion.isin(POSITIVE), "positive", "negative")
    swahili_emotions = valid.loc[valid.language.eq("Swahili")]
    swahili_by_split = (
        pd.crosstab(swahili_emotions.split, swahili_emotions.emotion)
        .reindex(columns=EMOTIONS, fill_value=0)
        .rename_axis(columns="emotion").stack().rename("valid_votes").reset_index()
    )
    swahili_by_split["share_of_mappable_votes"] = (
        swahili_by_split.valid_votes / swahili_by_split.groupby("split").valid_votes.transform("sum")
    )
    groups = eligible.assign(
        entropy_bits=_entropy(eligible.p_positive),
        mixed_votes=eligible.k.gt(0) & eligible.k.lt(eligible.n),
        pairwise_vote_disagreement=2 * eligible.k * (eligible.n - eligible.k) / (eligible.n * (eligible.n - 1)),
    )
    by_language = groups.groupby(["language", "split"]).agg(
        groups=("n", "size"), positive_votes=("k", "sum"), votes=("n", "sum"),
        mean_positive_share=("p_positive", "mean"), mean_entropy_bits=("entropy_bits", "mean"),
        fraction_mixed_groups=("mixed_votes", "mean"), mean_pair_disagreement=("pairwise_vote_disagreement", "mean"),
    ).reset_index()
    by_painting = groups.groupby(["split", "painting"]).agg(
        eligible_languages=("language", "size"), minimum_positive_share=("p_positive", "min"),
        maximum_positive_share=("p_positive", "max"), sd_positive_share=("p_positive", "std"),
        mean_within_entropy_bits=("entropy_bits", "mean"),
    ).reset_index()
    by_painting["between_language_range"] = by_painting.maximum_positive_share - by_painting.minimum_positive_share
    by_painting.loc[by_painting.eligible_languages.eq(1), "between_language_range"] = np.nan
    painting_metadata = raw.drop_duplicates("painting")
    tables = {}
    for dimension in ("genre", "art_style"):
        annotation_count = raw.groupby([dimension, "split"]).size().rename("captions")
        painting_count = painting_metadata.groupby([dimension, "split"]).size().rename("paintings")
        tables[f"painting_{dimension}"] = pd.concat([annotation_count, painting_count], axis=1).reset_index()
    tables.update({
        "binary_votes_by_language_split": votes,
        "emotion_profile": emo,
        "swahili_emotions_by_split": swahili_by_split,
        "group_vote_count_distribution": valid_groups.groupby(["split", "n"]).size().rename("groups").reset_index(),
        "positive_share_distribution": groups.groupby(["split", "p_positive"]).size().rename("groups").reset_index(),
        "eligible_group_stats": groups,
        "entropy_disagreement_by_language": by_language,
        "between_language_spread": by_painting,
    })
    return tables


def _mask_example(raw, valid, valid_groups, train, scenarios):
    p = MASK_EXAMPLE
    captions = raw.loc[raw.painting.eq(p)].copy()
    captions["binary_vote"] = valid.positive.reindex(captions.index).map({1.0: "positive", 0.0: "negative"}).fillna("excluded")
    captions = captions.sort_values("language", kind="stable")
    votes = valid_groups.loc[valid_groups.painting.eq(p)].copy()
    all_language_rows = pd.DataFrame(captions.groupby("language").size().rename("raw_captions"))
    all_language_rows = all_language_rows.join(votes.set_index("language")[["k", "n", "p_positive"]])
    all_language_rows[["k", "n"]] = all_language_rows[["k", "n"]].fillna(0).astype(int)
    all_language_rows["negative"] = all_language_rows.n - all_language_rows.k
    all_language_rows["eligible"] = all_language_rows.n.ge(5)
    prior, pooled = priors(train)
    all_language_rows["pooled_train_prior"] = prior
    revealed = scenarios.sources.loc[scenarios.sources.painting.eq(p)].copy()
    hidden = scenarios.targets.loc[scenarios.targets.painting.eq(p)].copy()
    revealed["source_prior"] = revealed.source_language.map(prior).fillna(pooled)
    revealed["source_residual"] = revealed.source_p_positive - revealed.source_prior
    masks = pd.concat([
        revealed[SCENARIO + ["source_language"]].rename(columns={"source_language": "language"}).assign(role="revealed"),
        hidden[SCENARIO + ["target_language"]].rename(columns={"target_language": "language"}).assign(role="hidden"),
    ], ignore_index=True).merge(all_language_rows.reset_index(), on="language", validate="many_to_one")
    masks = masks.sort_values(["mask", "role", "language"])
    rows = features(scenarios, prior, pooled).loc[lambda f: f.painting.eq(p)].reset_index(drop=True)
    numeric_names = rows.drop(columns=TARGET + ["k", "n"]).columns.tolist()
    target_names = [f"target_indicator__{lang}" for lang in prior.index]
    interaction_names = [f"center_x_target_indicator__{lang}" for lang in prior.index]
    lr = pd.DataFrame(logistic_matrix(rows, prior.index), columns=numeric_names + target_names + interaction_names)
    cb = catboost_matrix(rows)
    indices = rows[TARGET].rename(columns={"target_language": "target_key"})
    schema = pd.DataFrame([
        {"model": model, "position": position, "feature": feature,
         "dtype": str(matrix[feature].dtype)}
        for model, matrix in (("binomial logistic", lr), ("CatBoost", cb))
        for position, feature in enumerate(matrix.columns, 1)
    ])
    summary = rows[TARGET + ["k", "n", "revealed", "positive_share", "center", "spread", "target_prior"]].copy()
    summary["observed_positive_share"] = summary.k / summary.n
    for model, regularizer in SHRINKAGES.items():
        summary[model] = (summary.target_prior + summary.revealed / (summary.revealed + regularizer) * summary.center).clip(.01, .99)
    return {
        "mask_captions": captions,
        "mask_languages": all_language_rows.reset_index(),
        "mask_assignments": masks,
        "mask_revealed_features": revealed,
        "mask_target_features": summary,
        "mask_logistic_matrix": pd.concat([indices, lr], axis=1),
        "mask_catboost_matrix": pd.concat([indices, cb], axis=1),
        "model_feature_order": schema,
        "mask_artwork": pd.DataFrame([{
            "painting": p, "artist": MASK_ARTIST, "title": MASK_TITLE, "year": MASK_YEAR,
            "image_name": captions.image_name.iloc[0], "dataset_split": "train",
            "image_rights": "WikiArt source image. Artwork rights remain with the respective holders.",
            "wikiart": "https://www.wikiart.org/en/giorgio-morandi/cortile-di-via-fondazza-1956",
        }]),
    }


def build_dataset_audit(root):
    """Return verified EDA tables, including data underlying every figure."""
    raw, valid, valid_groups, eligible, train, val, phase, dev, scenarios, folds = build_data(root)
    provenance = {
        "raw_rows": len(raw), "paintings": raw.painting.nunique(), "raw_languages": raw.language.nunique(),
        "genres": raw.genre.nunique(), "art_styles": raw.art_style.nunique(), "mappable_rows": len(valid),
        "eligible_groups": len(eligible), "eligible_languages": eligible.language.nunique(),
        "train_revealed_languages": scenarios.sources.source_language.nunique(),
        "train_hidden_languages": scenarios.targets.target_language.nunique(),
        "development_source_languages": phase.source_language.nunique(),
        "development_target_languages": phase.target_language.nunique(),
        "development_revealed_source_rows": len(dev.sources),
        "development_hidden_target_rows": len(dev.targets),
    }
    old_tables = dataset_tables(raw, valid, valid_groups, eligible)
    old_tables.update(development_tables(phase, dev, val))
    splits = old_tables["dataset_split_accounting"]
    splits["groups_with_no_mappable_votes"] = (
        splits.all_painting_language_groups - splits.groups_with_valid_votes
    )
    old_tables.update({
        "overview": pd.DataFrame([provenance]),
        "phase_language_roles": _language_roles(raw, valid, eligible, train, phase, scenarios),
        "training_flow": pd.DataFrame([scenario_counts(train, scenarios)]),
        "training_folds": fold_accounting(train, scenarios, folds),
        "painting_fold_assignments": folds,
        **_annotation_distributions(raw, valid, valid_groups, eligible),
        **_mask_example(raw, valid, valid_groups, train, scenarios),
    })
    return old_tables


def _heatmap(ax, table, colorbar, *, vmax=None, labels_x=None):
    image = ax.imshow(table, cmap=SEQUENTIAL, vmin=0, vmax=vmax, aspect="auto", interpolation="none")
    ax.set_yticks(range(len(table)), table.index)
    ax.set_xticks(range(len(table.columns)), labels_x if labels_x is not None else table.columns,
                  rotation=55, ha="right")
    ax.figure.colorbar(image, ax=ax, label=colorbar, shrink=.82)


def _figure(fig, name, title, subtitle, files, root, show):
    fig.suptitle(title, fontsize=20, color=INK, weight="bold")
    fig.supxlabel(subtitle, color=NEUTRAL, fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(root / f"dataset_{name}.{ext}", dpi=240, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)
    return {"figure": f"dataset_{name}", "title": title, "caption": subtitle, "tables": ", ".join(files)}


def _make_figures(repo, root, tables, show):
    figures = []

    def save(fig, name, title, subtitle, *files):
        figures.append(_figure(fig, name, title, subtitle, [f"dataset_{name}.csv" for name in files], root, show))

    roles = tables["phase_language_roles"].set_index("language")
    order = roles.index
    counts = tables["annotation_counts_by_language"].set_index("language").reindex(order)
    color = [COPPER if lang == "Swahili" else BLUE for lang in order]
    fig, axes = plt.subplots(1, 3, figsize=(13, 9), constrained_layout=True, sharey=True)
    for ax, values, title in [
        (axes[0], counts.raw_rows, "Raw captions"),
        (axes[1], counts.valid_rows, "Binary-mappable captions"),
        (axes[2], counts.eligible_groups, "Eligible groups"),
    ]:
        ax.barh(order, values, color=color)
        ax.set_xlabel(title + " (count)")
        ax.grid(axis="x", color=GRID, alpha=.7)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    save(fig, "language_coverage", "Caption and eligibility coverage across 28 languages",
         "Train and validation combined. Eligibility requires at least five binary-mappable votes per painting and language.",
         "annotation_counts_by_language", "phase_language_roles")

    fig, ax = plt.subplots(figsize=(10, 8.5), constrained_layout=True)
    emotion = tables["emotion_profile"].pivot(index="language", columns="emotion", values="share_within_language")
    _heatmap(ax, 100 * emotion.reindex(index=order, columns=EMOTIONS), "% of mappable captions", vmax=100)
    ax.set_ylabel("Annotation language")
    ax.set_xlabel("Original emotion label")
    save(fig, "emotions", "Distribution of the eight scored emotions",
         "Each row is normalized within its annotation language. Positive classes are shown first.",
         "emotion_profile")

    swahili = tables["swahili_emotions_by_split"].pivot(index="emotion", columns="split", values="share_of_mappable_votes")
    swahili = 100 * swahili.reindex(EMOTIONS)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), constrained_layout=True)
    x = np.arange(len(EMOTIONS))
    for split, color, delta in [("train", BLUE, -.18), ("val", COPPER, .18)]:
        ax.bar(x + delta, swahili[split], width=.3, color=color,
               label="Validation" if split == "val" else "Train")
    ax.set_xticks(x, EMOTIONS, rotation=25, ha="right")
    ax.set(ylabel="Percentage of mappable Swahili votes", xlabel="Original emotion label")
    ax.grid(axis="y", color=GRID, alpha=.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    save(fig, "swahili_emotions", "Swahili annotation emotions by split",
         "Train: 6,942 mappable captions. Validation: 372. First four labels map to positive sentiment.",
         "swahili_emotions_by_split")

    votes = tables["binary_votes_by_language_split"]
    prior = roles.train_pooled_prior
    fig, axes = plt.subplots(1, 2, figsize=(11, 9), constrained_layout=True, sharey=True)
    for ax, split in [(axes[0], "train"), (axes[1], "val")]:
        split_votes = votes.loc[votes.split.eq(split)].set_index("language").reindex(order)
        ax.barh(order, split_votes.positive_share, color=GREEN, label="Positive votes")
        ax.barh(order, 1 - split_votes.positive_share, left=split_votes.positive_share,
                color="#D9E2E4", label="Negative votes")
        if split == "train":
            ax.scatter(prior, order, c=INK, marker="|", s=100, label="Eligible pooled Train prior", zorder=3)
        ax.set(xlim=(0, 1), xlabel="Share of binary-mappable votes", title=split.capitalize())
        ax.legend(loc="lower center", bbox_to_anchor=(.5, -.19), frameon=False)
    axes[0].invert_yaxis()
    save(fig, "polarity_priors", "Vote polarity and fitted language priors",
         "Bars use every mappable vote. Train markers use only eligible groups. Absent markers indicate no eligible Train group.",
         "binary_votes_by_language_split", "phase_language_roles")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1), constrained_layout=True)
    vote_counts = tables["group_vote_count_distribution"].groupby("n")["groups"].sum()
    axes[0].bar(vote_counts.index, vote_counts, color=BLUE)
    axes[0].axvline(4.5, linestyle="--", color=COPPER, lw=2, label="Eligibility cutoff")
    axes[0].set(xlabel="Binary-mappable votes in group", ylabel="Painting–language groups (count)",
                title="Votes per group")
    axes[0].legend(frameon=False)
    shares = tables["positive_share_distribution"].groupby("p_positive")["groups"].sum()
    axes[1].bar(shares.index, shares, width=.021, color=GREEN)
    axes[1].set(xlabel="Observed positive vote share", ylabel="Eligible groups (count)",
                title="Eligible-group outcomes")
    save(fig, "vote_density", "Support and empirical sentiment distributions",
         "Released Train and validation. Eligible outcomes exclude groups with one to four mappable votes.",
         "group_vote_count_distribution", "positive_share_distribution")

    genre = tables["painting_genre"].groupby("genre").paintings.sum().sort_values()
    style = tables["painting_art_style"].groupby("art_style").paintings.sum().sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(12, 8.5), constrained_layout=True)
    for ax, data, label in [(axes[0], genre, "Dataset genre"), (axes[1], style, "Dataset art style")]:
        tags = data.index.str.replace("_", " ")
        ax.barh(tags, data, color=BLUE)
        ax.set(xlabel="Distinct paintings (count)", ylabel=label)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
    save(fig, "artwork_coverage", "Genres and styles in the released artwork sample",
         "Each painting is counted once per dataset metadata field. Includes Train and validation.",
         "painting_genre", "painting_art_style")

    fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=True)
    cooccur = tables["language_cooccurrence"].set_index("language")
    _heatmap(ax, cooccur, "Distinct shared paintings (count)")
    ax.set(xlabel="Eligible language", ylabel="Eligible language")
    save(fig, "cooccurrence", "Eligible-language co-occurrence within the same artwork",
         "Train and validation. Diagonal values count paintings with an eligible group for that language.",
         "language_cooccurrence")

    fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=True)
    support = tables["development_source_target_support"].set_index("target_language")
    _heatmap(ax, support, "Distinct paintings (count)")
    ax.set(xlabel="Revealed source language", ylabel="Hidden target language")
    save(fig, "development_support", "Official Development support by ordered language pair",
         "The organizer asks for 2,320 triples. A zero count marks an unrequested source–target combination.",
         "development_source_target_support")

    entropy = tables["entropy_disagreement_by_language"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 9), constrained_layout=True)
    for split, palette, symbol in [("train", BLUE, "o"), ("val", COPPER, "s")]:
        split_entropy = entropy.loc[entropy.split.eq(split)].set_index("language").reindex(order)
        axes[0].scatter(split_entropy.mean_entropy_bits, order, color=palette, marker=symbol, label=split)
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Mean binary entropy (bits per group)", ylabel="Annotation language",
                title="Disagreement within language groups", xlim=(0, 1))
    axes[0].legend(frameon=False)
    spread = tables["between_language_spread"]
    for split, color in [("train", BLUE), ("val", COPPER)]:
        scores = spread.loc[spread.split.eq(split), "between_language_range"].dropna()
        axes[1].hist(scores, bins=np.linspace(0, 1, 12), density=False, histtype="step", linewidth=2,
                     label=f"{split} (n={len(scores):,})", color=color)
    axes[1].set(xlabel="Maximum minus minimum observed share", ylabel="Distinct paintings (count)",
                title="Disagreement between eligible languages")
    axes[1].legend(frameon=False)
    save(fig, "sentiment_disagreement", "Empirical agreement within and between languages",
         "Each eligible group has equal weight for mean entropy. Ranges require two or more eligible groups on a painting.",
         "entropy_disagreement_by_language", "between_language_spread")

    fig, ax = plt.subplots(figsize=(13.5, 4.9), constrained_layout=True)
    split = tables["dataset_split_accounting"].set_index("split")
    training = tables["training_flow"].iloc[0]
    stages = [
        ("Raw Train\ncaptions", split.loc["train", "annotations"]),
        ("Mappable\ncaptions", split.loc["train", "valid_annotations"]),
        ("Eligible\nlanguage groups", training.eligible_groups),
        ("Simulated\nmasks", training.masks),
        ("Hidden target\nfit rows", training.hidden_target_rows),
        ("Expanded\nscoring triples", training.source_target_triplets),
    ]
    positions = np.arange(len(stages))
    for pos, (name, value) in zip(positions, stages):
        ax.text(pos, 1.05, f"{value:,}", ha="center", va="center", size=24,
                color=COPPER if pos in (4, 5) else GREEN, weight="bold")
        ax.text(pos, .60, name, ha="center", va="center", size=13, color=INK)
        if pos < len(stages) - 1:
            ax.annotate("", xy=(pos + .71, .85), xytext=(pos + .3, .85),
                        arrowprops={"arrowstyle": "->", "color": NEUTRAL, "lw": 1.2})
    ax.set(xlim=(-.5, 5.5), ylim=(0, 1.5))
    ax.axis("off")
    save(fig, "training_flow", "The ST2 pipeline changes the unit of observation",
         "Three masks on each of 1,553 multilanguage paintings. Each hidden target is a fit row. Each source–target combination is a score row.",
         "dataset_split_accounting", "training_flow")

    fig, (art, ax) = plt.subplots(1, 2, figsize=(13.6, 6.4), gridspec_kw={"width_ratios": [1.05, 1.7]},
                                  constrained_layout=True)
    artwork = tables["mask_artwork"].iloc[0]
    with Image.open(repo / "images" / artwork.image_name) as original:
        art.imshow(original.convert("RGB"))
    art.set_title(f"{artwork.artist}\n{artwork.title}, {artwork.year}", fontsize=13)
    art.axis("off")
    masks = tables["mask_assignments"]
    mask_roles = masks.pivot(index="mask", columns="language", values="role")
    mask_groups = tables["mask_languages"].query("eligible").set_index("language")
    ax.set(xlim=(-.6, len(mask_roles.columns)-.5), ylim=(-.6, len(mask_roles)-.55))
    ax.set_xticks(range(len(mask_roles.columns)), mask_roles.columns, rotation=32, ha="right")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(mask_roles)), [f"Mask {mask}" for mask in mask_roles.index])
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, (_, row) in enumerate(mask_roles.iterrows()):
        for j, (language, role) in enumerate(row.items()):
            counts = mask_groups.loc[language]
            ax.text(j, i, f"{role.title()}\n{counts.k}/{counts.n}", ha="center", va="center",
                    color=GREEN if role == "revealed" else COPPER, weight="bold", fontsize=10)
    save(fig, "training_masks", "Three simulated masks on one training painting",
         "Numbers give positive votes / mappable votes. Each mask changes the inputs while repeatedly supervising the Swahili target with 3/5.",
         "mask_artwork", "mask_assignments", "mask_target_features")
    return pd.DataFrame(figures)


def run(root, out, show=False):
    """Write tables and figures without modifying historical experiment artifacts."""
    root, out = Path(root).resolve(), Path(out).resolve()
    table_dir = out / "tables/multilingual"
    figure_dir = out / "figures/multilingual"
    for path in (table_dir, figure_dir):
        path.mkdir(parents=True, exist_ok=True)
    tables = build_dataset_audit(root)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": INK, "axes.titleweight": "medium",
        "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": GRID,
        "xtick.color": INK, "ytick.color": INK, "savefig.facecolor": "white",
    }):
        tables["figure_index"] = _make_figures(root, figure_dir, tables, show)
    for name, frame in tables.items():
        frame.to_csv(table_dir / f"dataset_{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="ArtEmotion-28 checkout")
    parser.add_argument("--out", type=Path, default=Path.cwd(), help="Directory containing figures and tables")
    args = parser.parse_args()
    run(args.root, args.out)
