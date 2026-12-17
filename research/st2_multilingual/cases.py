"""Audit six illustrative Development painting–target groups using archived predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from research.data import KEYS, NEGATIVE, POSITIVE, load_annotations, load_phase, sentiment_groups
from research.metrics import vote_log_loss
from research.st2.model import priors

PROBABILITIES = {
    "official_blend": "blend",
    "shrinkage_0.5": "shrinkage",
    "shrinkage_2": "shrinkage_2",
    "shrinkage_5": "shrinkage_5",
    "binomial": "binomial",
    "catboost": "catboost",
}
GROUP = ["painting", "target_language"]
METADATA = {
    "albrecht-durer_the-sudarium-of-st-veronica-1510":
        ("Albrecht Dürer", "The Sudarium of Saint Veronica", 1510),
    "medi-wechsler-dinu_portrait-of-mamut":
        ("Medi Wechsler Dinu", "Portrait of Mamut", None),
    "ad-reinhardt_yellow-painting-1949":
        ("Ad Reinhardt", "Yellow Painting", 1949),
    "vincent-van-gogh_wheat-field-with-cypresses":
        ("Vincent van Gogh", "Wheat Field with Cypresses", None),
    "mikhail-nesterov_old-painter-1884":
        ("Mikhail Nesterov", "Old Painter", 1884),
    "rembrandt_batavernas-trohetsed-1662":
        ("Rembrandt", "Batavernas trohetsed", 1662),
}


def identify_cases(targets):
    """Choose extremes within each stratum, with distinct artwork across all six cases."""
    choices = []
    used_paintings = set()
    criteria = [
        ("success", "improvement", False),
        ("overprediction", "binomial_error", False),
        ("underprediction", "binomial_error", True),
    ]
    for category, ranking, ascending in criteria:
        for swahili in (False, True):
            eligible = targets.loc[
                targets["target_language"].eq("Swahili").eq(swahili)
                & ~targets["painting"].isin(used_paintings)
            ]
            case = eligible.sort_values(
                [ranking, "painting", "target_language"], ascending=[ascending, True, True]
            ).iloc[0].to_dict()
            used_paintings.add(case["painting"])
            choices.append(dict(case_id=f"C{len(choices) + 1:02}", category=category, **case))
    return pd.DataFrame(choices)


def build_cases(root, out, archive):
    raw = load_annotations(root)
    eligible = sentiment_groups(raw)
    train = eligible.loc[eligible["split"].eq("train")]
    val = eligible.loc[eligible["split"].eq("val")]
    prior, pooled = priors(train)
    phase = load_phase(root, "st2", "dev")
    triples = KEYS["st2"]
    scored = pd.read_csv(archive / "scored_development.csv")
    support = phase.merge(scored, on=triples, validate="one_to_one",
                          how="outer", indicator=True, suffixes=("_phase", ""))
    if not support["_merge"].eq("both").all() or not np.allclose(
        support["source_p_positive_phase"], support["source_p_positive"], rtol=0, atol=1e-12
    ):
        raise ValueError("Archived ST2 inputs differ from the official Development triples")

    gold = val.rename(columns={"language": "target_language"})
    gold_check = scored.merge(gold[GROUP + ["k", "n"]], on=GROUP,
                              validate="many_to_one", suffixes=("", "_gold"), how="left")
    if not gold_check["k"].eq(gold_check["k_gold"]).all() or not gold_check["n"].eq(gold_check["n_gold"]).all():
        raise ValueError("Archived target vote counts differ from the public validation annotations")
    scored["observed"] = scored["k"] / scored["n"]
    scored["target_prior"] = scored["target_language"].map(prior).fillna(pooled)
    for model, label in PROBABILITIES.items():
        scored[f"{label}_loss"] = vote_log_loss(scored["k"], scored["n"], scored[model])
    invariant = ["k", "n", "observed", "target_prior"] + list(PROBABILITIES)[1:]
    if scored.groupby(GROUP)[invariant].nunique().gt(1).any().any():
        raise ValueError("A multi-source prediction or target varies within the same painting–target")
    scored["binomial_error"] = scored["binomial"] - scored["observed"]
    scored["improvement"] = scored["blend_loss"] - scored["binomial_loss"]
    targets = scored.groupby(GROUP, as_index=False).agg(
        k=("k", "first"), n=("n", "first"), observed=("observed", "first"),
        target_prior=("target_prior", "first"), sources=("source_language", "size"),
        blend_mean=("official_blend", "mean"), shrinkage=("shrinkage_0.5", "first"),
        shrinkage_2=("shrinkage_2", "first"), shrinkage_5=("shrinkage_5", "first"),
        binomial=("binomial", "first"), catboost=("catboost", "first"),
        binomial_error=("binomial_error", "first"), blend_loss=("blend_loss", "mean"),
        shrinkage_loss=("shrinkage_loss", "first"), shrinkage_2_loss=("shrinkage_2_loss", "first"),
        shrinkage_5_loss=("shrinkage_5_loss", "first"),
        binomial_loss=("binomial_loss", "first"), catboost_loss=("catboost_loss", "first"),
        improvement=("improvement", "mean"),
    )
    summary = identify_cases(targets)
    summary["negative"] = summary["n"] - summary["k"]
    images = raw[["painting", "image_name", "genre", "art_style"]].drop_duplicates("painting")
    summary = summary.merge(images, on="painting", validate="one_to_one")
    for image in summary["image_name"]:
        with Image.open(root / "images" / image) as actual:
            actual.verify()
    labels = summary["painting"].map(METADATA)
    if labels.isna().any():
        raise ValueError("A selected case has no reviewed artwork metadata")
    summary[["artist", "title", "year"]] = pd.DataFrame(labels.to_list(), index=summary.index)
    summary["year"] = summary["year"].astype("Int64")
    summary["attribution"] = "Image from the ArtEmotion-28 release, attributed to WikiArt"
    summary["rights"] = "Third-party artwork. Dataset annotation licence excludes images."
    summary["image_source"] = "https://github.com/artemotion-28/artemotion-28/tree/main/images"

    sources = summary[GROUP + ["case_id"]].merge(scored, on=GROUP, validate="one_to_many")
    source_votes = val[["painting", "language", "k", "n", "p_positive"]].rename(
        columns={"language": "source_language", "p_positive": "observed"})
    sources = sources[["case_id", "painting", "source_language", "source_p_positive",
                       "official_blend", "blend_loss"]].merge(
        source_votes, on=["painting", "source_language"], validate="many_to_one", how="left")
    sources = sources.rename(columns={"official_blend": "blend_prediction",
                                      "source_p_positive": "phase_share"})
    if not np.allclose(sources["phase_share"], sources["observed"], atol=5.1e-7, rtol=0):
        raise ValueError("Source shares differ from the corresponding public validation counts")
    sources["negative"] = sources["n"] - sources["k"]
    sources["prior"] = sources["source_language"].map(prior).fillna(pooled)
    sources["residual"] = sources["phase_share"] - sources["prior"]
    source_roles = sources[["case_id", "painting", "source_language"]].rename(
        columns={"source_language": "language"}).assign(role="revealed")
    target_roles = summary[["case_id", "painting", "target_language"]].rename(
        columns={"target_language": "language"}).assign(role="hidden")
    captions = pd.concat([source_roles, target_roles], ignore_index=True).merge(
        raw.loc[raw["split"].eq("val"), ["painting", "language", "emotion", "caption"]],
        on=["painting", "language"], validate="one_to_many")
    mapping = {**dict.fromkeys(POSITIVE, "positive"), **dict.fromkeys(NEGATIVE, "negative")}
    captions["polarity"] = captions["emotion"].map(mapping).fillna("excluded")

    out = out / "tables" / "multilingual"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "cases_summary.csv", index=False)
    sources.to_csv(out / "cases_sources.csv", index=False)
    captions.to_csv(out / "cases_captions.csv", index=False)
    omission = out / "source_omission_paintings.csv"
    if omission.exists():
        effects = pd.read_csv(omission).merge(summary[GROUP + ["case_id"]], on=GROUP, validate="many_to_one")
        effects.to_csv(out / "cases_source_omissions.csv", index=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path.cwd())
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    build_cases(args.root, args.out, args.archive or args.root / "results/original-st2")
