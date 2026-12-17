"""Verify archived frozen SigLIP 2 results on the public ST3 Development inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.data import KEYS, load_annotations, load_phase, sentiment_groups
from research.metrics import st3_scores
from research.st3.diagnostics import development_diagnostics
from research.submission import validate_zip

MODELS = ["language_prior", "visual_logistic", "visual_residual"]


def verify_st3(root, out, archive):
    manifest = json.loads((archive / "manifest.json").read_text())
    recorded = json.loads((archive / "metrics.json").read_text())
    for relative, expected in manifest["inputs_sha256"].items():
        with (root / relative).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"ST3 source hash differs for {relative}")
    if recorded["phase"] != "dev" or manifest["encoder"] != recorded["encoder"]:
        raise ValueError("Expected aligned ST3 Development archives")
    if manifest["config"]["encoder"] != "siglip2":
        raise ValueError("Expected the original frozen SigLIP 2 experiment")
    phase = load_phase(root, "st3", "dev")
    key = KEYS["st3"]
    votes = sentiment_groups(load_annotations(root))
    dev_votes = votes.loc[votes["split"].eq("val"), key + ["k", "n"]]
    gold = phase.merge(dev_votes, on=key, validate="one_to_one")
    if len(gold) != len(phase):
        raise ValueError("ST3 Development inputs have missing gold votes")

    metrics = []
    calibration = []
    for model in MODELS:
        pred = pd.read_csv(archive / f"{model}.csv")
        joined = gold.merge(pred[key + ["p_positive"]], on=key, how="outer",
                            indicator=True, validate="one_to_one")
        if not joined["_merge"].eq("both").all():
            raise ValueError(f"Incomplete archived predictions for {model}")
        zippath = archive / f"{model}.zip"
        validate_zip(zippath, "st3", phase)
        with ZipFile(zippath) as zipped:
            with zipped.open("predictions.csv") as stream:
                submitted = pd.read_csv(stream)
        zip_comparison = pred.merge(submitted, on=key, how="outer", indicator=True,
                                    validate="one_to_one", suffixes=("_csv", "_zip"))
        if not zip_comparison["_merge"].eq("both").all() or not np.allclose(
            zip_comparison["p_positive_csv"], zip_comparison["p_positive_zip"], rtol=0, atol=5.1e-7
        ):
            raise ValueError(f"Submission ZIP diverges from archived CSV for {model}")

        result, bins = development_diagnostics(joined)
        previous = recorded["models"][model]
        for metric in ("official_style_contrast", "official_style_log_loss_bits"):
            np.testing.assert_allclose(result[metric], previous[metric], atol=5.1e-7, rtol=0)
        for metric, value in result["swahili"].items():
            if value is None and previous["swahili"][metric] is None:
                continue
            np.testing.assert_allclose(value, previous["swahili"][metric], atol=5.1e-7, rtol=0)
        score = st3_scores(joined)
        metrics.append({
            "model": model,
            "provenance": "Original recorded SigLIP 2 run, verified local replay of predictions",
            "contrast": result["official_style_contrast"],
            "multilingual_log_loss_bits": result["official_style_log_loss_bits"],
            "contrast_paintings": len(score["by_painting"]),
            "development_pairs": len(joined),
            "development_paintings": joined["painting"].nunique(),
            **{f"swahili_{k}": v for k, v in result["swahili"].items()},
        })
        calibration.append(bins.assign(model=model))
    reference = recorded["organizer_reported_clip_dev"]
    metrics.append({
        "model": "organizer_clip", "provenance": "Organizer documentation, published reference",
        "contrast": reference["official_style_contrast"],
        "multilingual_log_loss_bits": reference["official_style_log_loss_bits"],
    })
    tables = out / "tables" / "multilingual"
    figures = out / "figures" / "multilingual"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    values = pd.DataFrame(metrics)
    values.to_csv(tables / "st3_verified_comparison.csv", index=False)
    pd.concat(calibration, ignore_index=True).to_csv(tables / "st3_swahili_calibration_bins.csv", index=False)
    labels = ["Language prior", "Visual Logistic", "Visual Residual", "CLIP reference"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    palette = ["#667586", "#137878", "#6e509b", "#ae642f"]
    for ax, metric, title in zip(
        axes, ("contrast", "multilingual_log_loss_bits"),
        ("Within-painting contrast ↑", "Multilingual vote log loss ↓"),
    ):
        bars = ax.barh(labels, values[metric], color=palette)
        ax.invert_yaxis()
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10)
        ax.set_xlim(0, 1.22 * values[metric].max())
        ax.set_title(title, loc="left", fontsize=13)
        ax.set_xlabel("Pearson correlation" if metric == "contrast" else "Bits per vote")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("ST3 on public Development", fontsize=17, fontweight="bold")
    fig.supxlabel("Original SigLIP 2 predictions rescored locally. CLIP values from organizer documentation.",
                  fontsize=9.5, color="#44525d")
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"st3_verified_results.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path.cwd())
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    print(verify_st3(args.root, args.out, args.archive or args.root / "results/original-st3").to_string(index=False))
