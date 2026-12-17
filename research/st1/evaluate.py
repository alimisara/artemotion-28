"""Score aligned real and synthetic-decoy rows and package phase predictions."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from research.data import EMOTIONS, emotion_rows, load_annotations, load_phase
from research.metrics import st1_decoy_check, st1_scores
from research.submission import validate_zip, write_submission

LABELS = sorted(EMOTIONS)
TARGET = "Swahili"


def frames(root, seed):
    annotated = emotion_rows(load_annotations(root))
    train = annotated.loc[annotated["split"].eq("train")].reset_index(drop=True)
    real = annotated.loc[annotated["split"].eq("val")].reset_index(drop=True)
    real["image"] = real["image_name"]
    decoy = real.copy()
    # Select uniformly from all held-out paintings except the real one.
    choices = sorted(real["image"].unique())
    indices = pd.Index(choices).get_indexer(real["image"])
    sampled = np.random.default_rng(seed).integers(len(choices) - 1, size=len(real))
    decoy["image"] = np.asarray(choices)[sampled + (sampled >= indices)]
    train["image"] = train["image_name"]
    return train, real, decoy


def save_evaluation(directory, gold, decoy_images, predictions):
    """Predictions maps a run name to aligned (real_labels, decoy_labels)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    swahili = gold["language"].eq(TARGET).to_numpy()
    exported = gold[["painting", "language", "emotion", "image"]].assign(
        decoy_image=decoy_images)
    results = {}
    for mode, (real, decoy) in predictions.items():
        by_language = st1_scores(gold.assign(label=real))
        by_language["by_language"].to_csv(directory / f"{mode}_by_language.csv", index=False)
        run = {"all_languages": by_language["macro"],
               "all_languages_decoy": st1_decoy_check(gold["emotion"], real, decoy)}
        for evaluation, preds in (("real", real), ("decoy", decoy)):
            y = gold.loc[swahili, "emotion"]
            p = np.asarray(preds)[swahili]
            scores = st1_scores(gold.loc[swahili].assign(label=p))["macro"]
            run[f"swahili_{evaluation}"] = scores
            matrix = confusion_matrix(y, p, labels=LABELS)
            pd.DataFrame(matrix, columns=LABELS, index=LABELS).to_csv(
                directory / f"{mode}_swahili_{evaluation}_confusion.csv", index_label="gold")
            report = classification_report(y, p, labels=LABELS, zero_division=0, output_dict=True)
            pd.DataFrame.from_dict({label: report[label] for label in LABELS}, orient="index").to_csv(
                directory / f"{mode}_swahili_{evaluation}_per_class.csv")
        run["swahili_decoy_check"] = st1_decoy_check(
            gold.loc[swahili, "emotion"], np.asarray(real)[swahili], np.asarray(decoy)[swahili])
        results[mode] = run
        exported[f"{mode}_real"] = real
        exported[f"{mode}_decoy"] = decoy
    if {"text", "multimodal"} <= results.keys():
        results["swahili_gain"] = (results["multimodal"]["swahili_real"]["macro_f1"]
                                    - results["text"]["swahili_real"]["macro_f1"])
    exported.to_csv(directory / "validation_predictions.csv", index_label="validation_row")
    return results


def save_phase(directory, root, phase, predict):
    phase_rows = load_phase(root, "st1", phase)
    text, multimodal = predict(phase_rows)
    files = {"predictions_text.csv": phase_rows[["id"]].assign(label=text),
             "predictions_multimodal.csv": phase_rows[["id"]].assign(label=multimodal)}
    for name, frame in files.items():
        frame.to_csv(Path(directory) / name, index=False)
    path = write_submission(Path(directory) / f"st1_{phase}.zip", "st1", phase_rows, files)
    validate_zip(path, "st1", phase_rows)
    return path


def plot_swahili_confusions(directory):
    """Draw real-image count matrices for the two required runs."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    directory = Path(directory)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    matrices = [pd.read_csv(directory / f"{mode}_swahili_real_confusion.csv",
                            index_col=0).to_numpy() for mode in ("text", "multimodal")]
    highest = max(matrix.max() for matrix in matrices)
    for axis, matrix, title in zip(axes, matrices, ("Text only", "Multimodal with real image")):
        display = ConfusionMatrixDisplay(matrix, display_labels=LABELS)
        display.plot(ax=axis, xticks_rotation=45, cmap="Blues", colorbar=False,
                     im_kw={"vmin": 0, "vmax": highest})
        axis.set_title(title)
    figure.suptitle("ST1 · Swahili Development confusion matrices")
    figure.savefig(directory / "swahili_confusions.png", dpi=160)
    return figure
