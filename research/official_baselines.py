"""Run the official baseline scripts and persist their artifacts on Drive."""
import argparse
from contextlib import chdir
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from unittest.mock import patch

from .data import EMOTIONS, KEYS, load_annotations, load_phase, sentiment_groups
from .metrics import st1_decoy_check, st1_scores, st2_scores, st3_scores
from .runtime import run_manifest, save_manifest
from .submission import validate_zip

REFERENCE = {
    "st1": {"text_only_macro_f1": 0.550, "multimodal_macro_f1": 0.535,
            "multimodal_decoy_macro_f1": 0.522, "multimodal_shuffled_macro_f1": 0.524,
            "image_only_macro_f1": 0.161},
    "st2": {"log_loss_bits": 0.795},
    "st3": {"contrast": 0.448, "log_loss_bits": 0.750},
}


def _persist_directory(local, persistent):
    persistent.mkdir(parents=True, exist_ok=True)
    if local.is_symlink() and local.resolve() == persistent.resolve():
        return
    if local.exists() or local.is_symlink():
        raise RuntimeError(f"{local} already exists. Use a fresh notebook checkout for this run.")
    local.symlink_to(persistent, target_is_directory=True)


def _plot(frame, columns, path, xlabel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, max(3, len(frame) * .29)))
    frame[columns].plot.barh(ax=ax, color=["#276d84", "#9e542f"][:len(columns)])
    ax.set(xlabel=xlabel, ylabel="")
    if len(columns) == 1 and ax.get_legend() is not None:
        ax.get_legend().remove()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _st1(work, phase, output, image_only):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The official ST1 reproduction requires a Colab GPU runtime.")
    env = {k: v for k, v in os.environ.items() if k not in {"EPOCHS", "PATIENCE"}}
    modes = ["text_only", "multimodal"]
    if image_only:
        modes.append("image_only")
    for mode in [*modes, "summary"]:
        subprocess.run(["bash", "run_all.sh", mode], cwd=work, env=env, check=True)
    subprocess.run([sys.executable, "predict_phase.py", "--phase", phase], cwd=work, check=True)
    return {"gpu": torch.cuda.get_device_name(0), "modes": modes}


def _st1_report(output, modes):
    import pandas as pd

    labels = sorted(EMOTIONS)  # Same index order as the official ST1 model.
    metrics, language_tables = {}, []
    for mode in modes:
        val = pd.read_csv(output / "results" / f"predictions_{mode}.csv")
        result = st1_scores(val.assign(label=val["pred"].map(dict(enumerate(labels)))))
        metrics[mode] = result["macro"]
        language_tables.append(result["by_language"].set_index("language")["macro_f1"].rename(mode))
        if mode == "multimodal":
            shuffled = val["pred_shuffled_images"]
            metrics["multimodal_shuffled"] = st1_scores(
                val.assign(label=shuffled.map(dict(enumerate(labels)))))["macro"]
            metrics["local_shuffled_image_check"] = st1_decoy_check(
                val["label"], val["pred"], shuffled)
    metrics["multimodal_gain_macro_f1"] = (
        metrics["multimodal"]["macro_f1"] - metrics["text_only"]["macro_f1"])
    frame = pd.concat(language_tables, axis=1).sort_values("multimodal")
    _plot(frame, modes[:2], output / "st1_macro_f1_by_language.png", "Macro-F1")
    return metrics


def _st2(work, phase, output):
    command = [sys.executable, "blend.py", "--phase", phase]
    process = subprocess.run(command, cwd=work, stdout=subprocess.PIPE, text=True, check=True)
    print(process.stdout, end="")
    (output / f"st2_{phase}.log").write_text(process.stdout, encoding="utf-8")
    weight = float(re.search(r"blend weight w = (\d+\.\d+)", process.stdout).group(1))
    with chdir(work):
        shares = runpy.run_path("blend.py")["training_shares"]()
    pooled = shares.groupby("language")[["k", "n"]].sum()
    save_manifest(output / "checkpoints" / "blend.json", {
        "weight": weight, "language_prior": (pooled["k"] / pooled["n"]).to_dict(),
        "overall_prior": float(pooled["k"].sum() / pooled["n"].sum()),
    })
    return {}


def _st3(work, phase, output):
    import joblib
    from sklearn.linear_model import LogisticRegression
    import torch

    models = output / "checkpoints"
    models.mkdir(parents=True, exist_ok=True)
    fit = LogisticRegression.fit

    def persist_fit(estimator, *args, **kwargs):
        fitted = fit(estimator, *args, **kwargs)
        joblib.dump(fitted, models / f"clip_language_lr_{phase}.joblib")
        return fitted

    with (chdir(work), patch.object(sys, "argv", ["clip_language_lr.py", "--phase", phase]),
          patch.object(LogisticRegression, "fit", persist_fit)):
        runpy.run_path("clip_language_lr.py", run_name="__main__")
    train = sentiment_groups(load_annotations(work.parents[1])).query("split == 'train'")
    save_manifest(models / "clip_feature_layout.json", {
        "language_order": sorted(train["language"].unique()),
        "feature_layout": "normalized CLIP image, language one-hot, language-major image interactions",
        "clip_cache": "results/clip_image_features.npz",
    })
    return {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def _sentiment_report(task, root, phase_frame, output):
    import pandas as pd

    val = sentiment_groups(load_annotations(root)).query("split == 'val'")
    predictions = pd.read_csv(output / "results" / "dev" / "predictions.csv")
    if task == "st2":
        observed = val.rename(columns={"language": "target_language"})
        rows = phase_frame.merge(predictions, on=KEYS[task], validate="one_to_one")
        rows = rows.merge(observed.drop(columns="p_positive"), on=["painting", "target_language"],
                          how="left", validate="many_to_one")
        scores = st2_scores(rows)
        by_target = scores.pop("by_target")
        by_target.to_csv(output / "st2_by_target.csv")
        _plot(by_target.sort_values("log_loss"), ["log_loss"],
              output / "st2_log_loss_by_target.png", "Development log loss (bits)")
        return {"log_loss_bits": scores["log_loss"], "local_jsd_bits": scores["jsd"],
                "local_pooled_shift_pearson": scores["shift_correlation"]}
    rows = predictions.merge(val.drop(columns="p_positive"), on=KEYS[task], how="left",
                             validate="one_to_one")
    scores = st3_scores(rows)
    scores["by_painting"].to_csv(output / "st3_contrast_by_painting.csv")
    scores["by_language"].to_csv(output / "st3_log_loss_by_language.csv")
    _plot(scores["by_language"].sort_values("log_loss"), ["log_loss"],
          output / "st3_log_loss_by_language.png", "Development log loss (bits)")
    return {"contrast": scores["contrast"], "log_loss_bits": scores["log_loss"]}


def run(root, output, task, phase="dev", image_only=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    phase_frame = load_phase(root, task, phase)
    work = root / "baselines" / task
    _persist_directory(work / "results", output / "results")
    if task == "st1":
        _persist_directory(work / "checkpoints", output / "checkpoints")
        hardware = _st1(work, phase, output, image_only)
    elif task == "st2":
        hardware = _st2(work, phase, output)
    else:
        hardware = _st3(work, phase, output)

    archive = output / "results" / f"{task}_{phase}_submission.zip"
    validate_zip(archive, task, phase_frame)
    metrics = {"organizer_reported_development": REFERENCE[task]}
    if phase == "dev":
        metrics["local_development"] = (_st1_report(output, hardware["modes"]) if task == "st1"
                                        else _sentiment_report(task, root, phase_frame, output))
    save_manifest(output / f"metrics_{phase}.json", metrics)
    manifest = run_manifest(root, inputs=["annotations/artelingo28_train_val.csv",
                                         f"phase_inputs/{phase}/{task}_test.csv"])
    if task == "st1":
        manifest["packages"]["accelerate"] = version("accelerate")
    manifest.update(task=task, phase=phase, prediction_rows=len(phase_frame), hardware=hardware)
    save_manifest(output / f"manifest_{phase}.json", manifest)
    print(json.dumps(metrics, indent=2))
    print(f"Validated submission: {archive}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(REFERENCE))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("dev", "test"), default="dev")
    parser.add_argument("--image-only", action="store_true", help="Also run the official ST1 image ablation")
    args = parser.parse_args()
    run(args.root, args.out, args.task, args.phase, args.image_only)
