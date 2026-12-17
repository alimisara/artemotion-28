"""Train and evaluate ST3 heads on frozen image features."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

from research.data import KEYS, load_annotations, load_phase, sentiment_groups
from research.runtime import run_manifest, save_manifest, set_seed
from research.submission import validate_zip, write_submission
from research.st3.diagnostics import development_diagnostics, plot_calibration
from research.st3.model import (TARGET_LANGUAGE, fit_logistic, fit_residual, language_matrix,
                                pixel_features)

ORGANIZER_REFERENCE = {"official_style_contrast": .448, "official_style_log_loss_bits": .750}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("research/artifacts/vision"))
    parser.add_argument("--encoder", choices=("pixels", "clip", "siglip2"), default="siglip2")
    parser.add_argument("--phase", choices=("dev", "test"), default="dev")
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--extract-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=.2)
    parser.add_argument("--lr", type=float, default=.002)
    parser.add_argument("--weight-decay", type=float, default=.01)
    parser.add_argument("--swahili-weight", type=float, default=1.0)
    parser.add_argument("--cpu-threads", type=int, default=2)
    return parser.parse_args()


def _encode_images(args, names):
    if args.encoder == "pixels":
        return pixel_features(args.root / "images", names), "RGB hand-designed descriptors"
    if args.encoder == "clip":
        from research.clip import CLIP_ID, CLIP_REVISION, clip_features

        model = clip_features(args.root / "images", names, args.cache_dir,
                              batch_size=args.extract_batch_size, device=args.device)
        return model, f"{CLIP_ID}@{CLIP_REVISION}"

    from research.siglip import SIGLIP_ID, SIGLIP_REVISION, siglip_features

    return (siglip_features(args.root / "images", names, args.cache_dir,
                            batch_size=args.extract_batch_size, device=args.device),
            f"{SIGLIP_ID}@{SIGLIP_REVISION}")


def run(args):
    if min(args.epochs, args.batch_size, args.extract_batch_size, args.width, args.cpu_threads) < 1:
        raise ValueError("Epochs, batch sizes, width and CPU thread count must be positive")
    if not np.isfinite(args.swahili_weight) or args.swahili_weight <= 0:
        raise ValueError("Swahili weight must be finite and positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a GPU runtime or set --device cpu.")
    started = perf_counter()
    torch.set_num_threads(args.cpu_threads)
    set_seed(args.seed, torch_deterministic=True)
    args.out.mkdir(parents=True, exist_ok=True)

    annotations = load_annotations(args.root)
    groups = sentiment_groups(annotations)
    train = groups.loc[groups["split"].eq("train")].copy()
    phase = load_phase(args.root, "st3", args.phase)
    if set(train["painting"]) & set(phase["painting"]):
        raise ValueError("Training and phase paintings overlap")
    train_images = (annotations.loc[annotations["split"].eq("train")]
                    .drop_duplicates("painting").set_index("painting")["image_name"])
    train["image"] = train["painting"].map(train_images)

    pooled = train.groupby("language")[["k", "n"]].sum().sort_index()
    vocabulary = {language: idx for idx, language in enumerate(pooled.index)}
    fallback = len(vocabulary)
    priors = np.r_[pooled["k"] / pooled["n"], pooled["k"].sum() / pooled["n"].sum()]
    priors = np.clip(priors, .01, .99)
    train_language = train["language"].map(vocabulary).to_numpy(dtype=np.int64, copy=True)
    phase_language = phase["language"].map(vocabulary).fillna(fallback).to_numpy(dtype=np.int64, copy=True)
    estimates = {"language_prior": priors[phase_language]}

    embedding, encoder = _encode_images(args, set(train["image"]) | set(phase["image"]))
    train_features = np.stack([embedding[name] for name in train["image"]])
    phase_features = np.stack([embedding[name] for name in phase["image"]])
    k, n = train["k"].to_numpy(np.float32, copy=True), train["n"].to_numpy(np.float32, copy=True)
    logistic = fit_logistic(train_features, train_language, k, n, fallback, args.seed)
    estimates["visual_logistic"] = logistic.predict_proba(
        language_matrix(phase_features, phase_language, fallback))[:, 1]
    joblib.dump({"model": logistic, "language_index": vocabulary}, args.out / "logistic.joblib")

    if args.encoder != "clip":
        scaler = StandardScaler().fit(np.stack([embedding[name] for name in train["image"].unique()]))
        train_features = scaler.transform(train_features)
        phase_features = scaler.transform(phase_features)
        head = fit_residual(train_features, train_language, k, n, priors, device=args.device,
                            seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                            width=args.width, dropout=args.dropout, lr=args.lr,
                            weight_decay=args.weight_decay, swahili_index=vocabulary[TARGET_LANGUAGE],
                            swahili_weight=args.swahili_weight)
        with torch.inference_mode():
            estimates["visual_residual"] = head(
                torch.tensor(phase_features, device=args.device),
                torch.tensor(phase_language, device=args.device)).sigmoid().cpu().numpy()
        torch.save({"state_dict": {key: value.cpu() for key, value in head.state_dict().items()},
                    "language_index": vocabulary, "training_priors": priors.tolist(),
                    "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                    "width": args.width, "dropout": args.dropout},
                   args.out / "residual.pt")

    report = {"encoder": encoder, "phase": args.phase, "rows": len(phase),
              "training": {"paintings": train["painting"].nunique(), "groups": len(train),
                           "swahili_groups": int(train["language"].eq(TARGET_LANGUAGE).sum())},
              "organizer_reported_clip_dev": ORGANIZER_REFERENCE, "models": {}}
    calibration = {}
    for name, scores in estimates.items():
        predictions = phase[KEYS["st3"]].assign(p_positive=scores)
        predictions.to_csv(args.out / f"{name}.csv", index=False)
        archive = write_submission(args.out / f"{name}.zip", "st3", phase,
                                   {"predictions.csv": predictions})
        validate_zip(archive, "st3", phase)
        if args.phase == "dev":
            gold = groups.loc[groups["split"].eq("val"), KEYS["st3"] + ["k", "n"]]
            joined = predictions.merge(gold, how="left", on=KEYS["st3"], validate="one_to_one")
            if joined[["k", "n"]].isna().any().any():
                raise ValueError("Missing Development gold counts")
            report["models"][name], calibration[name] = development_diagnostics(joined)
            calibration[name].to_csv(args.out / f"{name}_swahili_calibration.csv", index=False)
    if calibration:
        plot_calibration(args.out / "swahili_calibration.png", calibration)
        pd.json_normalize([dict(model=name, **metrics) for name, metrics in report["models"].items()]
                          ).to_csv(args.out / "comparison.csv", index=False)

    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    manifest = run_manifest(args.root, seed=args.seed, inputs=[
        "annotations/artelingo28_train_val.csv", f"phase_inputs/{args.phase}/st3_test.csv"])
    manifest.update(config=config, encoder=encoder,
                    hardware=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
                    elapsed_seconds=round(perf_counter() - started, 2))
    save_manifest(args.out / "manifest.json", manifest)
    save_manifest(args.out / "metrics.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(parse_args())
