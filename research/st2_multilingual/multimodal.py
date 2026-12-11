"""Extract portable visual features and compare matched ST2 CatBoost runs on Val."""

import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from research.data import KEYS, load_annotations, load_phase, sentiment_groups
from research.metrics import st2_scores
from research.siglip import SIGLIP_ID, SIGLIP_REVISION, siglip_features
from research.st2.model import TARGET, catboost_matrix, features, from_phase, priors, simulate
from research.st2_multilingual.evaluation import bootstrap_metrics, verified_archive
from research.st3.model import pixel_features

SEED = 42
CATBOOST_SETTINGS = dict(loss_function="CrossEntropy", iterations=120, depth=4,
                         learning_rate=.05, random_seed=SEED, thread_count=2,
                         verbose=False, allow_writing_files=False)


def prepare(root):
    raw = load_annotations(root)
    groups = sentiment_groups(raw)
    train = groups.query("split == 'train'")
    phase = load_phase(root, "st2")
    if not set(train.painting).isdisjoint(phase.painting):
        raise ValueError("Train and Val paintings overlap")
    prior, pooled = priors(train)
    fitting = features(simulate(train, n_masks=3, seed=SEED), prior, pooled)
    inference = features(from_phase(phase), prior, pooled)
    names = raw[["painting", "image_name"]].drop_duplicates().set_index("painting", verify_integrity=True)
    index = names.loc[pd.Index(fitting.painting.unique()).union(inference.painting.unique())].copy()
    index["split"] = np.where(index.index.isin(phase.painting), "val", "train")
    return fitting, inference, index, groups


def load_or_extract(path, cache, image_root, index, encoder, device, batch_size):
    labels = index.index.to_numpy(dtype=str)
    names = index.image_name.to_numpy(dtype=str)
    model, revision = ((SIGLIP_ID, SIGLIP_REVISION) if encoder == "siglip2"
                       else ("st3_rgb_composition_v1", "local"))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        with np.load(path, allow_pickle=False) as existing:
            if (existing["model"].item() != model or existing["revision"].item() != revision
                    or not np.array_equal(existing["paintings"], labels)
                    or not np.array_equal(existing["images"], names)):
                raise ValueError(f"{path} does not match the model and image index for this run")
            matrix = existing["features"]
        print(f"Using {path}", flush=True)
    else:
        if encoder == "siglip2":
            visual = siglip_features(image_root, names, cache, batch_size=batch_size, device=device)
        else:
            visual = pixel_features(image_root, names)
        matrix = np.stack([visual[name] for name in names]).astype(np.float32, copy=False)
        if matrix.ndim != 2 or matrix.shape[0] != len(index) or not np.isfinite(matrix).all():
            raise ValueError("Invalid image feature matrix")
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                np.savez_compressed(stream, paintings=labels, images=names, features=matrix,
                                    model=model, revision=revision)
                stream.close()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
    if matrix.ndim != 2 or matrix.shape[0] != len(index) or not np.isfinite(matrix).all():
        raise ValueError("Invalid image feature matrix")
    index.to_csv(path.with_suffix(".images.csv"))
    return pd.DataFrame(matrix, index=labels,
                        columns=[f"visual_{i}" for i in range(matrix.shape[1])])


def compare(root, out, fitting, inference, groups, visual):
    out.mkdir(parents=True, exist_ok=True)
    phase, archive = verified_archive(root, root / "results/original-st2", groups)
    keys = KEYS["st2"]
    scored = phase.merge(archive[keys + ["k", "n"]], on=keys, validate="one_to_one")
    records = []
    for label in ("votes_only", "votes_and_images"):
        train_x, val_x = (catboost_matrix(rows).reset_index(drop=True) for rows in (fitting, inference))
        if label == "votes_and_images":
            train_x = pd.concat([train_x, visual.loc[fitting.painting].reset_index(drop=True)], axis=1)
            val_x = pd.concat([val_x, visual.loc[inference.painting].reset_index(drop=True)], axis=1)
        model = CatBoostClassifier(**CATBOOST_SETTINGS)
        model.fit(train_x, fitting.k / fitting.n, sample_weight=fitting.n,
                  cat_features=["target_language"])
        estimates = inference[TARGET].drop(columns="mask").assign(
            **{label: model.predict_proba(val_x)[:, 1]})
        scored = scored.merge(estimates, on=["painting", "target_language"], validate="many_to_one")
        if len(scored) != len(phase):
            raise ValueError(f"{label} does not cover all Val triples")
        result = st2_scores(scored.assign(p_positive=scored[label]))
        result["by_target"].to_csv(out / f"{label}_by_target.csv")
        model.save_model(str(out / f"{label}.cbm"))
        records.append(dict(model=label, feature_count=train_x.shape[1], global_bits=result["log_loss"],
                            swahili_bits=result["by_target"].loc["Swahili", "log_loss"]))
        print(records[-1], flush=True)

    results = pd.DataFrame(records)
    results.to_csv(out / "metrics.csv", index=False)
    scored.to_csv(out / "paired_predictions.csv", index=False)
    scaffold = scored.merge(archive[keys + ["official_blend", "shrinkage_0.5", "shrinkage_2", "shrinkage_5"]],
                            on=keys, validate="one_to_one")
    boot = bootstrap_metrics(scaffold.assign(catboost=scored.votes_and_images, binomial=scored.votes_only),
                             repetitions=2000, seed=SEED)
    paired = boot.query("candidate == 'catboost' and reference == 'binomial'").assign(
        candidate="votes_and_images", reference="votes_only")
    paired.to_csv(out / "paired_bootstrap.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True, help="Read or create this NPZ archive")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--encoder", choices=["siglip2", "pixels"], default="siglip2")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    fitting, inference, index, groups = prepare(args.root)
    visual = load_or_extract(args.features, args.cache, args.root / "images", index,
                             args.encoder, args.device, args.batch_size)
    print(f"Visual features: {visual.shape[0]} images × {visual.shape[1]} values", flush=True)
    if not args.extract_only:
        compare(args.root, args.out, fitting, inference, groups, visual)
        (args.out / "manifest.json").write_text(json.dumps({
            "encoder": args.encoder, "features": str(args.features),
            "catboost_version": version("catboost"), "catboost_settings": CATBOOST_SETTINGS,
            "phase": "dev", "train_target_rows": len(fitting),
            "visual_features": visual.shape[1], "bootstrap_replicates": 2000,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
