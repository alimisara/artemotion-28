"""Lightweight lexical and image controls for a CPU-only Development run."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler

from research.runtime import run_manifest, save_manifest, set_seed
from .evaluate import frames, save_evaluation, save_phase


def image_features(image_path):
    with Image.open(image_path) as image:
        pixels = np.asarray(image.convert("RGB").resize((64, 64)), dtype=np.float32) / 255
    lum = pixels.mean(axis=-1)
    result = []
    for ys in (slice(0, 32), slice(32, 64)):
        for xs in (slice(0, 32), slice(32, 64)):
            patch = pixels[ys, xs]
            result.extend(patch.mean(axis=(0, 1)))
            result.extend(patch.std(axis=(0, 1)))
    for axis in (0, 1):
        result.extend(np.quantile(np.abs(np.diff(lum, axis=axis)), [0.1, 0.5, 0.9]))
    for channel in range(3):
        hist = np.histogram(pixels[:, :, channel], bins=8, range=(0, 1))[0]
        result.extend(hist / hist.sum())
    return result


def run(root, directory, seed):
    from research.data import load_phase

    root, directory = Path(root), Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    set_seed(seed)
    train, real, decoy = frames(root, seed)
    phase = load_phase(root, "st1")
    image_names = set(train["image"]) | set(real["image"]) | set(phase["image"])
    images = {name: image_features(root / "images" / name) for name in sorted(image_names)}
    def visual(frame):
        return np.asarray([images[name] for name in frame["image"]])

    words = CountVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000)
    text = MultinomialNB(alpha=0.5, fit_prior=False)
    text.fit(words.fit_transform(train["caption"]), train["emotion"])
    unique = train[["image"]].drop_duplicates()
    scale = StandardScaler().fit(visual(unique))
    image = LogisticRegression(C=0.3, class_weight="balanced", max_iter=200)
    image.fit(scale.transform(visual(train)), train["emotion"])

    def predict(frame):
        text_scores = text.predict_log_proba(words.transform(frame["caption"]))
        image_scores = image.predict_log_proba(scale.transform(visual(frame)))
        # Match the modality class order explicitly before adding evidence.
        order = [list(image.classes_).index(label) for label in text.classes_]
        image_scores = image_scores[:, order]
        return (text.classes_[text_scores.argmax(axis=1)],
                text.classes_[(text_scores + 0.5 * image_scores).argmax(axis=1)],
                text.classes_[image_scores.argmax(axis=1)])

    predictions = {mode: (a, b) for mode, a, b in
                   zip(("text", "multimodal", "image"), predict(real), predict(decoy))}
    scores = save_evaluation(directory, real, decoy["image"], predictions)
    save_manifest(directory / "metrics.json", scores)
    save_phase(directory, root, "dev", lambda frame: predict(frame)[:2])
    manifest = run_manifest(root, seed=seed, inputs=(
        "annotations/artelingo28_train_val.csv", "phase_inputs/dev/st1_test.csv"))
    manifest["configuration"] = {"seed": seed, "text": "word count multinomial Naive Bayes",
                                 "visual": "RGB/spatial/edge descriptors plus logistic regression",
                                 "image_weight": 0.5, "train_rows": len(train)}
    save_manifest(directory / "manifest.json", manifest)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--root", default=".")
    arg.add_argument("--output", required=True)
    arg.add_argument("--seed", default=42, type=int)
    config = arg.parse_args()
    run(config.root, config.output, config.seed)
