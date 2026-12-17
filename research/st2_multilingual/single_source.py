"""Fit ST2 models with exactly one revealed source per prediction."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from research.data import KEYS, load_annotations, load_phase, painting_folds, sentiment_groups
from research.metrics import st2_scores
from research.st3.model import pixel_features
from research.submission import validate_zip, write_submission


KEY = KEYS["st2"]
SOURCE = "source_language"
TARGET = "target_language"
PROBABILITY = "source_p_positive"
MODELS = ("spline", "neural", "neural_pixels")


def ordered_pairs(groups):
    source = groups[["painting", "language", "p_positive"]].rename(
        columns={"language": SOURCE, "p_positive": PROBABILITY})
    target = groups[["painting", "language", "k", "n"]].rename(columns={"language": TARGET})
    pairs = source.merge(target, on="painting", validate="many_to_many")
    return pairs.loc[pairs[SOURCE].ne(pairs[TARGET])].reset_index(drop=True)


def pair_weights(rows):
    counts = rows.groupby([SOURCE, TARGET]).painting.transform("size").to_numpy()
    partners = rows.groupby(TARGET)[SOURCE].transform("nunique").to_numpy()
    # Temper the inverse-support weights so very small pairs cannot dominate fitting.
    weights = 1 / np.sqrt(np.maximum(counts, 15) * partners)
    return (weights / weights.mean()).astype("float32")


def design(rows, languages):
    source = languages.get_indexer(rows[SOURCE])
    target = languages.get_indexer(rows[TARGET])
    if (source < 0).any() or (target < 0).any():
        raise ValueError("Unexpected language")
    p = rows[PROBABILITY].to_numpy()
    basis = np.column_stack([
        np.ones(len(p)), p - .5,
        np.maximum(p - .2, 0), np.maximum(p - .5, 0), np.maximum(p - .8, 0),
    ])
    count = len(languages)

    def interactions(ids, width, values):
        columns = (ids[:, None] * values.shape[1] + np.arange(values.shape[1])).ravel()
        index = np.repeat(np.arange(len(ids)), values.shape[1])
        return sparse.csr_matrix((values.ravel(), (index, columns)),
                                 shape=(len(ids), width * values.shape[1]))

    return sparse.hstack([
        sparse.csr_matrix(basis),
        interactions(source, count, basis),
        interactions(target, count, basis),
        interactions(source * count + target, count**2, .35 * basis[:, :2]),
    ], format="csr")


def spline(train, inference, languages, weights):
    x = design(train, languages)
    p = (train.k / train.n).to_numpy()
    model = LogisticRegression(C=.13, max_iter=180)
    model.fit(sparse.vstack([x, x], format="csr"), np.repeat([1, 0], x.shape[0]),
              sample_weight=np.concatenate([weights * p, weights * (1 - p)]))
    return model.predict_proba(design(inference, languages))[:, 1]


class SingleSourceNet(nn.Module):
    def __init__(self, vocabulary_size, visual_size):
        super().__init__()
        self.source = nn.Embedding(vocabulary_size, 10)
        self.target = nn.Embedding(vocabulary_size, 10)
        self.visual = nn.Sequential(nn.Linear(visual_size, 24), nn.GELU(), nn.Dropout(.28)) if visual_size else None
        self.output = nn.Sequential(
            nn.Linear(22 + (24 if visual_size else 0), 60), nn.LayerNorm(60),
            nn.GELU(), nn.Dropout(.18), nn.Linear(60, 32), nn.GELU(),
            nn.Dropout(.15), nn.Linear(32, 1),
        )

    def forward(self, source, target, p, visual):
        x = [self.source(source), self.target(target), 2 * p - 1, (2 * p - 1).square()]
        if self.visual is not None:
            x.append(self.visual(visual))
        return self.output(torch.cat(x, dim=1)).squeeze(1)


def neural(train, inference, languages, weights, visual, device, epochs):
    if visual is not None:
        scaler = StandardScaler().fit(visual.loc[train.painting.unique()].to_numpy())

    def encode(rows):
        u = torch.tensor(languages.get_indexer(rows[SOURCE]), device=device)
        v = torch.tensor(languages.get_indexer(rows[TARGET]), device=device)
        p = torch.tensor(rows[PROBABILITY].to_numpy(dtype="float32")[:, None], device=device)
        image = (np.zeros((len(rows), 0), dtype="float32") if visual is None
                 else scaler.transform(visual.loc[rows.painting].to_numpy()).clip(-6, 6))
        return u, v, p, torch.tensor(image, dtype=torch.float32, device=device)

    x = encode(train)
    test = encode(inference)
    y = torch.tensor((train.k / train.n).to_numpy(dtype="float32"), device=device)
    w = torch.tensor(weights, device=device)
    results = []
    for seed in (42, 87):
        torch.manual_seed(seed)
        net = SingleSourceNet(len(languages), x[-1].shape[1]).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=.0025, weight_decay=.025)
        for _ in range(epochs):
            net.train()
            for indices in torch.randperm(len(train), device=device).split(2048):
                logits = net(*(a[indices] for a in x))
                loss = (F.binary_cross_entropy_with_logits(logits, y[indices], reduction="none")
                        * w[indices]).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        net.eval()
        with torch.inference_mode():
            batches = [net(*part).sigmoid().cpu().numpy() for part in
                       zip(*(value.split(4096) for value in test), strict=True)]
            results.append(np.concatenate(batches))
    return np.mean(results, axis=0)


def fit_predict(train, inference, languages, visual, device, epochs):
    weights = pair_weights(train)
    return inference.assign(
        spline=spline(train, inference, languages, weights),
        neural=neural(train, inference, languages, weights, None, device, epochs),
        neural_pixels=neural(train, inference, languages, weights, visual, device, epochs),
    )


def score(rows, models):
    return {model: st2_scores(rows.assign(p_positive=rows[model]))["log_loss"]
            for model in models}


def run(root, out, device, epochs):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    raw = load_annotations(root)
    groups = sentiment_groups(raw)
    train = groups.loc[groups.split.eq("train")]
    phase = load_phase(root, "st2")
    if set(train.painting).intersection(phase.painting):
        raise ValueError("Train and Development paintings overlap")
    names = raw[["painting", "image_name"]].drop_duplicates().set_index("painting", verify_integrity=True)
    names = names.loc[pd.Index(train.painting.unique()).union(phase.painting.unique())]
    image = pixel_features(root / "images", names.image_name)
    visual = pd.DataFrame(np.stack([image[name] for name in names.image_name]), index=names.index)
    languages = pd.Index(sorted(set(train.language) | set(phase[SOURCE]) | set(phase[TARGET])))
    pairs = ordered_pairs(train)
    cv = []
    for fold, held in painting_folds(train, n_splits=3).groupby("fold"):
        testing = pairs.painting.isin(held.painting)
        scored = fit_predict(pairs.loc[~testing], pairs.loc[testing], languages, visual, device, epochs)
        record = score(scored, MODELS)
        cv.append(record)
        print(f"Train fold {fold} {record}", flush=True)
    ranking = pd.DataFrame(cv).mean().sort_values()
    ranking.to_csv(out / "train_cv.csv")
    selected = ranking.index[0]

    predictions = fit_predict(pairs, phase, languages, visual, device, epochs)
    gold = groups.loc[groups.split.eq("val"), ["painting", "language", "k", "n"]].rename(
        columns={"language": TARGET})
    scored = predictions.merge(gold, on=["painting", TARGET], validate="many_to_one")
    if len(scored) != len(phase):
        raise ValueError("Development targets are missing official vote counts")
    incumbent = root / "results/st2-openclip/st2_dev_submission.zip"
    validate_zip(incumbent, "st2", phase)
    previous = pd.read_csv(incumbent).rename(columns={"p_positive": "previous_multisource"})
    scored = scored.merge(previous, on=KEY, validate="one_to_one")
    measures = pd.Series(score(scored, (*MODELS, "previous_multisource"))).sort_values()
    measures.to_csv(out / "val.csv")
    print(measures.to_string(), flush=True)
    print(f"Train CV selected {selected}", flush=True)
    for label, model in (("cv", selected), ("best_val", measures.drop("previous_multisource").index[0])):
        output = predictions[KEY].assign(p_positive=predictions[model])
        path = write_submission(out / f"st2_single_source_{label}.zip", "st2", phase, {"predictions.csv": output})
        validate_zip(path, "st2", phase)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()
    run(args.root, args.out, args.device, args.epochs)
