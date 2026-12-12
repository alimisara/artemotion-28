"""Resume an ST2 frozen-encoder search, persisting completed folds and validated ZIPs."""
import argparse
from contextlib import contextmanager
import fcntl
from hashlib import file_digest, sha256
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy.special import expit, logit
import torch

from research.data import KEYS, load_annotations, load_phase, painting_folds, sentiment_groups
from research.metrics import st2_scores
from research.st2.model import from_phase, simulate
from research.st2_multilingual.frozen_head import embedding, fit_predict
from research.submission import validate_zip, write_submission


KEYS_ST2 = KEYS["st2"]
REFERENCE = Path("results/st2-visual-ablation/st2_dev_submission.zip")
OPENCLIP = Path("results/st2-visual-ablation/openclip_embeddings.npz")


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


@contextmanager
def atomic_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, obj):
    with atomic_output(path) as temp:
        temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def trained_rows(path, fit, full, reveal, langs, encoders, styles, device, spec):
    if path.exists():
        return pd.read_csv(path, float_precision="round_trip")
    rows, _ = fit_predict(fit, full, reveal, langs, encoders, styles, device, spec)
    with atomic_output(path) as temp:
        rows.to_csv(temp, index=False)
    return rows


def loss(rows, column):
    return float(st2_scores(rows.assign(p_positive=rows[column]))["log_loss"])


def verified_output(path, phase, scored, column, expected):
    frame = scored[KEYS_ST2].assign(p_positive=scored[column])
    with atomic_output(path) as temp:
        write_submission(temp, "st2", phase, {"predictions.csv": frame})
        validate_zip(temp, "st2", phase)
        reopened = pd.read_csv(temp, compression="zip", float_precision="round_trip")
        actual = scored.drop(columns=["p_positive"], errors="ignore").merge(
            reopened, on=KEYS_ST2, validate="one_to_one")
        if abs(loss(actual, "p_positive") - expected) > 1e-9:
            raise ValueError("ZIP score differs from the verified prediction score")


def experiments(smoke_test=False):
    arms = [
        (("openclip",), True), (("siglip2",), True), (("openclip", "siglip2"), True),
        (("openclip",), False), (("siglip2",), False), (("openclip", "siglip2"), False),
    ]
    control = dict(encoders=[], metadata=False, dimensions=24, seed=83,
                   lr=.0023, weight_decay=.025, epochs=[12, 28, 48])
    if smoke_test:
        yield {**control, "epochs": [1], "encoders": ["openclip", "siglip2"], "dimensions": 6}
        return
    yield control
    for seed, dimensions, schedule in [(83, 24, [12, 28, 48]), (419, 48, [12, 28, 48]),
                                       (617, 72, [10, 20, 36]), (107, 96, [8, 16, 28])]:
        for (encoders, meta), decay in product(arms, [.025, .08]):
            yield dict(encoders=list(encoders), metadata=meta, dimensions=dimensions, seed=seed,
                       epochs=schedule, lr=.0023 if dimensions<=48 else .0016, weight_decay=decay)


def run(root, siglip, output, target, limit, device, smoke_test):
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select a GPU runtime before starting the search.")
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    siglip = siglip.resolve()
    inputs = [siglip, root / OPENCLIP, root / REFERENCE,
              root / "annotations/artelingo28_train_val.csv",
              root / "phase_inputs/dev/st2_test.csv",
              root / "research/st2_multilingual/frozen_head.py", Path(__file__)]
    manifest = {"target": target, "device": device, "smoke_test": smoke_test,
                "inputs_sha256": {p.name: digest(p) for p in inputs}}
    manifest_path = output / "inputs.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Input or configuration changed. Select a new output directory.")
    else:
        save_json(manifest_path, manifest)

    phase = load_phase(root, "st2")
    raw = load_annotations(root)
    groups = sentiment_groups(raw)
    train = groups.loc[groups.split.eq("train")]
    folds = painting_folds(train, n_splits=3)
    encoders = {"openclip": embedding(root / OPENCLIP), "siglip2": embedding(siglip)}
    eligible_train = pd.Index(train.painting.unique())
    common = eligible_train.intersection(encoders["openclip"].index).intersection(encoders["siglip2"].index)
    for name, vectors in encoders.items():
        missing = pd.Index(phase.painting.unique()).difference(vectors.index)
        if not missing.empty:
            raise ValueError(f"{name}: {len(missing)} scored Val paintings missing")
    if len(common) < .9 * len(eligible_train):
        raise ValueError("Too few training paintings are shared by both visual caches")
    # Use identical painting assignments and training support for every visual arm.
    train = train.loc[train.painting.isin(common)]
    full = sentiment_groups(raw.loc[raw.split.eq("train")], min_votes=1)
    styles = raw[["painting", "art_style"]].drop_duplicates("painting").set_index("painting").art_style
    langs = pd.Index(sorted(set(train.language) | set(phase.source_language) | set(phase.target_language)))
    gold = groups.loc[groups.split.eq("val"), ["painting", "language", "k", "n"]].rename(
        columns={"language": "target_language"})
    evaluation = phase.merge(gold, on=["painting", "target_language"], validate="many_to_one")
    if len(evaluation) != len(phase):
        raise ValueError("Missing Val target vote counts")
    archive = root / REFERENCE
    validate_zip(archive, "st2", phase)
    reference = pd.read_csv(archive).rename(columns={"p_positive": "reference"})
    scored_ref = evaluation.merge(reference, on=KEYS_ST2, validate="one_to_one")
    reference_loss = loss(scored_ref, "reference")
    print(f"{len(common)}/{len(eligible_train)} Train paintings and "
          f"{phase.painting.nunique()} Val paintings, {len(phase)} rows", flush=True)
    status_path = output / "status.json"
    report = (json.loads(status_path.read_text()) if status_path.exists()
              else {"reference_bits": reference_loss, "best_bits": reference_loss,
                    "best_method": "reference", "target_bits": target, "trials_completed": 0})
    if report["best_bits"] <= target:
        print("Target already reached on Val", flush=True)
        return
    if report["best_method"] == "reference":
        verified_output(output / "best_submission.zip", phase, scored_ref, "reference", reference_loss)
    report["state"] = "running"
    save_json(status_path, report)
    completed = 0
    dev = from_phase(phase)
    for i, spec in enumerate(experiments(smoke_test), start=1):
        folder = output / f"trial-{i:03d}"
        result_path = folder / "metrics.json"
        if result_path.exists():
            metrics = json.loads(result_path.read_text())
        else:
            if completed >= limit:
                break
            scores = []
            for fold, held in folds.groupby("fold"):
                hide = train.painting.isin(held.painting)
                validation = simulate(train.loc[hide], 4, 372)
                rows = trained_rows(folder / f"cv-fold-{fold}.csv", train.loc[~hide], full,
                                    validation, langs, encoders, styles, device, spec)
                scores.append({epoch: loss(rows, f"epoch_{epoch}") for epoch in spec["epochs"]})
                print(f"Trial {i} fold {fold + 1} {scores[-1]}", flush=True)
            ranking = pd.DataFrame(scores).mean()
            selected = int(ranking.idxmin())
            rows = trained_rows(folder / "val_predictions.csv", train, full, dev,
                                langs, encoders, styles, device, {**spec, "epochs": [selected]})
            fit = scored_ref.merge(rows[KEYS_ST2 + [f"epoch_{selected}"]], on=KEYS_ST2,
                                   validate="one_to_one").rename(columns={f"epoch_{selected}": "new"})
            if len(fit) != len(phase):
                raise ValueError("Incomplete predictions on official Val rows")
            old, new = (fit[c].to_numpy().clip(.01, .99) for c in ("reference", "new"))
            modes = ["new"]
            for amount in (.15, .35, .5):
                prob, odds = f"prob_{amount}", f"odds_{amount}"
                fit[prob] = (1 - amount) * old + amount * new
                fit[odds] = expit((1 - amount) * logit(old) + amount * logit(new))
                modes.extend([prob, odds])
            val_scores = {mode: loss(fit, mode) for mode in modes}
            winner = min(val_scores, key=val_scores.get)
            verified_output(folder / "submission.zip", phase, fit, winner, val_scores[winner])
            metrics = {"spec": spec, "train_cv_bits": ranking.to_dict(), "selected_epoch": selected,
                       "val_bits": val_scores, "best_method": winner, "best_bits": val_scores[winner]}
            save_json(result_path, metrics)
            completed += 1
        if metrics["best_bits"] < report["best_bits"]:
            data = (folder / "submission.zip").read_bytes()
            with atomic_output(output / "best_submission.zip") as temp:
                temp.write_bytes(data)
            report.update(best_bits=metrics["best_bits"], best_method=metrics["best_method"], best_trial=i)
        report.update(trials_completed=max(i, report["trials_completed"]),
                      state="target_reached" if report["best_bits"] <= target else "running")
        save_json(status_path, report)
        print(f"Trial {i} best Val {metrics['best_bits']:.6f} | run best {report['best_bits']:.6f}", flush=True)
        if report["state"] == "target_reached":
            return
    else:
        report["state"] = "grid_exhausted"
        save_json(status_path, report)
        print("Search grid exhausted. Target not reached.", flush=True)
        return
    report["state"] = "paused"
    save_json(status_path, report)
    print("Batch finished. Re-run the launcher to resume unfinished trials.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--siglip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--target", type=float, default=.67)
    parser.add_argument("--limit", type=int, default=49, help="Maximum new trials in this session")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if not 0 < args.target < 1 or args.limit < 1:
        parser.error("Expected a target in (0, 1) and a positive trial limit")
    output = args.out.resolve()
    lock_name = sha256(str(output).encode()).hexdigest()[:16]
    with Path(f"/tmp/st2-search-{lock_name}.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("A job already holds this output directory on this runtime")
        run(args.root.resolve(), args.siglip, output, args.target, args.limit, args.device, args.smoke_test)


if __name__ == "__main__":
    main()
