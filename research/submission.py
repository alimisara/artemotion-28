"""Validate official prediction schemas, coverage and archive layout."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from .data import EMOTIONS, KEYS


def schemas(task):
    if task == "st1":
        return {name: ["id", "label"] for name in
                ("predictions_text.csv", "predictions_multimodal.csv")}
    return {"predictions.csv": KEYS[task] + ["p_positive"]}


def validate_submission(task, phase, predictions):
    """Validate a mapping from top-level CSV names to pandas frames."""
    expected = schemas(task)
    if set(predictions) != set(expected):
        raise ValueError(f"Expected CSV files {list(expected)}")
    keys = KEYS[task]
    if phase[keys].isna().any().any() or phase.duplicated(keys).any():
        raise ValueError("Phase input has missing or duplicate keys")
    phase_keys = pd.MultiIndex.from_frame(phase[keys])
    for name, columns in expected.items():
        frame = predictions[name]
        if list(frame.columns) != columns or frame.isna().any().any():
            raise ValueError(f"{name} must have columns {columns} and no missing values")
        actual = pd.MultiIndex.from_frame(frame[keys])
        if actual.has_duplicates or len(actual) != len(phase_keys) or not actual.isin(phase_keys).all():
            raise ValueError(f"{name} must cover every phase key exactly once")
        if task == "st1":
            if not frame["label"].isin(EMOTIONS).all():
                raise ValueError(f"{name} contains invalid emotion labels")
        else:
            q = pd.to_numeric(frame["p_positive"], errors="raise")
            if not np.isfinite(q).all() or not q.between(0, 1).all():
                raise ValueError(f"{name} probabilities must be finite and in [0, 1]")


def write_submission(path, task, phase, predictions):
    validate_submission(task, phase, predictions)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name, frame in predictions.items():
            archive.writestr(name, frame.to_csv(index=False))
    return path


def validate_zip(path, task, phase):
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(schemas(task)):
            raise ValueError("Unexpected or duplicate ZIP members")
        frames = {name: pd.read_csv(archive.open(name), keep_default_na=False)
                  for name in names}
    validate_submission(task, phase, frames)
