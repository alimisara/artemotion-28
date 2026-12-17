"""Read official files and derive task targets without altering source data."""
from pathlib import Path

import pandas as pd

POSITIVE = frozenset(("amusement", "awe", "contentment", "excitement"))
NEGATIVE = frozenset(("anger", "disgust", "fear", "sadness"))
EMOTIONS = POSITIVE | NEGATIVE
KEYS = {
    "st1": ["id"],
    "st2": ["painting", "source_language", "target_language"],
    "st3": ["painting", "language"],
}
INPUT_COLUMNS = {
    "st1": KEYS["st1"] + ["language", "image", "caption"],
    "st2": KEYS["st2"] + ["source_p_positive"],
    "st3": KEYS["st3"] + ["image"],
}


def load_annotations(root):
    frame = pd.read_csv(Path(root) / "annotations/artelingo28_train_val.csv",
                        keep_default_na=False)
    if set(frame["split"]) != {"train", "val"}:
        raise ValueError("Expected the official train and val splits")
    if frame.groupby("painting")["split"].nunique().gt(1).any():
        raise ValueError("A painting spans the official splits")
    return frame


def load_phase(root, task, phase="dev"):
    if task not in INPUT_COLUMNS or phase not in {"dev", "test"}:
        raise ValueError("Expected task st1/st2/st3 and phase dev/test")
    frame = pd.read_csv(Path(root) / "phase_inputs" / phase / f"{task}_test.csv",
                        keep_default_na=False)
    if not set(INPUT_COLUMNS[task]).issubset(frame):
        raise ValueError("Missing required phase input columns")
    if frame.duplicated(KEYS[task]).any():
        raise ValueError("Duplicate phase keys")
    return frame


def emotion_rows(annotations):
    """Keep the eight scored emotions and preserve caption text and row order."""
    rows = annotations.loc[annotations["emotion"].isin(EMOTIONS)].copy()
    rows["positive"] = rows["emotion"].isin(POSITIVE).astype(int)
    return rows


def sentiment_groups(annotations, min_votes=5):
    """Count binary-mappable votes after filtering the catch-all labels."""
    if min_votes < 1:
        raise ValueError("min_votes must be positive")
    groups = (emotion_rows(annotations)
              .groupby(["split", "painting", "language"], as_index=False)
              .agg(k=("positive", "sum"), n=("positive", "size")))
    groups = groups.loc[groups["n"].ge(min_votes)].copy()
    groups["p_positive"] = groups["k"] / groups["n"]
    return groups.reset_index(drop=True)


def painting_folds(frame, n_splits=5, seed=42):
    """Return painting-to-fold assignments for official training rows only."""
    if set(frame["split"]) != {"train"}:
        raise ValueError("Build internal folds from the official train split")
    paintings = (frame[["painting"]].drop_duplicates().sort_values("painting")
                 .sample(frac=1, random_state=seed).reset_index(drop=True))
    # Round-robin on the seeded painting order keeps group counts balanced.
    if not 2 <= n_splits <= len(paintings):
        raise ValueError("Expected between two folds and one fold per painting")
    return paintings.assign(fold=paintings.index % n_splits).sort_values("painting")
