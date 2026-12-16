"""Verify a local ST3 Development prediction archive against official keys and votes."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from research.data import KEYS, load_annotations, load_phase, sentiment_groups
from research.metrics import st3_scores
from research.submission import validate_zip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    phase = load_phase(args.repo_root, "st3", "dev")
    validate_zip(args.archive, "st3", phase)
    keys = KEYS["st3"]
    annotations = sentiment_groups(load_annotations(args.repo_root))
    gold = annotations.loc[annotations.split.eq("val"), keys + ["k", "n"]]
    with ZipFile(args.archive) as archive:
        predictions = pd.read_csv(archive.open("predictions.csv"), keep_default_na=False)
    aligned = predictions.merge(gold, on=keys, how="left", validate="one_to_one")
    if aligned[["k", "n"]].isna().any().any():
        raise ValueError("Missing Development gold counts")
    score = st3_scores(aligned)
    print(json.dumps({"rows": len(aligned), "paintings": aligned.painting.nunique(),
                      "contrast_paintings": len(score["by_painting"]),
                      "contrast": score["contrast"], "log_loss_bits": score["log_loss"]},
                     indent=2))


if __name__ == "__main__":
    main()
