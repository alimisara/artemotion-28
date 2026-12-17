"""Resolve local research inputs without bundling annotations, cached features or predictions."""

import argparse
import os
from pathlib import Path


def experiment_paths(description):
    default_repo = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--repo-root", type=Path, default=os.getenv("ST3_REPO_ROOT", default_repo),
                        help="checkout with official annotations/ and phase_inputs/")
    parser.add_argument("--features", type=Path, default=os.getenv("ST3_FEATURE_DIR", "st3_local_features"),
                        help="local folder containing the painting-keyed .npz banks")
    parser.add_argument("--out", type=Path, default=os.getenv("ST3_OUT_DIR", "st3_local_results"),
                        help="local folder for outputs and metrics; do not commit row-level results")
    parser.add_argument("--anchor", type=Path, default=os.getenv("ST3_ANCHOR_CSV"),
                        help="local archived or reproduced incumbent visual_logistic.csv")
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    anchor = args.anchor.resolve() if args.anchor else repo / "results/original-st3/visual_logistic.csv"
    if not anchor.is_file():
        parser.error(f"missing incumbent CSV: {anchor}; provide a local copy with --anchor")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    return args.features.resolve(), out, repo, anchor
