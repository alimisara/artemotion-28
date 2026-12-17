"""Recreate the December 16 ST1 lexical score inputs locally, without uploading."""
import argparse
from pathlib import Path

import numpy as np

from research.st1.tfidf_variants import Corpus, TextFeatures


def prepare(root, out):
    c = Corpus(root)
    model = TextFeatures(c)
    for folder in ("fast", "nb", "ensemble"):
        (out/folder).mkdir(parents=True, exist_ok=True)
    for k, (heldout, fit) in enumerate(zip(c.holdouts, c.fits)):
        scores, prior = model.fit(fit, heldout, ("sgd", "nb"))
        for folder, head in (("fast", "sgd"), ("nb", "nb")):
            np.savez_compressed(out/folder/f"fold{k}.npz", s0=scores[head], p0=prior)
        print(f"Prepared painting-disjoint Train fold {k}", flush=True)
    scores, prior = model.fit(np.arange(len(c.train)), None, ("sgd", "nb"))
    np.savez_compressed(out/"ensemble"/"final_scores.npz",
                        f1=scores["sgd"], f2=scores["nb"], pr=prior)
    print("Prepared full Train fit for Development inference", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True, help="private local cache directory")
    args = parser.parse_args()
    prepare(args.root, args.out)
