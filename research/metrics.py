"""Local Development metrics and documented Evaluation support filters."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score


def st1_scores(gold, min_captions=1):
    """Real rows with language, emotion and label. Return macro and language scores."""
    rows = []
    for language, group in gold.groupby("language"):
        y, pred = group["emotion"], group["label"]
        rows.append((language, len(group),
                     f1_score(y, pred, labels=y.unique(), average="macro", zero_division=0),
                     f1_score(y, pred, average="weighted", zero_division=0),
                     accuracy_score(y, pred)))
    by_language = pd.DataFrame(rows, columns=["language", "n", "macro_f1",
                                               "weighted_f1", "accuracy"])
    ranked = by_language["n"].ge(min_captions)
    return {"macro": by_language.loc[ranked, ["macro_f1", "weighted_f1", "accuracy"]]
            .mean().to_dict(), "by_language": by_language.assign(ranked=ranked)}


def st1_decoy_check(gold, real, decoy):
    """Aligned labels for known validation pairs."""
    gold, real, decoy = map(np.asarray, (gold, real, decoy))
    if gold.ndim != 1 or not len(gold) or gold.shape != real.shape or gold.shape != decoy.shape:
        raise ValueError("Provide three aligned nonempty one-dimensional arrays")
    a, b = real == gold, decoy == gold
    wins, losses = int(np.sum(a & ~b)), int(np.sum(b & ~a))
    p = binomtest(wins, wins + losses, alternative="greater").pvalue if wins + losses else 1.0
    return {"real_only": wins, "decoy_only": losses, "p_value": p,
            "agreement": float(np.mean(real == decoy))}


def vote_log_loss(k, n, q):
    """Return clipped base-2 loss per group, with equal weight per vote within group."""
    k, n, q = map(lambda x: np.asarray(x, dtype=float), (k, n, q))
    if (not all(np.isfinite(x).all() for x in (k, n, q))
            or np.any((n <= 0) | (k < 0) | (k > n))
            or np.any((q < 0) | (q > 1))):
        raise ValueError("Expected finite counts 0 <= k <= n, n > 0 and probabilities in [0, 1]")
    q = np.clip(q, .01, .99)
    return -(k * np.log2(q) + (n - k) * np.log2(1 - q)) / n


def st2_scores(rows, evaluation=False):
    """Aligned triples with k, n, p_positive and source_p_positive."""
    k, n, q = (rows[name].to_numpy(dtype=float) for name in ("k", "n", "p_positive"))
    loss = vote_log_loss(k, n, q)
    p = k / n
    source = rows["source_p_positive"].to_numpy(dtype=float)
    mid = (p + q) / 2

    def entropy(x):
        return -(x * np.log2(np.maximum(x, np.finfo(float).tiny))
                 + (1 - x) * np.log2(np.maximum(1 - x, np.finfo(float).tiny)))

    scored = rows.assign(log_loss=loss, jsd=entropy(mid) - (entropy(p) + entropy(q)) / 2)
    pairs = (scored.groupby(["target_language", "source_language"])
             .agg(log_loss=("log_loss", "mean"), jsd=("jsd", "mean"),
                  paintings=("painting", "nunique")))
    if evaluation:
        pairs = pairs.loc[pairs["paintings"].ge(3)]
    by_target = pairs.groupby(level=0).agg(log_loss=("log_loss", "mean"),
                                           jsd=("jsd", "mean"), sources=("paintings", "size"))
    ranked = by_target["sources"].ge(5 if evaluation else 1)
    # Secondary shift correlation is a pooled local diagnostic.
    return {"log_loss": by_target.loc[ranked, "log_loss"].mean(),
            "jsd": by_target.loc[ranked, "jsd"].mean(),
            "shift_correlation": _correlation(q - source, p - source),
            "by_target": by_target.assign(ranked=ranked)}


def _correlation(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def st3_scores(rows, min_languages=3, min_language_pairs=20):
    """Aligned painting/language rows with k, n and predicted p_positive."""
    loss = vote_log_loss(rows["k"], rows["n"], rows["p_positive"])
    scored = rows.assign(log_loss=loss, observed=rows["k"] / rows["n"])
    contrast = {}
    for painting, group in scored.groupby("painting"):
        if group["language"].nunique() >= min_languages and group["observed"].nunique() > 1:
            contrast[painting] = _correlation(group["observed"], group["p_positive"])
    by_painting = pd.Series(contrast, dtype=float, name="contrast")
    by_language = scored.groupby("language").agg(n=("log_loss", "size"),
                                                 log_loss=("log_loss", "mean"))
    return {"contrast": by_painting.mean(), "by_painting": by_painting,
            "log_loss": by_language.loc[by_language["n"].ge(min_language_pairs), "log_loss"].mean(),
            "by_language": by_language}
