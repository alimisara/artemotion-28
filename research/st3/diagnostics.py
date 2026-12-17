"""Development diagnostics for the multilingual ST3 task and Swahili."""
import numpy as np
import pandas as pd

from research.metrics import st3_scores, vote_log_loss


def development_diagnostics(rows):
    multilingual = st3_scores(rows)
    swahili = rows.loc[rows["language"].eq("Swahili")].copy()
    sv = {"n": len(swahili)}
    reliability = pd.DataFrame(columns=["bin", "n", "mean_prediction", "observed_rate"])
    if len(swahili):
        y = swahili["k"] / swahili["n"]
        q = swahili["p_positive"]
        reliability = (swahili.assign(observed=y, bin=pd.cut(q, np.linspace(0, 1, 6),
                                                            include_lowest=True))
                       .groupby("bin", as_index=False, observed=True)
                       .agg(n=("p_positive", "size"), mean_prediction=("p_positive", "mean"),
                            observed_rate=("observed", "mean")))
        sv.update(log_loss_bits=float(vote_log_loss(swahili["k"], swahili["n"], q).mean()),
                  brier_group=float(((q - y) ** 2).mean()),
                  brier_vote=float((y * (1 - q) ** 2 + (1 - y) * q ** 2).mean()),
                  mae=float((q - y).abs().mean()),
                  calibration_gap=float(q.mean() - y.mean()),
                  pearson_across_paintings=float(q.corr(y))
                  if q.nunique() > 1 and y.nunique() > 1 else None)
    return {
        "official_style_contrast": float(multilingual["contrast"]),
        "official_style_log_loss_bits": float(multilingual["log_loss"]),
        "swahili": sv,
    }, reliability


def plot_calibration(path, calibration):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.9))
    ax.plot([0, 1], [0, 1], ls="--", color="#777777", label="Perfect calibration")
    for label, frame in calibration.items():
        if len(frame):
            ax.plot(frame["mean_prediction"], frame["observed_rate"], marker="o", label=label)
            for _, row in frame.iterrows():
                ax.annotate(str(row["n"]), (row["mean_prediction"], row["observed_rate"]),
                            xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Mean predicted positive share", ylabel="Observed positive share",
           title="ST3 Swahili calibration on Development", xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
