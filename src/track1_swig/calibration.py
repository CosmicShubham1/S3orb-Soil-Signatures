"""Track 1 calibration of the texture classifiers, from SAVED probabilities only (no retraining).

Inputs : results/track1_swig/predictions_{lgbm,cnn}_{cv,test}.parquet, task == "class" (proba_json = the
         10-class probability vector each model produced; pooled out-of-fold for CV, single run for test).
Metrics (per split x group x model x feature set):
  - accuracy           share of curves whose top-probability class is the true class
  - mean_confidence    mean of the top probability
  - ECE (10 bins)      top-label expected calibration error: curves binned by top probability into 10
                       equal-width bins on [0, 1] (last bin closed); ECE = sum_b (n_b / n) * |acc_b - conf_b|
  - Brier score        multiclass: mean over curves of sum over the 10 classes of (p_k - 1[k = true])^2
                       (0 = perfect; a model always giving probability 1 to a wrong class scores 2)
  ECE is biased upwards in small samples (1-D test 170 curves, 3-D test 132), so it is reported with n.
Outputs: results/track1_swig/calibration.csv, calibration_bins.csv; figures/fig13_calibration.{png,pdf}.
Run    : python -m src.track1_swig.calibration   (Track 1 environment)
"""
import json

import numpy as np
import pandas as pd

from src.common.config import FIGURES, RESULTS_SWIG

N_BINS = 10
EDGES = np.linspace(0.0, 1.0, N_BINS + 1)
FS_COL = {"a": "#257de0", "b": "#f47230", "c": "#00b894"}       # same colours as make_figures.py
FS_NAME = {"a": "a: physics fit", "b": "b: curve shape", "c": "c: a + b"}


def load() -> pd.DataFrame:
    parts = []
    for model in ("lgbm", "cnn"):
        for split in ("cv", "test"):
            d = pd.read_parquet(RESULTS_SWIG / f"predictions_{model}_{split}.parquet")
            d = d[d.task == "class"].copy()
            d["split"] = split
            parts.append(d)
    return pd.concat(parts, ignore_index=True)


def calib(g: pd.DataFrame):
    """Metrics and per-bin table for one model run."""
    P = [json.loads(s) for s in g.proba_json]
    classes = sorted(P[0])
    M = np.array([[p[c] for c in classes] for p in P])                   # n x 10 probabilities
    y = np.array([classes.index(t) for t in g.y_true_cls])
    conf, pred = M.max(axis=1), M.argmax(axis=1)
    correct = (pred == y).astype(float)
    onehot = np.zeros_like(M); onehot[np.arange(len(y)), y] = 1.0
    brier = float(np.mean(np.sum((M - onehot) ** 2, axis=1)))
    b = np.clip(np.digitize(conf, EDGES[1:-1], right=False), 0, N_BINS - 1)   # bin index 0..9, conf = 1 -> bin 9
    bins, ece = [], 0.0
    for k in range(N_BINS):
        m = b == k
        if m.any():
            acc_k, conf_k = correct[m].mean(), conf[m].mean()
            ece += m.mean() * abs(acc_k - conf_k)
            bins.append({"bin": k, "lo": EDGES[k], "hi": EDGES[k + 1], "n": int(m.sum()), "accuracy": acc_k, "confidence": conf_k})
    return {"n": len(y), "accuracy": correct.mean(), "mean_confidence": conf.mean(), "ece_10bin": ece, "brier": brier}, bins


def figure(bins: pd.DataFrame, met: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 10.5), sharex=True, sharey=True)
    for i, grp in enumerate(("1-D", "3-D")):
        for j, split in enumerate(("cv", "test")):
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], ":", color="#191919", lw=1, label="perfect calibration")
            for model, fs in (("lgbm", "a"), ("lgbm", "b"), ("lgbm", "c"), ("cnn", "b"), ("cnn", "c")):
                s = bins[(bins.group == grp) & (bins.split == split) & (bins.model == model) & (bins.featureset == fs) & (bins.n >= 5)]
                e = met[(met.group == grp) & (met.split == split) & (met.model == model) & (met.featureset == fs)].iloc[0]
                ax.plot(s.confidence, s.accuracy, "-" if model == "lgbm" else "--", marker="o" if model == "lgbm" else "s",
                        color=FS_COL[fs], lw=2, ms=6,
                        label=f"{'LightGBM' if model == 'lgbm' else '1D CNN'} {fs}: ECE {e.ece_10bin:.3f}, Brier {e.brier:.3f}")
            e = met[(met.group == grp) & (met.split == split) & (met.model == "baseline")].iloc[0]
            ax.plot([e.mean_confidence], [e.accuracy], "D", color="#8c8c8c", ms=8, clip_on=False, zorder=5,
                    label=f"majority baseline: ECE {e.ece_10bin:.3f}, Brier {e.brier:.3f}")
            n = int(e.n)
            ax.set_title(f"{grp}, {'CV (pooled out-of-fold)' if split == 'cv' else 'test (single run)'}, n = {n} curves")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
            ax.grid(color="#e6e6e6", lw=0.8)
            ax.legend(fontsize=7.5, loc="upper left", frameon=True)
            if i == 1: ax.set_xlabel("mean top-class probability in bin")
            if j == 0: ax.set_ylabel("accuracy in bin")
    fig.suptitle("Texture classifiers: reliability (10 equal-width bins; bins with ≥ 5 curves shown)", y=0.995)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"fig13_calibration.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main():
    d = load()
    rows, bins = [], []
    for key, g in d.groupby(["split", "group", "model", "featureset"]):
        m, b = calib(g)
        tag = dict(zip(["split", "group", "model", "featureset"], key))
        rows.append({**tag, **m}); bins += [{**tag, **x} for x in b]
    met, bins = pd.DataFrame(rows), pd.DataFrame(bins)
    met.to_csv(RESULTS_SWIG / "calibration.csv", index=False); bins.to_csv(RESULTS_SWIG / "calibration_bins.csv", index=False)
    figure(bins, met)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(met.to_string(index=False))


if __name__ == "__main__":
    main()
