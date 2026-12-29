"""Pooled metrics for Track 1 (rule in reports/DECISIONS.md, 12 Dec 2026): all out-of-fold
predictions of a (group, target, model, featureset) are pooled and each metric is computed ONCE.
The mean of per-fold scores is never used.

Run from the project root, after the training scripts:
    python -m src.track1_swig.evaluate           # CV:   predictions_*_cv.parquet  -> metrics_cv.csv
    python -m src.track1_swig.evaluate --final   # TEST: predictions_*_test.parquet -> metrics_test.csv (+ figures)

Classification: macro-F1 and balanced accuracy over the classes present in y_true of the evaluated
set (sklearn `labels=`), plus accuracy and a confusion matrix (CSV; PNG for --final).
Regression: MAE, RMSE, R2. For OC, metrics are given for all curves and for OC <= 20 % separately
(high-OC soils are kept but reported separately, DECISIONS.md).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import FIGURES, RESULTS_SWIG  # noqa: E402

KEYS = ["group", "target", "model", "featureset"]


def class_metrics(d: pd.DataFrame) -> dict:
    yt, yp = d["y_true_cls"], d["y_pred_cls"]
    labels = sorted(yt.unique())
    return {"n": len(d), "n_blocks": d["loc_block"].nunique(), "n_classes_true": len(labels),
            "macro_f1": f1_score(yt, yp, labels=labels, average="macro", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(yt, yp),
            "accuracy": accuracy_score(yt, yp)}


def reg_metrics(d: pd.DataFrame) -> dict:
    yt, yp = d["y_true_num"], d["y_pred_num"]
    return {"n": len(d), "n_blocks": d["loc_block"].nunique(),
            "MAE": mean_absolute_error(yt, yp), "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
            "R2": r2_score(yt, yp)}


def save_confusion(d: pd.DataFrame, name: str, phase: str, png: bool) -> None:
    labels = sorted(set(d["y_true_cls"]) | set(d["y_pred_cls"]))
    cm = pd.DataFrame(confusion_matrix(d["y_true_cls"], d["y_pred_cls"], labels=labels),
                      index=[f"true: {l}" for l in labels], columns=[f"pred: {l}" for l in labels])
    out = RESULTS_SWIG / "confusion"
    out.mkdir(exist_ok=True)
    cm.to_csv(out / f"cm_{phase}_{name}.csv")
    if png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(cm.to_numpy(), cmap="Blues")
        ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, int(cm.iat[i, j]), ha="center", va="center", fontsize=6)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(name.replace("_", " "), fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURES / f"cm_{phase}_{name}.png", dpi=200)
        plt.close(fig)


def main(final: bool = False) -> None:
    phase = "test" if final else "cv"
    files = sorted(RESULTS_SWIG.glob(f"predictions_*_{phase}.parquet"))
    if not files:
        raise SystemExit(f"No predictions_*_{phase}.parquet in {RESULTS_SWIG}; run the training scripts first.")
    preds = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    dup = preds.duplicated(KEYS + ["curve_id"]).sum()
    if dup:
        raise SystemExit(f"{dup} curves predicted twice for the same model; pooled metrics would be wrong.")
    rows = []
    for key, d in preds.groupby(KEYS):
        task = d["task"].iloc[0]
        subsets = [("all", d)]
        if key[1] == "OC":
            subsets.append(("OC<=20", d[d["OC_true"] <= 20]))
        for sub, dd in subsets:
            m = class_metrics(dd) if task == "class" else reg_metrics(dd)
            rows.append({**dict(zip(KEYS, key)), "subset": sub, "phase": phase, **m})
        if task == "class":
            save_confusion(d, "_".join(str(k) for k in key).replace("-", "").replace(" ", ""), phase, png=final)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_SWIG / f"metrics_{phase}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", None, "display.float_format", "{:.3f}".format):
        print(out.drop(columns=["phase"]).to_string(index=False))
    print(f"\nSaved {RESULTS_SWIG / f'metrics_{phase}.csv'} (from {', '.join(f.name for f in files)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="evaluate TEST predictions (once)")
    main(final=ap.parse_args().final)
