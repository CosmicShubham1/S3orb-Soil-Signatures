"""Independent check of results/track1_swig/metrics_cv.csv (or metrics_test.csv with --phase test) (does NOT import evaluate.py or sklearn
metrics: every metric is re-implemented here with numpy from its definition).

Run from the project root:
    python -m src.track1_swig.verify_cv_metrics            # CV
    python -m src.track1_swig.verify_cv_metrics --phase test

Checks
  1. Integrity of predictions_*_cv.parquet against data/processed/swig_features_*.parquet:
     each (group, target, model, featureset) predicts every TRAINING curve that has the target exactly
     once, in that curve's own cv_fold, no test curve appears, and y_true equals the stored label.
  2. Pooled metrics recomputed and compared with metrics_cv.csv (tolerance 1e-9).
  3. Confusion matrices recomputed and compared with results/track1_swig/confusion/cm_cv_*.csv.
Output: results/track1_swig/metrics_cv_verification.csv (one row per metric value compared).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import DATA_PROCESSED, RESULTS_SWIG  # noqa: E402

KEYS = ["group", "target", "model", "featureset"]
TOL = 1e-9


def macro_f1(yt, yp):
    """Mean over classes present in y_true of F1 = 2PR/(P+R); a class with P+R = 0 scores 0."""
    f = []
    for c in np.unique(yt):
        tp = np.sum((yt == c) & (yp == c)); fp = np.sum((yt != c) & (yp == c)); fn = np.sum((yt == c) & (yp != c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def balanced_acc(yt, yp):
    """Mean recall over classes present in y_true."""
    return float(np.mean([np.mean(yp[yt == c] == c) for c in np.unique(yt)]))


def reg(yt, yp):
    e = yp - yt
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "R2": float(1 - np.sum(e ** 2) / np.sum((yt - yt.mean()) ** 2))}


def main(phase: str = "cv") -> None:
    split = "train" if phase == "cv" else "test"
    preds = pd.concat([pd.read_parquet(f) for f in sorted(RESULTS_SWIG.glob(f"predictions_*_{phase}.parquet"))],
                      ignore_index=True)
    feats = pd.concat([pd.read_parquet(DATA_PROCESSED / f"swig_features_{t}.parquet") for t in ("1D", "3D")],
                      ignore_index=True)
    reported = pd.read_csv(RESULTS_SWIG / f"metrics_{phase}.csv")
    problems, rows = [], []

    for key, d in preds.groupby(KEYS):
        group, target, model, fs = key
        task = d["task"].iloc[0]
        # ---- 1. integrity ----
        exp = feats[(feats["group"] == group) & (feats["split"] == split) & feats[target].notna()]
        if d["curve_id"].duplicated().any():
            problems.append(f"{key}: curve predicted twice")
        if set(d["curve_id"]) != set(exp["curve_id"]):
            problems.append(f"{key}: predicted curves != training curves with target "
                            f"({len(set(d['curve_id']) - set(exp['curve_id']))} extra, "
                            f"{len(set(exp['curve_id']) - set(d['curve_id']))} missing)")
        m = d.merge(exp[["curve_id", "cv_fold", target]], on="curve_id", how="left")
        if phase == "cv" and (m["fold"].astype(int) != m["cv_fold"]).any():
            problems.append(f"{key}: fold label differs from swig_split cv_fold")
        if task == "class":
            if (m["y_true_cls"] != m[target].astype(str)).any():
                problems.append(f"{key}: y_true differs from stored label")
        elif not np.allclose(m["y_true_num"], m[target].astype(float)):
            problems.append(f"{key}: y_true differs from stored value")

        # ---- 2. metrics ----
        subsets = [("all", d)] + ([("OC<=20", d[d["OC_true"] <= 20])] if target == "OC" else [])
        for sub, dd in subsets:
            if task == "class":
                yt, yp = dd["y_true_cls"].to_numpy(), dd["y_pred_cls"].to_numpy()
                mine = {"n": len(dd), "macro_f1": macro_f1(yt, yp), "balanced_accuracy": balanced_acc(yt, yp),
                        "accuracy": float(np.mean(yt == yp))}
            else:
                mine = {"n": len(dd), **reg(dd["y_true_num"].to_numpy(float), dd["y_pred_num"].to_numpy(float))}
            r = reported[(reported[KEYS] == pd.Series(dict(zip(KEYS, key)))).all(axis=1) & (reported["subset"] == sub)]
            if len(r) != 1:
                problems.append(f"{key} {sub}: {len(r)} rows in metrics file")
                continue
            for met, v in mine.items():
                rv = float(r[met].iloc[0])
                ok = abs(rv - v) <= TOL
                rows.append({**dict(zip(KEYS, key)), "subset": sub, "metric": met, "recomputed": v,
                             "reported": rv, "abs_diff": abs(rv - v), "match": ok})
                if not ok:
                    problems.append(f"{key} {sub} {met}: recomputed {v} vs reported {rv}")

        # ---- 3. confusion matrices ----
        if task == "class":
            name = "_".join(str(k) for k in key).replace("-", "").replace(" ", "")
            cm = pd.read_csv(RESULTS_SWIG / "confusion" / f"cm_{phase}_{name}.csv", index_col=0)
            labels = [c.replace("pred: ", "") for c in cm.columns]
            mine = pd.crosstab(d["y_true_cls"], d["y_pred_cls"]).reindex(index=labels, columns=labels, fill_value=0)
            same = np.array_equal(mine.to_numpy(), cm.to_numpy())
            rows.append({**dict(zip(KEYS, key)), "subset": "all", "metric": "confusion_matrix",
                         "recomputed": np.nan, "reported": np.nan, "abs_diff": np.nan, "match": same})
            if not same:
                problems.append(f"{key}: confusion matrix differs")

    # every metrics_cv.csv row must have been checked
    checked = {tuple(x) for x in pd.DataFrame(rows)[KEYS + ["subset"]].drop_duplicates().to_numpy()}
    for x in reported[KEYS + ["subset"]].to_numpy():
        if tuple(x) not in checked:
            problems.append(f"metrics_cv.csv row {tuple(x)} has no predictions")

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_SWIG / f"metrics_{phase}_verification.csv", index=False)
    print(f"Compared {int((out['metric'] != 'confusion_matrix').sum())} metric values and "
          f"{int((out['metric'] == 'confusion_matrix').sum())} confusion matrices; "
          f"max |diff| = {out['abs_diff'].max():.2e}")
    print("PROBLEMS:" if problems else "No problems found.")
    for p in problems:
        print("  -", p)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", choices=["cv", "test"], default="cv")
    main(ap.parse_args().phase)
