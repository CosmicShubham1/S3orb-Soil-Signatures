"""Baselines (majority class / training mean) and LightGBM on feature sets a, b, c.
Settings are fixed in reports/DECISIONS.md (12 Dec 2026); nothing is tuned.

Run from the project root (Colab or local CPU):
    python -m src.track1_swig.train_lgbm            # 5-fold CV -> out-of-fold predictions
    python -m src.track1_swig.train_lgbm --final    # ONE run: train on all training data, predict test
    python -m src.track1_swig.train_lgbm --dry-run  # list tasks and matrix sizes, train nothing

Outputs (results/track1_swig/):
    predictions_lgbm_cv.parquet   or  predictions_lgbm_test.parquet
    model_info_lgbm_cv.csv        or  model_info_lgbm_test.csv   (trees, max depth, seconds, hardware)
Then run src/track1_swig/evaluate.py to compute pooled metrics.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import RESULTS_SWIG, SEED  # noqa: E402
from src.track1_swig.modeling_common import (GROUPS, TARGETS, feature_columns, hardware, load_group,  # noqa: E402
                                             prediction_records, splits_for, task_frame)

LGBM_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                   deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1)


def max_tree_depth(booster) -> int:
    """Deepest split level over all trees (reported to show model size)."""
    def depth(node):
        if "split_index" not in node:
            return 0
        return 1 + max(depth(node["left_child"]), depth(node["right_child"]))
    return max(depth(t["tree_structure"]) for t in booster.dump_model()["tree_info"])


def main(final: bool = False, dry_run: bool = False) -> None:
    if not dry_run:
        import lightgbm as lgb  # imported here so --dry-run works without lightgbm installed
    phase = "test" if final else "cv"
    preds, info = [], []
    for group in GROUPS:
        df = load_group(group)
        for target, task in TARGETS.items():
            tdf = task_frame(df, target)
            classes = sorted(tdf[target].unique()) if task == "class" else None
            for sp in splits_for(tdf, final):
                y_tr = tdf[target].to_numpy()[sp.train_idx]
                # --- baseline (no features) ---
                runs = [("baseline", "none", None)] + [("lgbm", fs, feature_columns(group, fs)) for fs in "abc"]
                for model, fs, cols in runs:
                    if dry_run:
                        print(f"{group} {target:13s} fold {sp.fold}: {model:8s} fs={fs:4s} "
                              f"train {len(sp.train_idx):4d} eval {len(sp.eval_idx):4d} features {0 if cols is None else len(cols)}")
                        continue
                    X_tr = None if cols is None else tdf.loc[sp.train_idx, cols].to_numpy(float)
                    X_ev = None if cols is None else tdf.loc[sp.eval_idx, cols].to_numpy(float)
                    t0 = time.time()
                    if model == "baseline":
                        est = (DummyClassifier(strategy="most_frequent") if task == "class"
                               else DummyRegressor(strategy="mean"))
                        est.fit(np.zeros((len(y_tr), 1)), y_tr)
                        X_ev = np.zeros((len(sp.eval_idx), 1))
                    elif task == "class":
                        est = lgb.LGBMClassifier(class_weight="balanced", **LGBM_PARAMS).fit(X_tr, y_tr)
                    else:
                        est = lgb.LGBMRegressor(**LGBM_PARAMS).fit(X_tr, y_tr.astype(float))
                    secs = time.time() - t0
                    y_pred = est.predict(X_ev)
                    proba = None
                    if task == "class":
                        # align probability columns to the full class list (a class may be absent in a fold)
                        p = est.predict_proba(X_ev)
                        proba = np.zeros((len(sp.eval_idx), len(classes)))
                        for j, c in enumerate(est.classes_):
                            proba[:, classes.index(c)] = p[:, j]
                    preds += prediction_records(tdf, sp.eval_idx, target, task, group, model, fs, sp.fold,
                                                y_pred, proba, classes)
                    info.append({"group": group, "target": target, "model": model, "featureset": fs,
                                 "fold": sp.fold, "n_train": len(sp.train_idx), "n_eval": len(sp.eval_idx),
                                 "n_features": 0 if cols is None else len(cols),
                                 "n_trees": est.booster_.num_trees() if model == "lgbm" else 0,
                                 "max_depth": max_tree_depth(est.booster_) if model == "lgbm" else 0,
                                 "train_seconds": round(secs, 3), "hardware": hardware()})
    if dry_run:
        return
    pd.DataFrame(preds).to_parquet(RESULTS_SWIG / f"predictions_lgbm_{phase}.parquet", index=False)
    pd.DataFrame(info).to_csv(RESULTS_SWIG / f"model_info_lgbm_{phase}.csv", index=False)
    print(f"Saved {len(preds)} predictions -> {RESULTS_SWIG / f'predictions_lgbm_{phase}.parquet'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="train on all training data and predict the TEST set (run once)")
    ap.add_argument("--dry-run", action="store_true", help="print tasks only, train nothing")
    a = ap.parse_args()
    main(final=a.final, dry_run=a.dry_run)
