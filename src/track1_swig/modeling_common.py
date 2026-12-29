"""Shared pieces for Track-1 model training (LightGBM and CNN): which tasks exist, which columns
are features, how CV / test rows are chosen, and the format of saved predictions.

Rules come from reports/DECISIONS.md (12 Dec 2026): groups trained separately; pooled out-of-fold
CV on the 5 folds of split v2; the test set is only touched when final=True.
"""
from __future__ import annotations

import json
import os
import platform
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.common.config import DATA_PROCESSED, SEED  # noqa: F401  (SEED re-exported for callers)

GROUPS = {"1-D": "1D", "3-D": "3D"}
TARGETS = {"texture_label": "class", "Sand": "reg", "Clay": "reg", "Db": "reg", "OC": "reg"}
N_FOLDS = 5
SHAPE_COLS = [f"shape_{k:02d}" for k in range(1, 33)]
FIT_COLS = {"1-D": ["fit_S", "fit_Ks", "fit_A", "fit_R2"], "3-D": ["fit_S", "fit_B", "fit_R2"]}
FIT_COEF_COLS = {"1-D": ["fit_S", "fit_Ks", "fit_A"], "3-D": ["fit_S", "fit_B"]}  # log1p for the CNN


def feature_columns(group: str, featureset: str) -> list[str]:
    """(a) fit, (b) shape, (c) both."""
    return {"a": FIT_COLS[group], "b": SHAPE_COLS, "c": FIT_COLS[group] + SHAPE_COLS}[featureset]


def load_group(group: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_PROCESSED / f"swig_features_{GROUPS[group]}.parquet")


@dataclass
class Split:
    fold: str              # "0".."4" for CV, "test" for the final evaluation
    train_idx: np.ndarray  # row positions in the task frame
    eval_idx: np.ndarray


def splits_for(task_df: pd.DataFrame, final: bool) -> list[Split]:
    """CV: train on the other 4 folds of the training part, predict the held-out fold.
    Final: train on the whole training part, predict the test set (used once)."""
    is_train = (task_df["split"] == "train").to_numpy()
    if final:
        return [Split("test", np.where(is_train)[0], np.where(~is_train)[0])]
    fold = task_df["cv_fold"].to_numpy()
    return [Split(str(k), np.where(is_train & (fold != k))[0], np.where(is_train & (fold == k))[0])
            for k in range(N_FOLDS)]


def task_frame(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rows that have this target (each target has its own label availability)."""
    return df[df[target].notna()].reset_index(drop=True)


def prediction_records(task_df, idx, target, task, group, model, featureset, fold, y_pred, proba=None, classes=None):
    """One dict per predicted curve, same schema for every model (read by evaluate.py)."""
    recs = []
    for j, i in enumerate(idx):
        r = {"group": group, "target": target, "task": task, "model": model, "featureset": featureset,
             "fold": fold, "curve_id": int(task_df.at[i, "curve_id"]), "loc_block": int(task_df.at[i, "loc_block"]),
             "OC_true": float(task_df.at[i, "OC"]) if pd.notna(task_df.at[i, "OC"]) else np.nan}
        if task == "class":
            r["y_true_cls"], r["y_pred_cls"] = str(task_df.at[i, target]), str(y_pred[j])
            r["proba_json"] = json.dumps(dict(zip(classes, map(float, proba[j])))) if proba is not None else None
            r["y_true_num"] = r["y_pred_num"] = np.nan
        else:
            r["y_true_num"], r["y_pred_num"] = float(task_df.at[i, target]), float(y_pred[j])
            r["y_true_cls"] = r["y_pred_cls"] = r["proba_json"] = None
        recs.append(r)
    return recs


def hardware() -> str:
    return f"{platform.system()} {platform.machine()}, {platform.processor() or 'cpu'}, {os.cpu_count()} logical CPUs"
