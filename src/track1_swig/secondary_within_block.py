"""Secondary analysis S1 (DECISIONS.md, 12 Dec 2026) — within one location block (source, instrument
and protocol fixed), do curve features predict soil properties?

Training-part curves only (split v2 'train'); the test set is never read into a model.

Run from the project root:
    python -m src.track1_swig.secondary_within_block

Rules (fixed before running, see DECISIONS.md):
  soil key   fine   = (Sand, Clay, Db, OC) rounded to 3 decimals, missing kept as missing
             coarse = (Sand, Clay) rounded to 1 %  (sensitivity)
  blocks     >= 30 labelled (texture) training curves and >= 10 distinct fine soil keys
  targets    Sand, Clay: every eligible block (curves with the value)
             texture_label: block has >= 2 classes with >= 5 curves (all labelled curves of the block)
             Db, OC: >= 30 curves of the block have the value and >= 5 fine soil keys among them
  split      GroupKFold(5) by soil key inside the block (deterministic)
  models     baseline (training-fold mean / majority); LightGBM a, b, c (main settings);
             Ridge(alpha=1.0) / LogisticRegression(C=1.0, lbfgs, max_iter=1000, class_weight='balanced')
             on a and c, inputs standardised on the training fold
  metrics    per block, from pooled within-block out-of-fold predictions; no pooling across blocks

Outputs (results/track1_swig/secondary/)
  s1_blocks.csv               eligible blocks and which targets each one enters
  s1_predictions.parquet      out-of-fold predictions
  s1_metrics.csv              one row per key x group x block x target x model x featureset
  s1_summary.csv              number of blocks where each model beats the block baseline
"""
from __future__ import annotations

# lightgbm must be imported before sklearn on this Windows setup: the reverse order crashes inside
# LightGBM (access violation in LGBM_DatasetSetField; OpenMP DLL load order). Colab/Linux is unaffected.
import lightgbm as lgb  # noqa: E402,F401  (keep first)
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import RESULTS_SWIG  # noqa: E402
from src.track1_swig.modeling_common import GROUPS, feature_columns, load_group  # noqa: E402
from src.track1_swig.train_lgbm import LGBM_PARAMS  # noqa: E402

OUT = RESULTS_SWIG / "secondary"
N_FOLDS = 5
MIN_BLOCK_CURVES, MIN_BLOCK_SOILS = 30, 10
MIN_CLASS_CURVES, MIN_CLASSES = 5, 2
MIN_DBOC_CURVES, MIN_DBOC_SOILS = 30, 5
REG_TARGETS = ["Sand", "Clay", "Db", "OC"]


def soil_keys(df: pd.DataFrame) -> pd.DataFrame:
    fine = df[["Sand", "Clay", "Db", "OC"]].round(3).astype(str).agg("|".join, axis=1)
    coarse = df[["Sand", "Clay"]].round(0).astype(str).agg("|".join, axis=1)
    return df.assign(key_fine=fine, key_coarse=coarse)


def macro_f1(yt, yp):
    f = []
    for c in np.unique(yt):
        tp = np.sum((yt == c) & (yp == c)); fp = np.sum((yt != c) & (yp == c)); fn = np.sum((yt == c) & (yp != c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def balanced_acc(yt, yp):
    return float(np.mean([np.mean(yp[yt == c] == c) for c in np.unique(yt)]))


def make_model(model: str, task: str):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if model == "lgbm":
        return lgb.LGBMClassifier(class_weight="balanced", **LGBM_PARAMS) if task == "class" else lgb.LGBMRegressor(**LGBM_PARAMS)
    if model == "linear":
        est = (LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, class_weight="balanced") if task == "class"
               else Ridge(alpha=1.0))
        return make_pipeline(StandardScaler(), est)
    raise ValueError(model)


def run_task(d: pd.DataFrame, group: str, target: str, task: str, key: str):
    """Within-block CV for one target; returns prediction rows and fit-time info."""
    from sklearn.model_selection import GroupKFold
    groups = d[key].to_numpy()
    if len(np.unique(groups)) < N_FOLDS:
        return None, f"only {len(np.unique(groups))} distinct {key} (< {N_FOLDS} folds)"
    y = d[target].to_numpy() if task == "class" else d[target].to_numpy(float)
    runs = [("baseline", "none")] + [("lgbm", fs) for fs in "abc"] + [("linear", fs) for fs in "ac"]
    rows = []
    for fold, (tr, ev) in enumerate(GroupKFold(n_splits=N_FOLDS).split(d, y, groups)):
        for model, fs in runs:
            t0 = time.time()
            if model == "baseline":
                if task == "class":
                    vc = pd.Series(y[tr]).value_counts()
                    pred = np.full(len(ev), sorted(vc[vc == vc.max()].index)[0], dtype=object)  # ties: alphabetical
                else:
                    pred = np.full(len(ev), y[tr].mean())
            else:
                cols = feature_columns(group, fs)
                X = d[cols].to_numpy(float)
                if not np.isfinite(X).all():
                    raise ValueError(f"non-finite features in {group} {target}")
                if task == "class" and len(np.unique(y[tr])) < 2:
                    pred = np.full(len(ev), y[tr][0], dtype=object)  # cannot fit a 1-class model
                else:
                    pred = make_model(model, task).fit(X[tr], y[tr]).predict(X[ev])
            secs = time.time() - t0
            for i, p in zip(ev, pred):
                rows.append({"curve_id": int(d["curve_id"].iat[i]), "fold": fold, "model": model, "featureset": fs,
                             "y_true": y[i], "y_pred": p, "train_seconds": secs / len(ev)})
    return pd.DataFrame(rows), None


def main() -> None:
    OUT.mkdir(exist_ok=True)
    block_rows, pred_parts, metric_rows = [], [], []
    for group in GROUPS:
        df = soil_keys(load_group(group))
        df = df[df["split"] == "train"].reset_index(drop=True)
        lab = df[df["texture_label"].notna()]
        for block, b in lab.groupby("loc_block"):
            if len(b) < MIN_BLOCK_CURVES or b["key_fine"].nunique() < MIN_BLOCK_SOILS:
                continue
            allb = df[df["loc_block"] == block]
            vc = b["texture_label"].value_counts()
            tasks = [("Sand", "reg", b), ("Clay", "reg", b)]
            if int((vc >= MIN_CLASS_CURVES).sum()) >= MIN_CLASSES:
                tasks.append(("texture_label", "class", b))
            for t in ("Db", "OC"):
                dt = allb[allb[t].notna()]
                if len(dt) >= MIN_DBOC_CURVES and dt["key_fine"].nunique() >= MIN_DBOC_SOILS:
                    tasks.append((t, "reg", dt))
            block_rows.append({"group": group, "loc_block": block, "n_labelled": len(b),
                               "n_soils_fine": b["key_fine"].nunique(), "n_soils_coarse": b["key_coarse"].nunique(),
                               "instruments": "/".join(sorted(b["instrument"].unique())),
                               "n_classes": b["texture_label"].nunique(),
                               "classes_ge5": int((vc >= MIN_CLASS_CURVES).sum()),
                               "targets": ",".join(t for t, _, _ in tasks)})
            for target, task, d in tasks:
                d = d.reset_index(drop=True)
                for key in ("key_fine", "key_coarse"):
                    preds, why = run_task(d, group, target, task, key)
                    base = {"key": key.replace("key_", ""), "group": group, "loc_block": block, "target": target}
                    if preds is None:
                        metric_rows.append({**base, "model": "all", "featureset": "-", "n": len(d), "note": why})
                        continue
                    pred_parts.append(preds.assign(**base, y_true=preds["y_true"].astype(str),
                                                   y_pred=preds["y_pred"].astype(str)))
                    for (model, fs), p in preds.groupby(["model", "featureset"]):
                        yt, yp = p["y_true"].to_numpy(), p["y_pred"].to_numpy()
                        r = {**base, "model": model, "featureset": fs, "n": len(p),
                             "n_soils": d[key].nunique(), "fit_seconds_total": p["train_seconds"].sum(), "note": ""}
                        if task == "class":
                            r.update(n_classes_true=len(np.unique(yt)), macro_f1=macro_f1(yt, yp),
                                     balanced_accuracy=balanced_acc(yt, yp))
                        else:
                            yt, yp = yt.astype(float), yp.astype(float); e = yp - yt
                            r.update(MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))),
                                     R2=float(1 - np.sum(e ** 2) / np.sum((yt - yt.mean()) ** 2)))
                        metric_rows.append(r)
            print(f"{group} block {block}: {len(b)} labelled curves, targets {block_rows[-1]['targets']}")

    blocks = pd.DataFrame(block_rows)
    metrics = pd.DataFrame(metric_rows)
    blocks.to_csv(OUT / "s1_blocks.csv", index=False)
    pd.concat(pred_parts, ignore_index=True).to_parquet(OUT / "s1_predictions.parquet", index=False)
    metrics.to_csv(OUT / "s1_metrics.csv", index=False)

    # Summary: in how many blocks does each model beat that block's own baseline?
    m = metrics[metrics["model"] != "all"].copy()
    m["score"] = np.where(m["target"] == "texture_label", m["macro_f1"], m["R2"])
    base = m[m["model"] == "baseline"][["key", "group", "loc_block", "target", "score"]].rename(columns={"score": "base"})
    mm = m[m["model"] != "baseline"].merge(base, on=["key", "group", "loc_block", "target"])
    mm["beats"] = mm["score"] > mm["base"]
    summ = (mm.groupby(["key", "group", "target", "model", "featureset"])
              .agg(n_blocks=("loc_block", "size"), n_beats_baseline=("beats", "sum"),
                   n_score_positive=("score", lambda s: int((s > 0).sum())),
                   median_score=("score", "median"), median_baseline=("base", "median"))
              .reset_index())
    summ.insert(5, "score", np.where(summ["target"] == "texture_label", "macro_f1", "R2"))
    summ.to_csv(OUT / "s1_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", None, "display.float_format", "{:.3f}".format):
        print(blocks.to_string(index=False))
        print(summ.to_string(index=False))
        skipped = metrics[metrics["model"] == "all"]
        if len(skipped):
            print("Not run:"); print(skipped[["key", "group", "loc_block", "target", "note"]].to_string(index=False))


if __name__ == "__main__":
    main()
