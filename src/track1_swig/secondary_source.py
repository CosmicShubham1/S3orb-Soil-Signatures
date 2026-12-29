"""Secondary analysis S2 (DECISIONS.md, 12 Dec 2026) — how well do curve features identify the
source of a curve?  Training-part curves only; the test set is never read into a model.

Run from the project root:
    python -m src.track1_swig.secondary_source

S2a  block identity. Training-part blocks with >= 30 curves and >= 10 soil keys; all curves of those
     blocks (labels not needed). StratifiedGroupKFold(5, shuffle=True, random_state=42), y = block,
     groups = soil key (fine; sensitivity: coarse). Implementation detail: the group id is
     block + soil key, so curves with no soil data in different blocks are not merged into one group.
S2b  instrument on unseen blocks (3-D only). Instruments present in >= 3 training blocks;
     StratifiedGroupKFold(5, shuffle=True, random_state=42), y = instrument, groups = block.
Models: majority baseline; LightGBM a, b, c (main settings, class_weight='balanced').
Metrics: balanced accuracy, macro-F1 (pooled out-of-fold), plus chance = 1/K.

Outputs (results/track1_swig/secondary/)
  s2_predictions.parquet, s2_metrics.csv, s2_confusion_<analysis>_<group>_<key>_lgbm_c.csv
"""
from __future__ import annotations

# lightgbm must be imported before sklearn on this Windows setup (see secondary_within_block.py)
import lightgbm as lgb  # noqa: F401  (keep first)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import RESULTS_SWIG  # noqa: E402
from src.track1_swig.modeling_common import GROUPS, feature_columns, load_group  # noqa: E402
from src.track1_swig.secondary_within_block import balanced_acc, macro_f1, soil_keys  # noqa: E402
from src.track1_swig.train_lgbm import LGBM_PARAMS  # noqa: E402

OUT = RESULTS_SWIG / "secondary"
MIN_CURVES, MIN_SOILS, MIN_INSTR_BLOCKS = 30, 10, 3


def cv_classify(d: pd.DataFrame, y: np.ndarray, groups: np.ndarray, group: str):
    from sklearn.model_selection import StratifiedGroupKFold
    rows = []
    for fold, (tr, ev) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(d, y, groups)):
        if set(groups[tr]) & set(groups[ev]):
            raise RuntimeError("group leak")
        vc = pd.Series(y[tr]).value_counts()
        maj = sorted(vc[vc == vc.max()].index)[0]
        out = {("baseline", "none"): np.full(len(ev), maj, dtype=object)}
        for fs in "abc":
            X = d[feature_columns(group, fs)].to_numpy(float)
            out[("lgbm", fs)] = lgb.LGBMClassifier(class_weight="balanced", **LGBM_PARAMS).fit(X[tr], y[tr]).predict(X[ev])
        for (model, fs), pred in out.items():
            rows += [{"curve_id": int(d["curve_id"].iat[i]), "fold": fold, "model": model, "featureset": fs,
                      "y_true": str(y[i]), "y_pred": str(p)} for i, p in zip(ev, pred)]
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    preds, metrics = [], []
    jobs = []
    for group in GROUPS:
        df = soil_keys(load_group(group))
        df = df[df["split"] == "train"].reset_index(drop=True)
        stats = df.groupby("loc_block").agg(n=("curve_id", "size"), soils=("key_fine", "nunique"))
        keep = stats[(stats.n >= MIN_CURVES) & (stats.soils >= MIN_SOILS)].index
        a = df[df["loc_block"].isin(keep)].reset_index(drop=True)
        for key in ("key_fine", "key_coarse"):
            jobs.append(("S2a_block", group, key.replace("key_", ""), a, a["loc_block"].astype(str).to_numpy(),
                         (a["loc_block"].astype(str) + "#" + a[key]).to_numpy()))
        if group == "3-D":
            ib = df.groupby("instrument")["loc_block"].nunique()
            b = df[df["instrument"].isin(ib[ib >= MIN_INSTR_BLOCKS].index)].reset_index(drop=True)
            jobs.append(("S2b_instrument", group, "block", b, b["instrument"].to_numpy(), b["loc_block"].to_numpy()))

    for analysis, group, key, d, y, groups in jobs:
        p = cv_classify(d, y, groups, group).assign(analysis=analysis, group=group, key=key)
        preds.append(p)
        K = len(np.unique(y))
        for (model, fs), q in p.groupby(["model", "featureset"]):
            yt, yp = q["y_true"].to_numpy(), q["y_pred"].to_numpy()
            metrics.append({"analysis": analysis, "group": group, "key": key, "model": model, "featureset": fs,
                            "n": len(q), "n_classes": K, "n_groups": len(np.unique(groups)), "chance": 1 / K,
                            "balanced_accuracy": balanced_acc(yt, yp), "macro_f1": macro_f1(yt, yp),
                            "accuracy": float(np.mean(yt == yp))})
        q = p[(p.model == "lgbm") & (p.featureset == "c")]
        labels = sorted(np.unique(y))
        cm = pd.crosstab(q["y_true"], q["y_pred"]).reindex(index=labels, columns=labels, fill_value=0)
        cm.columns = [f"pred: {c}" for c in labels]
        cm.to_csv(OUT / f"s2_confusion_{analysis}_{group.replace('-', '')}_{key}_lgbm_c.csv")
        print(f"{analysis} {group} key={key}: n={len(d)}, classes={K}, groups={len(np.unique(groups))}")

    pd.concat(preds, ignore_index=True).to_parquet(OUT / "s2_predictions.parquet", index=False)
    m = pd.DataFrame(metrics)
    m.to_csv(OUT / "s2_metrics.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(m.to_string(index=False))


if __name__ == "__main__":
    main()
