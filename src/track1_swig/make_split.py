"""Make the site/source-grouped train/test split for SWIG Track 1 (procedure fixed in
reports/DECISIONS.md on 12 Dec 2026 BEFORE any model was trained).

Run from the project root, after clean_swig:
    python -m src.track1_swig.make_split

What it does
  * Unit of splitting = location block (`loc_block_id`: one From-To range of the Locations sheet,
    i.e. one source dataset / contributor). All curves of a block land on the same side, for both
    the 1-D and the 3-D group, so a model is never tested on a site/lab it has seen in training.
  * Stratum = flow group + texture label, so test and folds cover the texture classes.
  * Test set  = fold 0 of StratifiedGroupKFold(5, shuffle, seed s)  -> about 20 % of curves, where
    s is the FIRST seed in 0..99 that passes the coverage rule (split v2, DECISIONS.md 12 Dec 2026):
    in both groups, every texture class with >= 15 labelled curves has >= 3 test curves.
    Nothing else is optimised; if no seed passes the script stops.
  * CV folds  = StratifiedGroupKFold(5, shuffle, seed 42) on the remaining curves.

Outputs
  data/processed/swig_split.csv              : curve_id, group, loc_block, texture_label, split, cv_fold
  results/track1_swig/swig_split_summary.csv : curves / blocks per split and group, class coverage
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import DATA_PROCESSED, RESULTS_SWIG, SEED  # noqa: E402

N_SPLITS = 5          # 1 of 5 -> ~20 % test; also 5 CV folds on the rest (approved 12 Dec 2026)
SEARCH_SEEDS = range(100)   # coverage rule: seeds tried in this order, first pass is used
MIN_CLASS_TOTAL = 15        # a class must be tested if it has >= 15 labelled curves in its group
MIN_TEST_PER_CLASS = 3      # ... and then needs >= 3 test curves


def coverage_ok(df: pd.DataFrame, is_test: np.ndarray) -> bool:
    """Coverage rule (split v2): uses label counts only, never model results."""
    lab = df["texture_label"] != "no label"
    for g in ["1-D", "3-D"]:
        m = lab & (df["group"] == g)
        total = df.loc[m, "texture_label"].value_counts()
        test = df.loc[m & is_test, "texture_label"].value_counts()
        for cls, n in total.items():
            if n >= MIN_CLASS_TOTAL and test.get(cls, 0) < MIN_TEST_PER_CLASS:
                return False
    return True


def main() -> None:
    c = pd.read_parquet(DATA_PROCESSED / "swig_curves_clean.parquet")
    df = pd.DataFrame({"curve_id": c["curve_id"].values, "group": c["group"].values,
                       "texture_label": c["texture_label"].fillna("no label").values})
    # Block id; a curve outside every block (only curve 4616) gets its own negative id.
    blk = c["loc_block_id"].copy()
    blk[blk.isna()] = -c.loc[blk.isna(), "curve_id"]
    df["loc_block"] = blk.astype(int).values
    strata = df["group"] + " | " + df["texture_label"]

    # ---- held-out test set ----
    test_idx, test_seed = None, None
    for s in SEARCH_SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=s)
        _, idx = next(iter(sgkf.split(df, strata, groups=df["loc_block"])))
        is_test = np.zeros(len(df), dtype=bool)
        is_test[idx] = True
        if coverage_ok(df, is_test):
            test_idx, test_seed = idx, s
            break
    if test_idx is None:
        raise SystemExit(f"No seed in {SEARCH_SEEDS} satisfies the coverage rule; report and decide (do not relax silently).")
    print(f"Test split: first seed passing the coverage rule = {test_seed}")
    df["split"] = "train"
    df.loc[df.index[test_idx], "split"] = "test"

    # ---- CV folds on the training part ----
    df["cv_fold"] = -1                                   # -1 = test curve (no fold)
    tr = df[df["split"] == "train"]
    sgkf2 = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for k, (_, val_idx) in enumerate(sgkf2.split(tr, strata[tr.index], groups=tr["loc_block"])):
        df.loc[tr.index[val_idx], "cv_fold"] = k

    # ---- sanity checks (stop if leakage) ----
    side = df.groupby("loc_block")["split"].nunique()
    assert (side == 1).all(), "a block is on both sides of the test split"
    fold = df[df["split"] == "train"].groupby("loc_block")["cv_fold"].nunique()
    assert (fold == 1).all(), "a block is in more than one CV fold"

    # ---- summary ----
    rows = []
    for g in ["1-D", "3-D", "all"]:
        d = df if g == "all" else df[df["group"] == g]
        for part, dd in [("test", d[d["split"] == "test"]), ("train", d[d["split"] == "train"])] + \
                        [(f"cv_fold_{k}", d[d["cv_fold"] == k]) for k in range(N_SPLITS)]:
            lab = dd[dd["texture_label"] != "no label"]
            rows.append({"group": g, "part": part, "n_curves": len(dd),
                         "frac_of_group": round(len(dd) / len(d), 4), "n_blocks": dd["loc_block"].nunique(),
                         "n_labelled": len(lab), "n_texture_classes": lab["texture_label"].nunique()})
    summary = pd.DataFrame(rows)
    cls = (df[df["texture_label"] != "no label"].groupby(["group", "texture_label", "split"]).size()
             .unstack(fill_value=0).reset_index())

    df.to_csv(DATA_PROCESSED / "swig_split.csv", index=False)
    summary.to_csv(RESULTS_SWIG / "swig_split_summary.csv", index=False)
    cls.to_csv(RESULTS_SWIG / "swig_split_class_counts.csv", index=False)
    print(summary.to_string(index=False))
    print()
    print(cls.to_string(index=False))


if __name__ == "__main__":
    main()
