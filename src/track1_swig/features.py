"""Build the model inputs for Track 1 (rules in reports/DECISIONS.md, 12 Dec 2026). No model is
trained here.

Run from the project root, after make_split:
    python -m src.track1_swig.features

For each flow group separately (1-D double ring, 3-D disc/single-ring):
  1. Window: keep curves that last >= T and have enough measured points with 0 < t <= T
     (1-D: T = 2 h, >= 5 points; 3-D: T = 0.1 h, >= 3 points). Others are excluded from all models.
  2. Feature set (a), "fit": the database authors' equations fitted by us to the measured points
     with t <= T, by linear least squares with every coefficient >= 0:
        1-D (ESSD Eq. 8): I = S*sqrt(t) + 0.33*Ks*t + A*t^1.5    -> fit_S, fit_Ks, fit_A, fit_R2
        3-D (ESSD Eq. 9): I = S*sqrt(t) + B*t, B = 0.47*Ks + A   -> fit_S, fit_B, fit_R2
     (in Eq. 9 Ks and A both multiply t, so one curve only determines their sum B).
  3. Feature set (b), "shape": I interpolated (linearly in sqrt(t)) at 32 points equally spaced in
     sqrt(t) on (0, sqrt(T)], divided by I(T). If the first point has t > 0, (0, 0) is prepended
     for interpolation only. No extrapolation is needed because every kept curve lasts >= T.
  Feature set (c) = (a) + (b); it is just both column groups, so it is not stored separately.

Outputs
  data/processed/swig_features_1D.parquet, swig_features_3D.parquet
      one row per kept curve: ids, split, cv_fold, loc_block, targets, fit_*, shape_01..shape_32, QC columns
  results/track1_swig/feature_counts.csv : n per group x target x split (+ test blocks)
  results/track1_swig/fit_quality.csv    : fit R2 distribution, and a full-curve refit compared with
                                           the S / Ks / A reported in the SWIG Statistics sheet
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import DATA_PROCESSED, RESULTS_SWIG  # noqa: E402

# ---- fixed rules (DECISIONS.md, 12 Dec 2026) ----
WINDOW_H = {"1-D": 2.0, "3-D": 0.1}      # window end T [h]
MIN_POINTS = {"1-D": 5, "3-D": 3}         # measured points with 0 < t <= T
N_GRID = 32                               # shape grid points in sqrt(t)
TARGETS = ["texture_label", "Sand", "Clay", "Db", "OC"]
FILE_TAG = {"1-D": "1D", "3-D": "3D"}


def design(t: np.ndarray, group: str) -> np.ndarray:
    """Columns of the linear model I = X @ coef for each group's equation."""
    st = np.sqrt(t)
    if group == "1-D":
        return np.column_stack([st, 0.33 * t, t ** 1.5])    # coef = [S, Ks, A]
    return np.column_stack([st, t])                         # coef = [S, B]


def fit_curve(t: np.ndarray, I: np.ndarray, group: str) -> dict:
    """Non-negative linear least squares fit; returns coefficients, R2 and RMSE."""
    X = design(t, group)
    res = lsq_linear(X, I, bounds=(0, np.inf), method="bvls")
    pred = X @ res.x
    ss_res = float(np.sum((I - pred) ** 2))
    ss_tot = float(np.sum((I - I.mean()) ** 2))
    out = {"R2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
           "RMSE": float(np.sqrt(ss_res / len(I)))}
    names = ["S", "Ks", "A"] if group == "1-D" else ["S", "B"]
    out.update(dict(zip(names, res.x)))
    return out


def shape_on_grid(t: np.ndarray, I: np.ndarray, T: float) -> tuple[np.ndarray, float, bool]:
    """I at N_GRID points equally spaced in sqrt(t) on (0, sqrt(T)], divided by I(T)."""
    prepended = t[0] > 0
    if prepended:                                      # origin rule (interpolation only)
        t, I = np.r_[0.0, t], np.r_[0.0, I]
    grid = np.sqrt(T) * np.arange(1, N_GRID + 1) / N_GRID
    vals = np.interp(grid, np.sqrt(t), I)              # t is strictly increasing (rule C4)
    I_T = vals[-1]
    return (vals / I_T if I_T > 0 else np.full(N_GRID, np.nan)), I_T, prepended


def main() -> None:
    curves = pd.read_parquet(DATA_PROCESSED / "swig_curves_clean.parquet")
    points = pd.read_parquet(DATA_PROCESSED / "swig_points_clean.parquet",
                             columns=["curve_id", "point_idx", "t_hour", "I_cm"])
    split = pd.read_csv(DATA_PROCESSED / "swig_split.csv")[["curve_id", "split", "cv_fold", "loc_block"]]
    curves = curves.merge(split, on="curve_id", how="left")
    pts_by_curve = {cid: g.sort_values("point_idx") for cid, g in points.groupby("curve_id")}

    count_rows, quality_rows = [], []
    for group, T in WINDOW_H.items():
        cg = curves[curves["group"] == group]
        rows, n_short, n_few = [], 0, 0
        for r in cg.itertuples(index=False):
            p = pts_by_curve[r.curve_id]
            t, I = p["t_hour"].to_numpy(float), p["I_cm"].to_numpy(float)
            if t[-1] < T:
                n_short += 1
                continue
            inwin = t <= T
            if int(np.sum(inwin & (t > 0))) < MIN_POINTS[group]:
                n_few += 1
                continue
            fw = fit_curve(t[inwin], I[inwin], group)                # feature set (a)
            ff = fit_curve(t, I, group)                              # QC only: full curve
            shape, I_T, prepended = shape_on_grid(t, I, T)           # feature set (b)
            row = {"curve_id": r.curve_id, "group": group, "split": r.split, "cv_fold": r.cv_fold,
                   "loc_block": r.loc_block, "instrument": r.instrument_name,
                   **{tg: getattr(r, tg) for tg in TARGETS},
                   "sand_silt_clay_sum": r.sand_silt_clay_sum,
                   "n_window_points": int(np.sum(inwin & (t > 0))), "origin_prepended": prepended,
                   "first_I_cm": I[0], "I_at_T_cm": I_T, "fit_RMSE_cm": fw["RMSE"],
                   "fit_S": fw["S"], "fit_R2": fw["R2"],
                   "qc_full_S": ff["S"], "qc_full_R2": ff["R2"],
                   "stat_S": r.stat_S_cm_h05, "stat_Ks": r.stat_Ks_cm_h, "stat_A": r.stat_A}
            if group == "1-D":
                row.update({"fit_Ks": fw["Ks"], "fit_A": fw["A"], "qc_full_Ks": ff["Ks"], "qc_full_A": ff["A"]})
            else:
                row.update({"fit_B": fw["B"], "qc_full_B": ff["B"]})
            row.update({f"shape_{k + 1:02d}": v for k, v in enumerate(shape)})
            rows.append(row)
        df = pd.DataFrame(rows)
        # Sand/Clay regression targets only where texture fractions pass rule C5 (as the class label).
        c5 = (df["sand_silt_clay_sum"] - 100).abs() <= 1
        df.loc[~c5, ["Sand", "Clay"]] = np.nan
        df.to_parquet(DATA_PROCESSED / f"swig_features_{FILE_TAG[group]}.parquet", index=False)
        print(f"{group}: {len(cg)} clean curves -> {len(df)} kept "
              f"(shorter than {T} h: {n_short}; < {MIN_POINTS[group]} points in window: {n_few})")

        # ---- counts per target ----
        count_rows.append({"group": group, "target": "all curves (features)", "n": len(cg), "train": np.nan,
                           "test": np.nan, "test_blocks": np.nan, "note": f"clean curves before window rule"})
        for tg in TARGETS:
            m = df[tg].notna()
            count_rows.append({"group": group, "target": tg, "n": int(m.sum()),
                               "train": int((m & (df["split"] == "train")).sum()),
                               "test": int((m & (df["split"] == "test")).sum()),
                               "test_blocks": int(df.loc[m & (df["split"] == "test"), "loc_block"].nunique()),
                               "note": ""})
        count_rows.append({"group": group, "target": "excluded: shorter than window", "n": n_short,
                           "train": np.nan, "test": np.nan, "test_blocks": np.nan, "note": ""})
        count_rows.append({"group": group, "target": "excluded: too few points in window", "n": n_few,
                           "train": np.nan, "test": np.nan, "test_blocks": np.nan, "note": ""})
        count_rows.append({"group": group, "target": "OC > 20 % (kept, reported separately)",
                           "n": int((df["OC"] > 20).sum()), "train": np.nan, "test": np.nan,
                           "test_blocks": np.nan, "note": ""})

        # ---- fit quality + comparison with the authors' Statistics sheet ----
        q = {"group": group, "n_curves": len(df),
             "window_fit_R2_median": df["fit_R2"].median(),
             "window_fit_R2_lt_0.9": int((df["fit_R2"] < 0.9).sum()),
             "window_fit_R2_lt_0.99": int((df["fit_R2"] < 0.99).sum()),
             "origin_prepended": int(df["origin_prepended"].sum()),
             "first_point_I_gt_0_at_t0": int(((df["first_I_cm"] > 0) & ~df["origin_prepended"]).sum()),
             "I_at_T_zero": int((df["I_at_T_cm"] <= 0).sum()),
             "full_fit_R2_median": df["qc_full_R2"].median(),
             "spearman_fullS_vs_statS": df["qc_full_S"].corr(df["stat_S"], method="spearman"),
             "median_abs_rel_diff_fullS_vs_statS":
                 float(np.nanmedian(np.abs(df["qc_full_S"] - df["stat_S"]) / df["stat_S"].where(df["stat_S"] > 1e-9)))}
        if group == "1-D":
            q["spearman_fullKs_vs_statKs"] = df["qc_full_Ks"].corr(df["stat_Ks"], method="spearman")
        else:
            q["spearman_fullB_vs_stat(0.47Ks+A)"] = df["qc_full_B"].corr(0.47 * df["stat_Ks"] + df["stat_A"], method="spearman")
        quality_rows.append(q)

    counts = pd.DataFrame(count_rows)
    quality = pd.DataFrame(quality_rows)
    counts.to_csv(RESULTS_SWIG / "feature_counts.csv", index=False)
    quality.to_csv(RESULTS_SWIG / "fit_quality.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(counts.to_string(index=False))
        print(quality.T.to_string(header=False))


if __name__ == "__main__":
    main()
