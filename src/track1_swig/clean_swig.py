"""Apply the approved SWIG cleaning rules C1-C5 (reports/DECISIONS.md, approved 12 Dec 2026).

Run from the project root, after load_swig:
    python -m src.track1_swig.clean_swig

Inputs : data/processed/swig_curves.parquet, swig_points.parquet   (from load_swig.py)
Outputs:
  data/processed/swig_curves_flagged.parquet : ALL 5023 curves, with one boolean column per rule
      (fail_C1_method, fail_C2_flagged_range, fail_C3_min_points, fail_C4_monotonic),
      `group` (1-D / 3-D / NaN), `keep_main` and the texture label `texture_label` (rule C5).
      Nothing is deleted here, so the sensitivity analysis (C2 relaxed) can use the same file.
  data/processed/swig_curves_clean.parquet   : curves with keep_main == True
  data/processed/swig_points_clean.parquet   : points of those curves (t_hour, I_cm, tension)
  results/track1_swig/swig_cleaning_waterfall.csv : how many curves each rule removes, in order
  results/track1_swig/swig_clean_counts.csv       : remaining curves per group x texture class
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import DATA_PROCESSED, RESULTS_SWIG  # noqa: E402

# ---- Rule parameters (fixed in reports/DECISIONS.md before modelling; do not tune) ----
INSTRUMENTS_1D = {1}                       # double ring
INSTRUMENTS_3D = {2, 5, 6, 7, 12, 13}      # single ring, disc, micro, mini, tension, BEST
FLAGGED_RANGES = [(1211, 1420), (3746, 3833)]
MIN_POINTS = 5                             # rows with both T and I, (0,0) counts
TEXTURE_SUM_TOL = 1.0                      # |Sand+Silt+Clay-100| <= 1 for a texture label


def main() -> None:
    c = pd.read_parquet(DATA_PROCESSED / "swig_curves.parquet")

    # C1 - method: map instrument code to flow group; anything else fails.
    inst = c["Instrument"]
    c["group"] = pd.NA
    c.loc[inst.isin(INSTRUMENTS_1D), "group"] = "1-D"
    c.loc[inst.isin(INSTRUMENTS_3D), "group"] = "3-D"
    c["fail_C1_method"] = c["group"].isna()

    # C2 - author-highlighted ranges (our choice to exclude; sensitivity run keeps them).
    c["fail_C2_flagged_range"] = False
    for lo, hi in FLAGGED_RANGES:
        c["fail_C2_flagged_range"] |= c["curve_id"].between(lo, hi)

    # C3 - minimum number of points.
    c["fail_C3_min_points"] = c["n_points"] < MIN_POINTS

    # C4 - strict monotonicity: no decrease in I, time strictly increasing. Plateaus allowed.
    c["fail_C4_monotonic"] = (c["n_I_decreases"] > 0) | (c["n_t_nonincreasing_steps"] > 0)

    rules = ["fail_C1_method", "fail_C2_flagged_range", "fail_C3_min_points", "fail_C4_monotonic"]
    c["keep_main"] = ~c[rules].any(axis=1)
    # Sensitivity set: same rules but C2 relaxed (flagged ranges kept).
    c["keep_sensitivity_C2"] = ~c[["fail_C1_method", "fail_C3_min_points", "fail_C4_monotonic"]].any(axis=1)

    # C5 - texture label: computed USDA class, only when fractions sum to 100 +/- 1.
    ok_sum = (c["sand_silt_clay_sum"] - 100).abs() <= TEXTURE_SUM_TOL
    c["texture_label"] = c["usda_class_computed"].where(ok_sum)

    # ---- waterfall: rules applied in order C1 -> C4, count removed at each step ----
    rows, alive = [], pd.Series(True, index=c.index)
    rows.append({"step": "start", "removed": 0, "remaining": int(alive.sum())})
    for r in rules:
        removed = alive & c[r]
        alive &= ~c[r]
        rows.append({"step": r, "removed": int(removed.sum()), "remaining": int(alive.sum())})
    for g in ["1-D", "3-D"]:
        rows.append({"step": f"remaining in group {g}", "removed": 0,
                     "remaining": int((c["keep_main"] & (c["group"] == g)).sum())})
        rows.append({"step": f"remaining in group {g} with texture label (C5)", "removed": 0,
                     "remaining": int((c["keep_main"] & (c["group"] == g) & c["texture_label"].notna()).sum())})
    for g in ["1-D", "3-D"]:
        m = c["keep_main"] & (c["group"] == g)
        for col in ["Db", "OC", "WC_i"]:
            rows.append({"step": f"remaining in group {g} with {col}", "removed": 0,
                         "remaining": int((m & c[col].notna()).sum())})
        rows.append({"step": f"remaining in group {g}: location blocks", "removed": 0,
                     "remaining": int(c.loc[m, "loc_block_id"].nunique())})
    rows.append({"step": "sensitivity set (C2 relaxed)", "removed": 0, "remaining": int(c["keep_sensitivity_C2"].sum())})
    for r in rules:  # each rule on its own, ignoring order
        rows.append({"step": f"failing {r} (any order)", "removed": int(c[r].sum()), "remaining": 0})
    waterfall = pd.DataFrame(rows)

    kept = c[c["keep_main"]]
    counts = (kept.assign(texture_label=kept["texture_label"].fillna("no label"))
                  .groupby(["group", "texture_label"]).size().rename("n_curves").reset_index())

    # ---- save ----
    c.to_parquet(DATA_PROCESSED / "swig_curves_flagged.parquet", index=False)
    kept.to_parquet(DATA_PROCESSED / "swig_curves_clean.parquet", index=False)
    pts = pd.read_parquet(DATA_PROCESSED / "swig_points.parquet",
                          columns=["curve_id", "point_idx", "t_hour", "I_cm", "tension_raw", "tension_cm"])
    pts = pts[pts["curve_id"].isin(kept["curve_id"]) & pts["t_hour"].notna() & pts["I_cm"].notna()]
    pts.to_parquet(DATA_PROCESSED / "swig_points_clean.parquet", index=False)
    waterfall.to_csv(RESULTS_SWIG / "swig_cleaning_waterfall.csv", index=False)
    counts.to_csv(RESULTS_SWIG / "swig_clean_counts.csv", index=False)

    print(waterfall.to_string(index=False))
    print()
    print(counts.pivot(index="texture_label", columns="group", values="n_curves").fillna(0).astype(int).to_string())
    print(f"\nKept {len(kept)} curves, {len(pts)} points.")


if __name__ == "__main__":
    main()
