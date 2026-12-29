"""Rebuild every Track-1 data product from the raw SWIG file, in order.

Run from the project root (locally or in Colab after mounting Drive):
    python -m src.track1_swig.run_all

Steps (each one is also runnable on its own):
  1. load_swig       raw xlsx  -> data/processed/swig_points.parquet, swig_curves.parquet/.csv
  2. swig_inventory  counts    -> results/track1_swig/swig_inventory.csv
  3. clean_swig      rules C1-C5 -> swig_curves_flagged/clean.parquet, swig_points_clean.parquet,
                                   results/track1_swig/swig_cleaning_waterfall.csv, swig_clean_counts.csv
  4. make_split      split v2  -> data/processed/swig_split.csv,
                                   results/track1_swig/swig_split_summary.csv, swig_split_class_counts.csv
  5. features        window + fits + shape grid -> data/processed/swig_features_{1D,3D}.parquet,
                                   results/track1_swig/feature_counts.csv, fit_quality.csv
Model training is NOT part of this script (it runs in notebooks/03_swig_models.ipynb).

Nothing here is random except the split, which is seeded (coverage-rule seed search 0..99, CV seed
42), so two runs on the same raw file must give identical outputs. The script stops on the first
error, so a later step never runs on stale inputs.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.track1_swig import clean_swig, features, load_swig, make_split, swig_inventory  # noqa: E402

STEPS = [
    ("1/5 load_swig", load_swig.main),
    ("2/5 swig_inventory", swig_inventory.main),
    ("3/5 clean_swig", clean_swig.main),
    ("4/5 make_split", make_split.main),
    ("5/5 features", features.main),
]


def main() -> None:
    t_all = time.time()
    for name, fn in STEPS:
        print(f"\n{'=' * 20} {name} {'=' * 20}")
        t0 = time.time()
        fn()
        print(f"[{name}] done in {time.time() - t0:.1f} s")
    print(f"\nAll steps finished in {time.time() - t_all:.1f} s")


if __name__ == "__main__":
    main()
