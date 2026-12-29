"""Build step 1 for the S3orb Soil Advisor app (run once, offline; reads research outputs, writes only into app/).

What it does
1. Loads the saved Track 3 cell features (primary run) for training cells and test cells.
2. Applies the research cleaning (src/track3_smap/cv.clean_and_check: SoilGrids no-data -> missing target, range checks).
3. Trains the FROZEN final model of the research test stage: LightGBM (cv.LGBM_PARAMS, 300 trees) on feature set
   "both" = climate + tau (aridity, rain mean, rain seasonality, vegetation water content, tau median, tau IQR,
   number of kept drydowns), on ALL analysed training cells, exactly as src/track3_smap/test.py final_models().
4. CHECK: its predictions on the analysed test cells must equal the saved research predictions
   (results/track3_smap/predictions_test.parquet, columns *__lgbm_both) to 1e-9. Otherwise it stops.
5. Saves the two boosters (app/models/), a model card (app/models/model_info.json, with the research test MAE as the
   typical error), and one cell table for the app (app/data/cells.parquet): every SMAP cell over India with
   lat/lon, split, SoilGrids sand/clay (0-5 cm), aridity, tau, number of drydowns and the model estimate
   (only where >= 3 kept drydowns, the research rule).

Nothing in data/, results/, src/ or reports/ is changed.
Run:  .venv-track3\\python.exe -m app.build.train_app_model      (from the project root)
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import lightgbm as lgb                       # lightgbm before sklearn (Windows), as in the research code
import numpy as np
import pandas as pd

from src.track3_smap import common as C
from src.track3_smap import cv as V

APP = Path(__file__).resolve().parents[1]
RUN = "primary"
FEATS = V.SETS["both"]                       # climate + tau (primary, tau-only feature set)
NEED = V.TARGETS + V.CLIMATE + V.DRYDOWN + V.LEVELS   # same row filter as test.py final_models()


def main():
    (APP / "models").mkdir(exist_ok=True)
    train_all, _ = V.clean_and_check(pd.read_parquet(C.PROCESSED / "cell_features_cv.parquet"), "app: training cells")
    test_all, _ = V.clean_and_check(pd.read_parquet(C.PROCESSED / "cell_features_test.parquet"), "app: test cells")
    tr = train_all[train_all.run == RUN].dropna(subset=NEED).reset_index(drop=True)
    te = test_all[test_all.run == RUN].dropna(subset=NEED).reset_index(drop=True)
    saved = pd.read_parquet(C.RESULTS_SMAP / "predictions_test.parquet")
    saved = saved[saved.run == RUN].set_index("cell_id")
    metrics = pd.read_csv(C.RESULTS_SMAP / "metrics_test.csv")

    boosters, card = {}, {"feature_set": "climate + tau (research feature set 'both', primary run)",
                          "features": FEATS, "params": {k: v for k, v in V.LGBM_PARAMS.items()},
                          "n_train_cells": int(len(tr)), "n_test_cells": int(len(te)), "targets": {}}
    for target in V.TARGETS:
        t0 = time.perf_counter()
        est = lgb.LGBMRegressor(**V.LGBM_PARAMS).fit(tr[FEATS].values, tr[target].values)
        secs = time.perf_counter() - t0
        p = est.predict(te[FEATS].values)
        ref = saved.loc[te.cell_id, f"{target}__lgbm_both"].values
        diff = float(np.max(np.abs(p - ref)))
        if diff > 1e-9:
            raise SystemExit(f"STOP: app model differs from the research test model for {target} (max diff {diff})")
        m = metrics[(metrics.run == RUN) & (metrics.target == target) & (metrics.model == "lgbm_both")].iloc[0]
        mc = metrics[(metrics.run == RUN) & (metrics.target == target) & (metrics.model == "lgbm_climate")].iloc[0]
        est.booster_.save_model(str(APP / "models" / f"lgbm_{target}.txt"))
        boosters[target] = est
        card["targets"][target] = {"test_mae": float(m.mae), "test_r2": float(m.r2), "test_mae_climate_only": float(mc.mae),
                                   "test_r2_climate_only": float(mc.r2), "n_trees": est.booster_.num_trees(),
                                   "train_seconds": round(secs, 3), "max_abs_diff_vs_research_test_predictions": diff}
        print(f"  {target}: matches research test predictions (max diff {diff:.2e}); test MAE {m.mae:.2f} pp")
    card.update(hardware=f"{platform.processor() or platform.machine()} ({platform.system()}), n_jobs=1",
                source="results/track3_smap/metrics_test.csv (run primary, model lgbm_both / lgbm_climate)",
                built=time.strftime("%Y-%m-%d %H:%M"))
    (APP / "models" / "model_info.json").write_text(json.dumps(card, indent=2))

    # ---- one table of all SMAP cells over India for the map lookup
    split = pd.read_parquet(C.PROCESSED / "split_cells.parquet").reset_index().rename(columns={"index": "cell_id"})
    keep = ["cell_id", "sand_pct", "clay_pct", "aridity_index", "rain_mean_mm_yr", "rain_month_cv", "vwc_mean",
            "tau_median", "tau_iqr", "n_kept"]
    f = pd.concat([train_all[train_all.run == RUN][keep + ["lon", "lat"]],
                   test_all[test_all.run == RUN][keep + ["lon", "lat"]]])
    cells = split[["cell_id", "lon", "lat", "split"]].merge(f, on="cell_id", how="left", suffixes=("", "_feat"))
    has = cells.lon_feat.notna()                    # check: cell_id = row of split_cells (same coordinates)
    if not (np.allclose(cells.loc[has, "lon"], cells.loc[has, "lon_feat"]) and
            np.allclose(cells.loc[has, "lat"], cells.loc[has, "lat_feat"])):
        raise SystemExit("STOP: cell_id does not match split_cells row order")
    cells = cells.drop(columns=["lon_feat", "lat_feat"])
    ok = cells[FEATS].notna().all(axis=1) & (cells.n_kept >= 3)
    for target in V.TARGETS:
        cells[f"est_{target}"] = np.nan
        cells.loc[ok, f"est_{target}"] = boosters[target].predict(cells.loc[ok, FEATS].values)
    cells["estimate_in_training"] = ok & (cells.split == "train")   # in-sample cells: shown with a note
    cells.to_parquet(APP / "data" / "cells.parquet", index=False)
    print(f"  cells: {len(cells)}; with >= 3 drydowns and all features: {int(ok.sum())}")


if __name__ == "__main__":
    main()
