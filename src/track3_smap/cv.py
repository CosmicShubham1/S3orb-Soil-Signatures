"""Track 3 --stage cv (DECISIONS.md 12 Dec 2026). Uses only training blocks; test cells are skipped entirely.

1. Drydowns for every training India cell and every SWIG cell, all years, five runs:
     primary       McColl rules, AM, stored flag == 0, gap > 6 days ends a drydown
     no_gap_limit  as primary, no gap rule                       (sensitivity)
     ignore_flag   as primary, any non-missing retrieval          (sensitivity)
     pm            as primary, PM overpass                        (sensitivity)
     shellito      CHIRPS rain-defined dry periods, AM, SMAP and CHIRPS to 2026-10-31 (sensitivity)
   Tiles are split into row strips handled by worker processes (each loads only its strip).
2. Per-cell features
     climate   aridity_index (Global AI v3), rain_mean_mm_yr and rain_month_cv (CHIRPS, full months
               2015-04 .. 2026-10), vwc_mean (mean AM vegetation_water_content, values 0-30)
     drydown   PRIMARY tau-only: tau_median, tau_iqr, n_kept (>= 3 kept drydowns needed)
     levels    sensitivity only: theta_w_median, dtheta_median (SMAP moisture levels may reflect the
               retrieval's soil-texture ancillary, so they would make the gain circular)
     targets   sand_pct, clay_pct (SoilGrids 2.0, 0-5 cm, cell means)
   Analysed cells (fixed rule): training cells with both targets, all climate features and a drydown
   summary in the run being analysed; the same cells are used for every feature set of that run.
3. Models: training-mean baseline and LightGBM (Track 1 settings, fixed); feature sets climate, drydown,
   both (= climate + tau), drydown_levels, both_levels; 5-fold CV by the folds fixed in split_cells.parquet; metrics on pooled out-of-fold predictions.
4. PRIMARY METRIC: gain = (both, tau only) - (climate only): R2 gain (headline) and MAE gain (= MAE_climate - MAE_both,
   positive = better), for sand % and clay %; 95 % CI from 2,000 block-bootstrap resamples (training blocks
   with replacement, seed 42, percentile), predictions fixed. Sensitivity gain: both_levels - climate.
5. Cross-scale (exploratory): per SWIG cell, median SWIG fit_S (1-D) and fit_S, fit_B (3-D) vs SMAP tau_median
   (primary run) and SoilGrids sand/clay; Spearman rho with n.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.track3_smap import common as C
from src.track3_smap import drydowns as D
from src.track3_smap import export_gee as X

RUNS = ["primary", "no_gap_limit", "ignore_flag", "pm", "shellito"]
CLIMATE = ["aridity_index", "rain_mean_mm_yr", "rain_month_cv", "vwc_mean"]
DRYDOWN = ["tau_median", "tau_iqr", "n_kept"]              # PRIMARY: tau-based only (DECISIONS 12 Dec 2026)
LEVELS = ["theta_w_median", "dtheta_median"]               # sensitivity only: moisture levels may carry the
                                                           # SMAP retrieval's soil-texture ancillary (circular)
SETS = {"climate": CLIMATE, "drydown": DRYDOWN, "both": CLIMATE + DRYDOWN,
        "drydown_levels": DRYDOWN + LEVELS, "both_levels": CLIMATE + DRYDOWN + LEVELS}
GAINS = {"primary_tau": ("lgbm_both", "lgbm_climate"),           # PRIMARY metric
         "levels_sensitivity": ("lgbm_both_levels", "lgbm_climate")}
TARGETS = ["sand_pct", "clay_pct"]
LGBM_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.8, random_state=C.SEED, deterministic=True,
                   force_row_wise=True, n_jobs=1, verbose=-1)   # = Track 1 (src/track1_swig/train_lgbm.py)
N_BOOT = 2000
OUT = C.RESULTS_SMAP


# ---------------------------------------------------------------- loading one strip of a region
def load_strip(folder, tag, kind, suffixes, i0, i1, cols=None):
    """Days (datetime64[D]) and suffix -> (n_days, i1-i0, w) for rows i0:i1 of a region (all columns or cols)."""
    man = X.read_manifest(folder)
    all_sfx = C.SMAP_BANDS if kind == "smap" else [C.CHIRPS_BAND]
    days, out = [], {s: [] for s in suffixes}
    for f in sorted(folder.glob(f"{tag}_{kind}_*.npz")):
        z = np.load(f); bands = [str(b) for b in z["bands"]]; data = z["data"]
        tmap = man[f.name]["index_time"]
        ids = sorted({X._split(b, all_sfx)[0] for b in bands}, key=lambda i: tmap[i])
        for i in ids:
            days.append(np.datetime64(dt.datetime.utcfromtimestamp(tmap[i] / 1000).date(), "D"))
            for s in suffixes:
                a = data[bands.index(f"{i}_{s}"), i0:i1]
                out[s].append(a if cols is None else a[:, cols])
    days = np.array(days)
    if len(np.unique(days)) != len(days):
        raise RuntimeError(f"{tag}/{kind}: duplicate days")
    return days, {k: np.stack(v) for k, v in out.items()}


def _climate(days, vwc_am, rdays, rain):
    """Climate features for one cell."""
    v = vwc_am[(vwc_am >= 0) & (vwc_am <= 30)]
    r = pd.Series(np.where(rain >= 0, rain, np.nan), index=pd.to_datetime(rdays))
    mon = r.resample("MS").sum(min_count=1)
    full = mon[(mon.index >= "2015-04-01") & (mon.index < "2026-11-01")]      # full months only
    clim = full.groupby(full.index.month).mean()
    return {"vwc_mean": float(v.mean()) if v.size else np.nan,
            "rain_mean_mm_yr": float(full.mean() * 12) if full.notna().sum() >= 12 else np.nan,
            "rain_month_cv": float(clim.std(ddof=0) / clim.mean()) if clim.notna().all() and clim.mean() > 0 else np.nan}


def strip_worker(args):
    """All five drydown runs and climate features for the requested cells of one strip."""
    folder, tag, i0, i1, cells, n_days_period, sh_end = args     # cells: list of (cell_id, i, j) inside the strip
    t0 = time.perf_counter()
    days, A = load_strip(folder, tag, "smap", C.SMAP_BANDS, i0, i1)
    rdays, R = load_strip(folder, tag, "chirps", [C.CHIRPS_BAND], i0, i1)
    st = X.load_static(folder, tag)
    rain = R[C.CHIRPS_BAND]
    sh_m = days <= np.datetime64(sh_end); sh_n = int((np.datetime64(sh_end) - days[0]).astype(int)) + 1
    summ, kept_rows = [], []
    for cid, i, j in cells:
        ii = i - i0
        g = lambda b: A[b][:, ii, j]
        base = {"cell_id": cid, "sand_pct": float(st["sand_pct"][i, j]), "clay_pct": float(st["clay_pct"][i, j]),
                "aridity_index": float(st["aridity_index"][i, j]), **_climate(days, g("vegetation_water_content_am"), rdays, rain[:, ii, j])}
        for run in RUNS:
            rng = np.random.default_rng([C.SEED, cid])              # reproducible per cell, independent of order
            if run == "shellito":
                recs, nv, nt = D.pixel_drydowns_shellito(days[sh_m], g("soil_moisture_am")[sh_m], g("retrieval_qual_flag_am")[sh_m],
                                                         g("vegetation_water_content_am")[sh_m], rdays, rain[:, ii, j], sh_n, rng)
            else:
                sfx = "pm" if run == "pm" else "am"
                kw = {"max_gap": None} if run == "no_gap_limit" else ({"ignore_flag": True} if run == "ignore_flag" else {})
                recs, nv, nt = D.pixel_drydowns(days, g(f"soil_moisture_{sfx}"), g(f"retrieval_qual_flag_{sfx}"),
                                                g(f"vegetation_water_content_{sfx}"), n_days_period, rng, **kw)
            s = D.pixel_summary(recs)
            status = pd.Series([r["status"] for r in recs]).value_counts().to_dict() if recs else {}
            summ.append({**base, "run": run, "n_valid": nv, "n_after_thinning": nt, **s,
                         "n_theta_w_fixed": int(sum(r["theta_w_fixed"] for r in recs if r["status"] == "kept")),
                         **{f"status_{k}": v for k, v in status.items()}})
            if run == "primary":
                kept_rows += [{"cell_id": cid, **r} for r in recs if r["status"] == "kept"]
    return summ, kept_rows, time.perf_counter() - t0


CKPT = C.PROCESSED / "cv_strips"     # one file pair per finished strip; lets an interrupted cv run resume


def _settings_fingerprint(n_days_period: int, strip_rows: int) -> dict:
    """Everything that changes a strip's result. A resume is refused if any of it differs."""
    import hashlib
    from src.track3_smap.split import SPLIT_FILE
    code = "".join(Path(m.__file__).read_text(encoding="utf-8") for m in (D, X)) + Path(__file__).read_text(encoding="utf-8").split("# ---------------------------------------------------------------- models")[0]
    return {"runs": RUNS, "n_days_period": n_days_period, "strip_rows": strip_rows, "shellito_end": str(C.SHELLITO_END),
            "seed": C.SEED, "split_sha256": hashlib.sha256(SPLIT_FILE.read_bytes()).hexdigest(),
            "drydown_code_sha256": hashlib.sha256(code.encode()).hexdigest()}


def drydown_tables(cells: pd.DataFrame, folder, n_days_period: int, workers: int, strip_rows: int = 24, ckpt=None):
    """Run strip_worker over all cells (columns tag, i, j, cell_id). Returns (summary table, kept drydowns).
    With ckpt (a folder), each finished strip is saved there at once and strips already saved are skipped, so an
    interrupted run resumes where it stopped; ckpt/SETTINGS.json must match the current settings or it stops."""
    tasks = []
    for tag, g in cells.groupby("tag"):
        for i0 in range(int(g.i.min()), int(g.i.max()) + 1, strip_rows):
            sub = g[(g.i >= i0) & (g.i < i0 + strip_rows)]
            if len(sub):
                tasks.append((folder, tag, i0, i0 + strip_rows, list(zip(sub.cell_id, sub.i, sub.j)),
                              n_days_period, str(C.SHELLITO_END)))
    key = lambda tk: f"{tk[1]}_{tk[2]:05d}"
    todo = tasks
    if ckpt is not None:
        ckpt.mkdir(parents=True, exist_ok=True)
        fp = {**_settings_fingerprint(n_days_period, strip_rows), "strips": sorted(key(tk) for tk in tasks)}
        sf = ckpt / "SETTINGS.json"
        if sf.exists():
            old = json.loads(sf.read_text())
            if old != fp:
                diff = [k for k in fp if old.get(k) != fp[k]]
                raise SystemExit(f"STOP: {ckpt} holds strips made with different settings ({diff}). "
                                 "Move that folder aside (do not mix runs), then start again.")
        else:
            sf.write_text(json.dumps(fp, indent=1))
        todo = [tk for tk in tasks if not (ckpt / f"{key(tk)}_summary.parquet").exists()]
    print(f"  {len(tasks)} strips ({len(tasks) - len(todo)} already done), {len(cells)} cells, {workers} workers")
    mem_s, mem_k, done_mem = [], [], {}
    t0 = time.perf_counter()

    def save(tk, s, kr, sec, k):
        if ckpt is None:
            done_mem[key(tk)] = (s, kr)
        else:                                   # kept first, summary last: the summary file marks the strip done
            if kr:
                pd.DataFrame(kr).to_parquet(ckpt / f"{key(tk)}_kept.parquet.tmp", index=False)
                os.replace(ckpt / f"{key(tk)}_kept.parquet.tmp", ckpt / f"{key(tk)}_kept.parquet")
            pd.DataFrame(s).to_parquet(ckpt / f"{key(tk)}_summary.parquet.tmp", index=False)
            os.replace(ckpt / f"{key(tk)}_summary.parquet.tmp", ckpt / f"{key(tk)}_summary.parquet")
        if True:                                # few, long strips: report each one
            print(f"  strip {k}/{len(todo)} of this run done ({key(tk)}, {sec:.0f} s; elapsed {(time.perf_counter() - t0) / 60:.1f} min)", flush=True)

    if workers <= 1:
        for k, tk in enumerate(todo, 1):
            save(tk, *strip_worker(tk), k)
    else:
        from concurrent.futures import as_completed
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(strip_worker, tk): tk for tk in todo}
            for k, f in enumerate(as_completed(futs), 1):
                save(futs[f], *f.result(), k)
    if ckpt is None:                            # assemble in task order (completion order varies with workers)
        for tk in tasks:
            mem_s.extend(done_mem[key(tk)][0]); mem_k.extend(done_mem[key(tk)][1])
    else:                                       # rebuild the full tables from all saved strips, in task order
        for tk in tasks:
            mem_s.extend(pd.read_parquet(ckpt / f"{key(tk)}_summary.parquet").to_dict("records"))
            kf = ckpt / f"{key(tk)}_kept.parquet"
            if kf.exists():
                mem_k.extend(pd.read_parquet(kf).to_dict("records"))
    summ = pd.DataFrame(mem_s)
    for c in DRYDOWN + LEVELS:                             # columns exist even if no cell reached 3 drydowns
        if c not in summ:
            summ[c] = np.nan
    return summ, pd.DataFrame(mem_k)


def stage_cv_progress():
    """Read-only: strips finished vs planned, from data/processed/track3/cv_strips/."""
    for name, d in (("India training cells", CKPT / "india"), ("SWIG cells", CKPT / "swig"), ("Test cells", CKPT / "test")):
        sf = d / "SETTINGS.json"
        if not sf.exists():
            print(f"{name}: not started"); continue
        strips = json.loads(sf.read_text())["strips"]
        done = [d / f"{s}_summary.parquet" for s in strips if (d / f"{s}_summary.parquet").exists()]
        line = f"{name}: {len(done)} of {len(strips)} strips done ({100 * len(done) / len(strips):.1f} %)"
        if done:
            ts = sorted(f.stat().st_mtime for f in done)
            line += f"; last finished {dt.datetime.fromtimestamp(ts[-1]):%Y-%m-%d %H:%M}"
            if len(ts) >= 2 and len(done) < len(strips):
                rate = (ts[-1] - ts[0]) / (len(ts) - 1)
                line += f"; about {rate * (len(strips) - len(done)) / 3600:.1f} h left at the recent rate (rough)"
        print(line)
    for f in ("cell_features_cv.parquet",):
        print(f"{f}: {'written (drydown step finished)' if (C.PROCESSED / f).exists() else 'not yet'}")
    print(f"gain_cv.csv: {'written (cv stage finished)' if (OUT / 'gain_cv.csv').exists() else 'not yet'}")


# ---------------------------------------------------------------- models
TARGET_NODATA_MAX = -9000.0          # export writes SoilGrids no-data as -9999 (C.NODATA_F): <= -9000 -> missing target
RANGES = {"sand_pct": (0.0, 100.0), "clay_pct": (0.0, 100.0),            # percent
          "aridity_index": (0.0, 100.0),                                  # P/PET, >= 0 (India max about 6)
          "rain_mean_mm_yr": (0.0, 15000.0),                              # above the wettest place on Earth (~11,900)
          "rain_month_cv": (0.0, 11 ** 0.5),                              # population CV of 12 non-negative values <= sqrt(11)
          "vwc_mean": (0.0, 30.0)}                                        # kg/m2, the 0-30 filter used in _climate


def clean_and_check(feat: pd.DataFrame, where: str) -> tuple[pd.DataFrame, int]:
    """(DECISIONS 13 Dec 2026) Targets <= -9000 (SoilGrids no-data) become missing, so the pre-set rule 'both targets
    present' drops those cells. Then a HARD STOP if any non-missing target or climate feature is non-finite or outside
    its physical range. Used by --stage cv (training cells, SWIG cells) and must be used by --stage test."""
    f = feat.copy()
    nod = (f["sand_pct"] <= TARGET_NODATA_MAX) | (f["clay_pct"] <= TARGET_NODATA_MAX)
    f.loc[nod, TARGETS] = np.nan
    n_cells = int(f.loc[nod, "cell_id"].nunique())
    bad = {}
    for c, (lo, hi) in RANGES.items():
        v = f[c]
        b = v.notna() & ~(np.isfinite(v) & (v >= lo) & (v <= hi))
        if b.any():
            bad[c] = (int(b.sum()), float(v[b].min()), float(v[b].max()))
    if bad:
        raise SystemExit(f"STOP ({where}): values outside physical range {bad}. Nothing modelled.")
    print(f"  [{where}] SoilGrids no-data -> missing targets in {n_cells} cells; all targets and climate features in range")
    return f, n_cells


def cv_predict(df: pd.DataFrame, feats, target: str, model: str):
    """Pooled out-of-fold predictions over the 5 fixed folds."""
    import lightgbm as lgb                                  # imported here: lightgbm before sklearn (Windows)
    pred = np.full(len(df), np.nan); info = []
    for f in range(5):
        tr, te = df.fold.values != f, df.fold.values == f
        if not te.any():                                   # no analysed cell in this fold: nothing to predict
            info.append({"fold": f, "n_train": int(tr.sum()), "n_test": 0, "n_trees": 0, "seconds": 0.0}); continue
        t0 = time.perf_counter()
        if model == "baseline":
            pred[te] = df.loc[tr, target].mean(); n_trees = 0
        else:
            est = lgb.LGBMRegressor(**LGBM_PARAMS).fit(df.loc[tr, feats].values, df.loc[tr, target].values)
            pred[te] = est.predict(df.loc[te, feats].values); n_trees = est.booster_.num_trees()
        info.append({"fold": f, "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_trees": n_trees,
                     "seconds": round(time.perf_counter() - t0, 3)})
    return pred, info


def r2_mae(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2), np.mean(np.abs(y - p))


def block_bootstrap(df: pd.DataFrame, preds: dict, target: str, rng):
    """Bootstrap of R2/MAE for each prediction column and of the gain (both - climate), resampling blocks."""
    blocks = df.block.values; ub = np.unique(blocks)
    idx_by_b = {b: np.nonzero(blocks == b)[0] for b in ub}
    y = df[target].values
    res = {k: [] for k in preds}; gr = {g: [] for g in GAINS}; gm = {g: [] for g in GAINS}
    for _ in range(N_BOOT):
        pick = rng.choice(ub, size=len(ub), replace=True)
        ix = np.concatenate([idx_by_b[b] for b in pick])
        m = {k: r2_mae(y[ix], p[ix]) for k, p in preds.items()}
        for k in preds:
            res[k].append(m[k])
        for gname, (a, b) in GAINS.items():
            gr[gname].append(m[a][0] - m[b][0]); gm[gname].append(m[b][1] - m[a][1])
    # nanpercentile: a resample whose cells all share one target value has undefined R2; it is skipped (identical to
    # percentile when no resample is undefined, as in the CV run). Test blocks with very few cells make this possible.
    ci = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    return ({k: {"r2_ci": ci([a for a, _ in v]), "mae_ci": ci([b for _, b in v])} for k, v in res.items()},
            {g: ci(v) for g, v in gr.items()}, {g: ci(v) for g, v in gm.items()})


def run_models(feat: pd.DataFrame, run: str):
    """CV for one drydown run on its analysed cells. Returns (metrics rows, gain rows, predictions, model info)."""
    need = TARGETS + CLIMATE + DRYDOWN + LEVELS
    df = feat[(feat.run == run)].dropna(subset=need).reset_index(drop=True)
    if df.fold.nunique() < 2:                              # cannot cross-validate: report, do not crash
        print(f"  run {run}: {len(df)} analysed cells in {df.fold.nunique()} folds -> no models")
        return [], [{"run": run, "gain_type": g, "target": t, "n_cells": len(df), "n_blocks": df.block.nunique()}
                    for t in TARGETS for g in GAINS], \
            df[["cell_id", "block", "fold"] + TARGETS].copy(), []
    rows, gains, info = [], [], []
    pred_tab = df[["cell_id", "block", "fold"] + TARGETS].copy()
    for target in TARGETS:
        preds = {}
        p, inf = cv_predict(df, [], target, "baseline"); preds["baseline"] = p
        info += [{"run": run, "target": target, "model": "baseline", **i} for i in inf]
        for sname, fs in SETS.items():
            p, inf = cv_predict(df, fs, target, "lgbm"); preds[f"lgbm_{sname}"] = p
            info += [{"run": run, "target": target, "model": f"lgbm_{sname}", **i} for i in inf]
        for k, p in preds.items():
            pred_tab[f"{target}__{k}"] = p
        y = df[target].values
        boot, g_r2, g_mae = block_bootstrap(df, preds, target, np.random.default_rng(C.SEED))
        for k, p in preds.items():
            r2, mae = r2_mae(y, p)
            rows.append({"run": run, "target": target, "model": k, "n_cells": len(df), "n_blocks": df.block.nunique(),
                         "r2": r2, "r2_ci_lo": boot[k]["r2_ci"][0], "r2_ci_hi": boot[k]["r2_ci"][1],
                         "mae": mae, "mae_ci_lo": boot[k]["mae_ci"][0], "mae_ci_hi": boot[k]["mae_ci"][1]})
        for gname, (a, b) in GAINS.items():
            r2c, maec = r2_mae(y, preds[b]); r2b, maeb = r2_mae(y, preds[a])
            gains.append({"run": run, "gain_type": gname, "target": target, "n_cells": len(df), "n_blocks": df.block.nunique(),
                          "model_with": a, "r2_climate": r2c, "r2_both": r2b, "gain_r2": r2b - r2c,
                          "gain_r2_ci_lo": g_r2[gname][0], "gain_r2_ci_hi": g_r2[gname][1],
                          "mae_climate": maec, "mae_both": maeb, "gain_mae": maec - maeb,
                          "gain_mae_ci_lo": g_mae[gname][0], "gain_mae_ci_hi": g_mae[gname][1], "n_boot": N_BOOT})
    return rows, gains, pred_tab, info


# ---------------------------------------------------------------- cross-scale (exploratory)
def cross_scale(swig_summ: pd.DataFrame, swig_cells: pd.DataFrame, grid) -> pd.DataFrame:
    from scipy.stats import spearmanr
    cur = pd.read_parquet(C.DATA_PROCESSED / "swig_curves_flagged.parquet")[["curve_id", "loc_n_sites_in_block", "lat", "lon"]].drop_duplicates("curve_id")
    s = swig_summ[swig_summ.run == "primary"].merge(swig_cells.reset_index().rename(columns={"index": "cell_id"}), on="cell_id")
    rows = []
    for g, feats in (("1D", ["fit_S"]), ("3D", ["fit_S", "fit_B"])):
        f = pd.read_parquet(C.DATA_PROCESSED / f"swig_features_{g}.parquet")[["curve_id"] + feats].merge(cur, on="curve_id")
        f = f[(f.loc_n_sites_in_block == 1) & f.lat.notna()]
        f["row"] = grid.row(f.lat); f["col"] = grid.col(f.lon)
        med = f.groupby(["row", "col"])[feats].median().reset_index()
        m = med.merge(s, on=["row", "col"])
        for feat in feats:
            for x in ("tau_median", "sand_pct", "clay_pct"):
                ok = m[[feat, x]].dropna()
                if len(ok) >= 3:
                    rho, p = spearmanr(ok[feat], ok[x])
                else:
                    rho, p = np.nan, np.nan
                rows.append({"group": g, "swig_feature": feat, "smap_or_soilgrids": x, "n_cells": len(ok), "spearman_rho": rho, "p": p})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def figures(metrics: pd.DataFrame, gains: pd.DataFrame, feat: pd.DataFrame, cells: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # gain with CI per run
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, t in zip(axes, TARGETS):
        y = np.arange(len(RUNS))[::-1]
        for gname, off, col, mfc, lab in (("primary_tau", 0.12, "#257de0", "#257de0", "climate + τ (PRIMARY)"),
                                          ("levels_sensitivity", -0.12, "#f47230", "white", "climate + τ + levels (sensitivity)")):
            g = gains[(gains.target == t) & (gains.gain_type == gname)].set_index("run").reindex(RUNS)
            ax.errorbar(g.gain_r2, y + off, xerr=[g.gain_r2 - g.gain_r2_ci_lo, g.gain_r2_ci_hi - g.gain_r2], fmt="o",
                        color=col, ecolor=col, mfc=mfc, capsize=4, ms=8, label=lab)
        g = gains[(gains.target == t) & (gains.gain_type == "primary_tau")].set_index("run").reindex(RUNS)
        ax.axvline(0, color="#8c8c8c", lw=1)
        ax.set_yticks(y); ax.set_yticklabels([f"{r} (n={int(n)})" for r, n in zip(RUNS, g.n_cells.fillna(0))])
        ax.set_xlabel("R² gain: (drydown + climate) − (climate only)")
        ax.set_title(f"{t.replace('_pct', ' %')}: gain with 95 % block-bootstrap CI (CV)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=10, frameon=False)   # above the panels: hides no point
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES / f"track3_gain_cv.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    # tau map (primary, training cells)
    p = feat[feat.run == "primary"]                       # feat already carries lon/lat (merged in stage_cv)
    fig, ax = plt.subplots(figsize=(8, 8.5))
    sc = ax.scatter(p.lon, p.lat, c=p.tau_median, s=0.8, marker="s", linewidths=0, cmap="Blues",
                    vmin=np.nanpercentile(p.tau_median, 2), vmax=np.nanpercentile(p.tau_median, 98))
    fig.colorbar(sc, ax=ax, label="median drydown τ (days)", shrink=0.7)
    ax.set_aspect("equal"); ax.set_xlabel("longitude (°E)"); ax.set_ylabel("latitude (°N)")
    ax.set_title(f"Median τ per SMAP cell, training blocks (primary rules)\n{int(p.tau_median.notna().sum())} of {len(p)} cells with ≥ 3 kept drydowns")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES / f"track3_tau_map_cv.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)


# ---------------------------------------------------------------- stage
def stage_cv(cmd: str, workers: int):
    from src.track3_smap.split import SPLIT_FILE, plan_and_grid
    if not SPLIT_FILE.exists():
        raise SystemExit("STOP: run --stage split first (test blocks are fixed before any feature)")
    plan, grid = plan_and_grid()
    allc = pd.read_parquet(SPLIT_FILE)
    allc["cell_id"] = np.arange(len(allc))
    cells = allc[allc.split == "train"].reset_index(drop=True)      # test cells are never loaded here
    start = dt.date.fromisoformat(plan["start"]); s_end = dt.date.fromisoformat(plan["smap_end_incl"])
    n_days = (s_end - start).days + 1
    print(f"[drydowns] training cells {len(cells)} of {len(allc)}; period {start} to {s_end} ({n_days} days)")
    t0 = time.perf_counter()
    summ, kept = drydown_tables(cells, C.CHUNKS, n_days, workers, ckpt=CKPT / "india")
    t_dd = time.perf_counter() - t0
    feat = summ.merge(cells[["cell_id", "block", "fold", "lon", "lat"]], on="cell_id")
    feat, n_nodata = clean_and_check(feat, "training cells")
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    feat.to_parquet(C.PROCESSED / "cell_features_cv.parquet", index=False)
    kept.to_parquet(C.PROCESSED / "drydowns_primary_cv.parquet", index=False)
    # SWIG cells (exploratory)
    sc = pd.DataFrame(plan["swig_cells"], columns=["row", "col"])
    sw = pd.DataFrame({"tag": "swig", "i": 0, "j": np.arange(len(sc)), "cell_id": 10_000_000 + np.arange(len(sc))})
    ssum, _ = drydown_tables(sw, C.CHUNKS, n_days, 1, ckpt=CKPT / "swig")
    ssum["cell_id"] -= 10_000_000
    ssum, _ = clean_and_check(ssum, "SWIG cells")
    ssum.to_parquet(C.PROCESSED / "swig_cell_features.parquet", index=False)
    print(f"[models]")
    t1 = time.perf_counter()
    M, G, P, I = [], [], [], []
    for run in RUNS:
        m, g, p, i = run_models(feat, run); M += m; G += g; I += i
        p.insert(0, "run", run); P.append(p)
    t_models = time.perf_counter() - t1
    metrics, gains, info = pd.DataFrame(M), pd.DataFrame(G), pd.DataFrame(I)
    OUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUT / "metrics_cv.csv", index=False); gains.to_csv(OUT / "gain_cv.csv", index=False)
    pd.concat(P).to_parquet(OUT / "predictions_cv.parquet", index=False); info.to_csv(OUT / "model_info_cv.csv", index=False)
    xs = cross_scale(ssum, sc, grid); xs.to_csv(OUT / "cross_scale_swig.csv", index=False)
    figures(metrics, gains, feat, cells)
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(gains.to_string(index=False)); print(xs.to_string(index=False))
    # RESULTS.md rows
    pr = feat[feat.run == "primary"]
    kept_n = int(kept.shape[0]); fixed_n = int(kept["theta_w_fixed"].sum()) if kept_n else 0
    rows = [("CV drydowns, primary run (training cells): cells with >= 3 kept drydowns / training cells; kept drydowns; theta_w fixed (count, share)",
             f"{int(pr.tau_median.notna().sum())} / {len(pr)}; {kept_n}; {fixed_n}, {fixed_n / kept_n if kept_n else float('nan'):.4f}",
             "data/processed/track3/cell_features_cv.parquet, drydowns_primary_cv.parquet", cmd)]
    for g in gains.itertuples():
        if not np.isfinite(getattr(g, "gain_r2", np.nan)):
            rows.append((f"CV gain {g.gain_type} {g.target} ({g.run})", f"not computed: {g.n_cells} analysed cells", "results/track3_smap/gain_cv.csv", cmd)); continue
        rows.append((f"CV gain {g.gain_type}{' (PRIMARY)' if g.gain_type == 'primary_tau' and g.run == 'primary' else ''} {g.target} ({g.run}; n = {g.n_cells} cells, {g.n_blocks} blocks): R² climate / with drydown; R² gain [95 % CI]; MAE gain [95 % CI]",
                     f"{g.r2_climate:.3f} / {g.r2_both:.3f}; {g.gain_r2:+.3f} [{g.gain_r2_ci_lo:+.3f}, {g.gain_r2_ci_hi:+.3f}]; "
                     f"{g.gain_mae:+.2f} [{g.gain_mae_ci_lo:+.2f}, {g.gain_mae_ci_hi:+.2f}]", "results/track3_smap/gain_cv.csv", cmd))
    for t in TARGETS:
        mm = metrics[(metrics.run == "primary") & (metrics.target == t)].set_index("model")
        if len(mm):
            rows.append((f"CV {t} primary run: R² baseline / climate / drydown (τ) / both (climate + τ) / drydown_levels / both_levels",
                         " / ".join(f"{mm.loc[k, 'r2']:.3f}" for k in ("baseline", "lgbm_climate", "lgbm_drydown", "lgbm_both",
                                                                         "lgbm_drydown_levels", "lgbm_both_levels")),
                         "results/track3_smap/metrics_cv.csv", cmd))
    for x in xs.itertuples():
        rows.append((f"Cross-scale (exploratory) {x.group} median SWIG {x.swig_feature} vs {x.smap_or_soilgrids}: Spearman rho (p), n cells",
                     f"{x.spearman_rho:.3f} ({x.p:.3f}), {x.n_cells}", "results/track3_smap/cross_scale_swig.csv", cmd))
    rows.insert(0, ("CV training cells with SoilGrids no-data (sand = clay = -9999) set to missing targets (excluded by the both-targets rule)",
                    f"{n_nodata} of {len(cells)}", "data/processed/track3/cell_features_cv.parquet", cmd))
    rows.append(("Track 3 CV run time in this run (local laptop, 8 logical CPUs): drydown step (workers; strips already in cv_strips/ are reused, not recomputed) / models",
                 f"{t_dd / 60:.1f} min ({workers}) / {t_models / 60:.1f} min",
                 "console log", cmd))
    C.add_results_rows("Track 3 CV, corrected run (training blocks only; no-data fix 13 Dec 2026)", rows)
    print("cv stage finished")
