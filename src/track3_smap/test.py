"""Track 3 --stage test: the single held-out evaluation (DECISIONS.md 12-13 Dec 2026). Run ONCE, after the CV review.

1. Drydowns for the test cells (22 test blocks of split_cells.parquet), with exactly the cv code
   (cv.drydown_tables / strip_worker: five runs, same quality filter, thinning, fit and seeds), checkpointed per strip
   in data/processed/track3/cv_strips/test/ (resumable; a settings change stops the resume).
2. cv.clean_and_check() on test cells and again on the saved training features (SoilGrids no-data -> missing target;
   hard range check on targets and climate features).
3. Final models: for every run, training-mean baseline and LightGBM (frozen Track 1 settings, cv.LGBM_PARAMS) on
   feature sets climate / drydown / both / drydown_levels / both_levels, trained on ALL analysed training cells
   (the five CV folds together), then predicting the analysed test cells once.
4. Gains on test: PRIMARY = both - climate (tau only); sensitivity = both_levels - climate; R2 (headline) and MAE,
   95 % CI from 2,000 block-bootstrap resamples of the TEST blocks (seed 42, percentile). The CI is optimistic: the
   models are trained once and not refitted per resample, so training-set variability is not included; and there
   are only 22 test blocks.
5. Outputs: results/track3_smap/{metrics,gain,predictions,model_info}_test.*, figures track3_gain_test and
   track3_cv_vs_test (PNG + PDF), RESULTS.md rows, and results/track3_smap/TEST_DONE.json written last.
   If TEST_DONE.json exists the stage refuses to run again (the test set is used once).
"""
from __future__ import annotations

import datetime as dt
import json
import time

import numpy as np
import pandas as pd

from src.track3_smap import common as C
from src.track3_smap import cv as V

OUT = C.RESULTS_SMAP
DONE = OUT / "TEST_DONE.json"
CKPT_TEST = V.CKPT / "test"
NEED = V.TARGETS + V.CLIMATE + V.DRYDOWN + V.LEVELS


def final_models(train: pd.DataFrame, test: pd.DataFrame, run: str):
    """Fit on all analysed training cells of one run, predict its analysed test cells once."""
    import lightgbm as lgb                                  # imported here: lightgbm before sklearn (Windows)
    tr = train[train.run == run].dropna(subset=NEED).reset_index(drop=True)
    te = test[test.run == run].dropna(subset=NEED).reset_index(drop=True)
    rows, gains, info = [], [], []
    pred_tab = te[["cell_id", "block"] + V.TARGETS].copy()
    if len(tr) == 0 or te.block.nunique() < 2:
        print(f"  run {run}: {len(tr)} training / {len(te)} test cells in {te.block.nunique()} blocks -> not evaluated")
        return [], [{"run": run, "gain_type": g, "target": t, "n_train": len(tr), "n_test": len(te),
                     "n_test_blocks": te.block.nunique()} for t in V.TARGETS for g in V.GAINS], pred_tab, []
    for target in V.TARGETS:
        preds = {"baseline": np.full(len(te), tr[target].mean())}
        info.append({"run": run, "target": target, "model": "baseline", "n_train": len(tr), "n_test": len(te),
                     "n_trees": 0, "seconds": 0.0})
        for sname, fs in V.SETS.items():
            t0 = time.perf_counter()
            est = lgb.LGBMRegressor(**V.LGBM_PARAMS).fit(tr[fs].values, tr[target].values)
            preds[f"lgbm_{sname}"] = est.predict(te[fs].values)
            info.append({"run": run, "target": target, "model": f"lgbm_{sname}", "n_train": len(tr), "n_test": len(te),
                         "n_trees": est.booster_.num_trees(), "seconds": round(time.perf_counter() - t0, 3)})
        for k, p in preds.items():
            pred_tab[f"{target}__{k}"] = p
        y = te[target].values
        boot, g_r2, g_mae = V.block_bootstrap(te, preds, target, np.random.default_rng(C.SEED))
        for k, p in preds.items():
            r2, mae = V.r2_mae(y, p)
            rows.append({"run": run, "target": target, "model": k, "n_train": len(tr), "n_test": len(te),
                         "n_test_blocks": te.block.nunique(), "r2": r2, "r2_ci_lo": boot[k]["r2_ci"][0],
                         "r2_ci_hi": boot[k]["r2_ci"][1], "mae": mae, "mae_ci_lo": boot[k]["mae_ci"][0],
                         "mae_ci_hi": boot[k]["mae_ci"][1]})
        for gname, (a, b) in V.GAINS.items():
            r2c, maec = V.r2_mae(y, preds[b]); r2b, maeb = V.r2_mae(y, preds[a])
            gains.append({"run": run, "gain_type": gname, "target": target, "n_train": len(tr), "n_test": len(te),
                          "n_test_blocks": te.block.nunique(), "model_with": a, "r2_climate": r2c, "r2_both": r2b,
                          "gain_r2": r2b - r2c, "gain_r2_ci_lo": g_r2[gname][0], "gain_r2_ci_hi": g_r2[gname][1],
                          "mae_climate": maec, "mae_both": maeb, "gain_mae": maec - maeb,
                          "gain_mae_ci_lo": g_mae[gname][0], "gain_mae_ci_hi": g_mae[gname][1], "n_boot": V.N_BOOT})
    return rows, gains, pred_tab, info


def figures(gains_test: pd.DataFrame, gains_cv: pd.DataFrame | None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = V.RUNS
    # (1) test gains, same layout as the CV plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, t in zip(axes, V.TARGETS):
        y = np.arange(len(runs))[::-1]
        for gname, off, col, mfc, lab in (("primary_tau", 0.12, "#257de0", "#257de0", "climate + τ (PRIMARY)"),
                                          ("levels_sensitivity", -0.12, "#f47230", "white", "climate + τ + levels (sensitivity)")):
            g = gains_test[(gains_test.target == t) & (gains_test.gain_type == gname)].set_index("run").reindex(runs)
            ax.errorbar(g.gain_r2, y + off, xerr=[g.gain_r2 - g.gain_r2_ci_lo, g.gain_r2_ci_hi - g.gain_r2], fmt="o",
                        color=col, ecolor=col, mfc=mfc, capsize=4, ms=8, label=lab)
        g = gains_test[(gains_test.target == t) & (gains_test.gain_type == "primary_tau")].set_index("run").reindex(runs)
        ax.axvline(0, color="#8c8c8c", lw=1)
        ax.set_yticks(y); ax.set_yticklabels([f"{r} (n={int(n)}, {int(b)} blocks)" for r, n, b in
                                              zip(runs, g.n_test.fillna(0), g.n_test_blocks.fillna(0))])
        ax.set_xlabel("R² gain: (drydown + climate) − (climate only)")
        ax.set_title(f"{t.replace('_pct', ' %')}: TEST gain, 95 % block-bootstrap CI\n(test blocks with analysed cells; CI optimistic: no refitting)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES / f"track3_gain_test.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    if gains_cv is None:
        return
    # (2) primary tau-only gain, CV vs test, per run
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, t in zip(axes, V.TARGETS):
        y = np.arange(len(runs))[::-1]
        for src, off, col, mfc, lab in ((gains_cv, 0.12, "#8c8c8c", "#8c8c8c", "CV (training blocks)"),
                                        (gains_test, -0.12, "#257de0", "#257de0", "test (held-out blocks)")):
            g = src[(src.target == t) & (src.gain_type == "primary_tau")].set_index("run").reindex(runs)
            ax.errorbar(g.gain_r2, y + off, xerr=[g.gain_r2 - g.gain_r2_ci_lo, g.gain_r2_ci_hi - g.gain_r2], fmt="o",
                        color=col, ecolor=col, mfc=mfc, capsize=4, ms=8, label=lab)
        ax.axvline(0, color="#8c8c8c", lw=1)
        gt = gains_test[(gains_test.target == t) & (gains_test.gain_type == "primary_tau")].set_index("run").reindex(runs)
        ax.set_yticks(y); ax.set_yticklabels([f"{r} (test: {int(b)} blocks)" for r, b in zip(runs, gt.n_test_blocks.fillna(0))])
        ax.set_xlabel("R² gain, climate + τ vs climate only")
        ax.set_title(f"{t.replace('_pct', ' %')}: τ-only gain, CV vs test")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES / f"track3_cv_vs_test.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)


def stage_test(cmd: str, workers: int):
    from src.track3_smap.split import SPLIT_FILE, plan_and_grid
    if DONE.exists():
        raise SystemExit(f"STOP: the test set has already been used ({DONE}). It is evaluated once only.")
    feat_file = C.PROCESSED / "cell_features_cv.parquet"
    if not (feat_file.exists() and (OUT / "gain_cv.csv").exists()):
        raise SystemExit("STOP: run --stage cv first (training features and CV results are needed)")
    # the training features must come from the current drydown code and split (same fingerprint as the cv strips)
    old = json.loads((V.CKPT / "india" / "SETTINGS.json").read_text())
    now = V._settings_fingerprint(old["n_days_period"], old["strip_rows"])
    diff = [k for k in now if old.get(k) != now[k]]
    if diff:
        raise SystemExit(f"STOP: drydown code or settings changed since the cv run ({diff}); re-run --stage cv first")
    plan, grid = plan_and_grid()
    allc = pd.read_parquet(SPLIT_FILE)
    allc["cell_id"] = np.arange(len(allc))                    # same cell ids as --stage cv
    tcells = allc[allc.split == "test"].reset_index(drop=True)
    train_blocks = set(allc.loc[allc.split == "train", "block"])
    assert not (set(tcells.block) & train_blocks), "test and training blocks overlap"
    start = dt.date.fromisoformat(plan["start"]); s_end = dt.date.fromisoformat(plan["smap_end_incl"])
    n_days = (s_end - start).days + 1
    if n_days != old["n_days_period"]:
        raise SystemExit("STOP: period differs from the cv run")
    print(f"[drydowns] test cells {len(tcells)} in {tcells.block.nunique()} blocks; period {start} to {s_end} ({n_days} days)")
    t0 = time.perf_counter()
    summ, kept = V.drydown_tables(tcells, C.CHUNKS, n_days, workers, strip_rows=old["strip_rows"], ckpt=CKPT_TEST)
    t_dd = time.perf_counter() - t0
    test = summ.merge(tcells[["cell_id", "block", "lon", "lat"]], on="cell_id")
    test, n_nod_test = V.clean_and_check(test, "test cells")
    train, n_nod_train = V.clean_and_check(pd.read_parquet(feat_file), "training cells (saved cv features)")
    assert not (set(test.cell_id) & set(train.cell_id)), "a cell is in both training and test"
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    test.to_parquet(C.PROCESSED / "cell_features_test.parquet", index=False)
    kept.to_parquet(C.PROCESSED / "drydowns_primary_test.parquet", index=False)
    print("[final models, single test evaluation]")
    t1 = time.perf_counter()
    M, G, P, I = [], [], [], []
    for run in V.RUNS:
        m, g, p, i = final_models(train, test, run); M += m; G += g; I += i
        p.insert(0, "run", run); P.append(p)
    t_models = time.perf_counter() - t1
    metrics, gains, info = pd.DataFrame(M), pd.DataFrame(G), pd.DataFrame(I)
    OUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUT / "metrics_test.csv", index=False); gains.to_csv(OUT / "gain_test.csv", index=False)
    pd.concat(P).to_parquet(OUT / "predictions_test.parquet", index=False); info.to_csv(OUT / "model_info_test.csv", index=False)
    gains_cv = pd.read_csv(OUT / "gain_cv.csv")
    figures(gains, gains_cv)
    with pd.option_context("display.width", 230, "display.float_format", "{:.3f}".format):
        print(gains.drop(columns=["model_with", "n_boot"], errors="ignore").to_string(index=False))
    # RESULTS.md rows
    pr = test[test.run == "primary"]
    rows = [("Test cells (22 held-out blocks): total; SoilGrids no-data set to missing targets; cells with >= 3 kept drydowns (primary run)",
             f"{len(tcells)}; {n_nod_test}; {int(pr.tau_median.notna().sum())}", "data/processed/track3/cell_features_test.parquet", cmd)]
    pa = pr.dropna(subset=NEED).groupby("block").size()
    rows.append(("Test blocks with analysed cells, primary run: blocks; analysed cells per block min / median / max; blocks with < 10 analysed cells",
                 f"{len(pa)}; {int(pa.min()) if len(pa) else 0} / {float(pa.median()) if len(pa) else 0:.0f} / {int(pa.max()) if len(pa) else 0}; {int((pa < 10).sum())}",
                 "data/processed/track3/cell_features_test.parquet", cmd))
    for g in gains.itertuples():
        if not np.isfinite(getattr(g, "gain_r2", np.nan)):
            rows.append((f"TEST gain {g.gain_type} {g.target} ({g.run})", f"not evaluated: {g.n_test} test cells", "results/track3_smap/gain_test.csv", cmd))
            continue
        tag = " (PRIMARY)" if g.gain_type == "primary_tau" and g.run == "primary" else ""
        rows.append((f"TEST gain {g.gain_type}{tag} {g.target} ({g.run}; train {g.n_train} cells, test {g.n_test} cells in {g.n_test_blocks} blocks): "
                     "R² climate / with drydown; R² gain [95 % CI]; MAE gain [95 % CI]; CI optimistic (block bootstrap of test blocks, models not refitted)",
                     f"{g.r2_climate:.3f} / {g.r2_both:.3f}; {g.gain_r2:+.3f} [{g.gain_r2_ci_lo:+.3f}, {g.gain_r2_ci_hi:+.3f}]; "
                     f"{g.gain_mae:+.2f} [{g.gain_mae_ci_lo:+.2f}, {g.gain_mae_ci_hi:+.2f}]", "results/track3_smap/gain_test.csv", cmd))
    for t in V.TARGETS:
        mm = metrics[(metrics.run == "primary") & (metrics.target == t)].set_index("model")
        if len(mm):
            rows.append((f"TEST {t} primary run: R² baseline / climate / drydown (τ) / both (climate + τ) / drydown_levels / both_levels",
                         " / ".join(f"{mm.loc[k, 'r2']:.3f}" for k in ("baseline", "lgbm_climate", "lgbm_drydown", "lgbm_both",
                                                                         "lgbm_drydown_levels", "lgbm_both_levels")),
                         "results/track3_smap/metrics_test.csv", cmd))
    rows.append(("Track 3 test run time in this run (local laptop): drydown step (workers; strips already in cv_strips/test are reused) / final models",
                 f"{t_dd / 60:.1f} min ({workers}) / {t_models / 60:.1f} min", "console log", cmd))
    C.add_results_rows("Track 3 TEST (22 held-out blocks, single evaluation)", rows)
    DONE.write_text(json.dumps({"finished": dt.datetime.now().isoformat(), "command": cmd,
                                "n_test_cells": len(tcells), "settings": now}, indent=1))
    print("test stage finished; the test set is now used")
