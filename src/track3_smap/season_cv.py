"""Track 3 SECONDARY analysis (post hoc): does seasonal drydown τ add to climate? CV training cells only.
Design fixed in DECISIONS.md (13 Dec 2026) before this was run. The test set is used and is NOT read here.

Source  : data/processed/track3/drydowns_primary_cv.parquet (all kept drydowns of the primary run; no refit)
          data/processed/track3/cell_features_cv.parquet     (climate features, targets, folds, blocks)
Seasons : by drydown start month: monsoon Jun-Sep, post-monsoon Oct-Nov, winter Dec-Feb, pre-monsoon Mar-May.
Feature : seasonal median τ per cell if >= 3 kept drydowns in that season, else missing (LightGBM handles missing).
Cells   : exactly the primary CV analysed cells, so the climate-only model is the main CV one (checked).
Gain    : (climate + 4 seasonal τ) - (climate only), sand and clay, same LightGBM, folds and block bootstrap.
Check   : also on complete-case cells (seasonal τ in all four seasons), climate model refitted on that subset.
Run     : .venv-track3\\python.exe -m src.track3_smap.season_cv
"""
import numpy as np
import pandas as pd

from src.track3_smap import common as C
from src.track3_smap import cv as V

SEASON_OF_MONTH = {6: "monsoon", 7: "monsoon", 8: "monsoon", 9: "monsoon", 10: "post_monsoon", 11: "post_monsoon",
                   12: "winter", 1: "winter", 2: "winter", 3: "pre_monsoon", 4: "pre_monsoon", 5: "pre_monsoon"}
SEASONS = ["monsoon", "post_monsoon", "winter", "pre_monsoon"]
SEASON_TAU = [f"tau_{s}" for s in SEASONS]
NEED = V.TARGETS + V.CLIMATE + V.DRYDOWN + V.LEVELS          # = the primary CV analysed-cell rule (cv.run_models)
OUT = C.RESULTS_SMAP
CMD = "`.venv-track3\\python.exe -m src.track3_smap.season_cv`"


def seasonal_tau(kept: pd.DataFrame) -> pd.DataFrame:
    k = kept[["cell_id", "start", "tau"]].copy()
    k["season"] = pd.to_datetime(k["start"]).dt.month.map(SEASON_OF_MONTH)
    g = k.groupby(["cell_id", "season"]).tau.agg(["median", "size"]).reset_index()
    n = g.pivot(index="cell_id", columns="season", values="size").reindex(columns=SEASONS).fillna(0).astype(int)
    med = g[g["size"] >= C.MIN_DRYDOWNS].pivot(index="cell_id", columns="season", values="median").reindex(columns=SEASONS)
    out = pd.DataFrame({f"tau_{s}": med[s] for s in SEASONS}, index=n.index)
    for s in SEASONS:
        out[f"n_kept_{s}"] = n[s]
    return out.reset_index()


def gains_for(df: pd.DataFrame, label: str):
    """Climate vs climate + seasonal τ on the cells of df; returns (gain rows, metric rows, climate predictions)."""
    V.GAINS = {"seasonal_tau": ("lgbm_season", "lgbm_climate")}     # block_bootstrap reads this module global
    gains, mets, clim_pred = [], [], {}
    for target in V.TARGETS:
        preds = {}
        preds["lgbm_climate"], _ = V.cv_predict(df, V.CLIMATE, target, "lgbm")
        preds["lgbm_season"], _ = V.cv_predict(df, V.CLIMATE + SEASON_TAU, target, "lgbm")
        clim_pred[target] = preds["lgbm_climate"]
        y = df[target].values
        boot, g_r2, g_mae = V.block_bootstrap(df, preds, target, np.random.default_rng(C.SEED))
        for k, p in preds.items():
            r2, mae = V.r2_mae(y, p)
            mets.append({"cells": label, "target": target, "model": k, "n_cells": len(df), "n_blocks": df.block.nunique(),
                         "r2": r2, "r2_ci_lo": boot[k]["r2_ci"][0], "r2_ci_hi": boot[k]["r2_ci"][1], "mae": mae})
        r2c, maec = V.r2_mae(y, preds["lgbm_climate"]); r2s, maes = V.r2_mae(y, preds["lgbm_season"])
        gains.append({"cells": label, "target": target, "n_cells": len(df), "n_blocks": df.block.nunique(),
                      "r2_climate": r2c, "r2_climate_seasonal_tau": r2s, "gain_r2": r2s - r2c,
                      "gain_r2_ci_lo": g_r2["seasonal_tau"][0], "gain_r2_ci_hi": g_r2["seasonal_tau"][1],
                      "mae_climate": maec, "mae_climate_seasonal_tau": maes, "gain_mae": maec - maes,
                      "gain_mae_ci_lo": g_mae["seasonal_tau"][0], "gain_mae_ci_hi": g_mae["seasonal_tau"][1], "n_boot": V.N_BOOT})
    return gains, mets, clim_pred


def figure(gains: pd.DataFrame, primary: pd.DataFrame, counts: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    rows = [("all-season τ (primary result)", primary, "#257de0", "#257de0"),
            ("seasonal τ, all analysed cells", gains[gains.cells == "all_analysed"], "#00b894", "#00b894"),
            ("seasonal τ, complete-case cells", gains[gains.cells == "complete_case"], "#00b894", "white")]
    for ax, t in zip(axes, V.TARGETS):
        for k, (lab, g, col, mfc) in enumerate(rows):
            r = g[g.target == t]
            if len(r) == 0 or not np.isfinite(r.gain_r2.iloc[0]):
                continue
            r = r.iloc[0]
            yk = len(rows) - 1 - k
            ax.errorbar([r.gain_r2], [yk], xerr=[[r.gain_r2 - r.gain_r2_ci_lo], [r.gain_r2_ci_hi - r.gain_r2]], fmt="o",
                        color=col, mfc=mfc, ecolor=col, capsize=4, ms=8)
        ax.axvline(0, color="#8c8c8c", lw=1)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{lab} (n={int(g[g.target == t].n_cells.iloc[0]) if len(g[g.target == t]) else 0})" for lab, g, _, _ in rows][::-1])
        ax.set_xlabel("CV R² gain over climate only")
        ax.set_title(f"{t.replace('_pct', ' %')}: SECONDARY season analysis (CV only)")
    fig.text(0.01, 0.005, "Cells with seasonal τ (≥ 3 kept drydowns in season): " +
             ", ".join(f"{s.replace('_', '-')} {counts[s]}" for s in SEASONS) + f"; all four {counts['all_four']}. "
             "95 % block-bootstrap CIs, predictions fixed (optimistic).", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES / f"track3_season_gain_cv.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)


def main():
    feat = pd.read_parquet(C.PROCESSED / "cell_features_cv.parquet")
    kept = pd.read_parquet(C.PROCESSED / "drydowns_primary_cv.parquet")
    df = feat[feat.run == "primary"].dropna(subset=NEED).reset_index(drop=True)
    # sanity check (DECISIONS 13 Dec 2026): all-season median from the table == saved tau_median
    allm = kept.groupby("cell_id").tau.median()
    diff = np.abs(df.tau_median.values - allm.reindex(df.cell_id).values)
    print(f"analysed cells {len(df)}; max |tau_median - median(kept tau)| = {np.nanmax(diff):.3g}")
    if not (np.nanmax(diff) < 1e-9):
        raise SystemExit("STOP: drydown table does not reproduce tau_median")
    st = seasonal_tau(kept)
    df = df.merge(st, on="cell_id", how="left")
    counts = {s: int(df[f"tau_{s}"].notna().sum()) for s in SEASONS}
    counts["all_four"] = int(df[SEASON_TAU].notna().all(axis=1).sum())
    counts["none"] = int(df[SEASON_TAU].isna().all(axis=1).sum())
    print("cells with seasonal tau:", counts)
    G, M, clim = gains_for(df, "all_analysed")
    # check: climate-only predictions equal the saved main-CV climate predictions
    P = pd.read_parquet(OUT / "predictions_cv.parquet"); P = P[P.run == "primary"].set_index("cell_id")
    for t in V.TARGETS:
        d = np.abs(clim[t] - P.loc[df.cell_id, f"{t}__lgbm_climate"].values).max()
        print(f"climate-only predictions vs saved main CV ({t}): max |diff| = {d:.3g}")
        if d > 1e-9:
            raise SystemExit("STOP: climate model does not reproduce the main CV")
    cc = df[df[SEASON_TAU].notna().all(axis=1)].reset_index(drop=True)
    if cc.fold.nunique() >= 2 and len(cc) > 0:
        g2, m2, _ = gains_for(cc, "complete_case"); G += g2; M += m2
    else:
        print(f"complete-case: {len(cc)} cells in {cc.fold.nunique()} folds -> not evaluated")
    gains, mets = pd.DataFrame(G), pd.DataFrame(M)
    df[["cell_id", "block", "fold"] + SEASON_TAU + [f"n_kept_{s}" for s in SEASONS]].to_parquet(C.PROCESSED / "season_tau_cv.parquet", index=False)
    gains.to_csv(OUT / "season_gain_cv.csv", index=False); mets.to_csv(OUT / "season_metrics_cv.csv", index=False)
    pd.DataFrame([counts]).to_csv(OUT / "season_counts_cv.csv", index=False)
    primary = pd.read_csv(OUT / "gain_cv.csv"); primary = primary[(primary.run == "primary") & (primary.gain_type == "primary_tau")]
    figure(gains, primary, counts)
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(gains.drop(columns=["n_boot"]).to_string(index=False))
    rows = [("SECONDARY (post hoc) season analysis, CV training cells: analysed cells with seasonal median τ (>= 3 kept drydowns in season): monsoon / post-monsoon / winter / pre-monsoon; all four; none",
             f"{counts['monsoon']} / {counts['post_monsoon']} / {counts['winter']} / {counts['pre_monsoon']}; {counts['all_four']}; {counts['none']} (of {len(df)})",
             "results/track3_smap/season_counts_cv.csv", CMD)]
    for g in gains.itertuples():
        rows.append((f"SECONDARY season analysis, CV gain {g.target} ({g.cells}; n = {g.n_cells} cells, {g.n_blocks} blocks): R² climate / climate + seasonal τ; R² gain [95 % CI, optimistic]; MAE gain [95 % CI]",
                     f"{g.r2_climate:.3f} / {g.r2_climate_seasonal_tau:.3f}; {g.gain_r2:+.3f} [{g.gain_r2_ci_lo:+.3f}, {g.gain_r2_ci_hi:+.3f}]; "
                     f"{g.gain_mae:+.2f} [{g.gain_mae_ci_lo:+.2f}, {g.gain_mae_ci_hi:+.2f}]", "results/track3_smap/season_gain_cv.csv", CMD))
    C.add_results_rows("Track 3 SECONDARY: season analysis (post hoc, CV training cells only; test not used)", rows)
    print("season analysis finished")


if __name__ == "__main__":
    main()
