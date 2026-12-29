"""Track 3 entry point (run from the project root with the Track 3 environment):

    .venv-track3\\python.exe -m src.track3_smap.run_all --stage smoke
    .venv-track3\\python.exe -m src.track3_smap.run_all --stage export   (run by Shubham; rerun the same command to resume)
    .venv-track3\\python.exe -m src.track3_smap.run_all --stage progress (read-only progress check)
    .venv-track3\\python.exe -m src.track3_smap.run_all --stage split    (once, right after the export)
    .venv-track3\\python.exe -m src.track3_smap.run_all --stage cv       (training blocks only)
    .venv-track3\\python.exe -m src.track3_smap.run_all --stage test     (run once; resumable until it finishes)

smoke: checks Earth Engine facts the plan depends on, counts India cells on the SMAP grid, pulls one year
for a 1 deg box around Kharagpur plus one production-size chunk, runs the McColl drydown code on the box,
and extrapolates run times. Smoke outputs (results/track3_smap/smoke/, data/raw/smap/smoke/,
figures/track3_smoke_*) are pipeline checks, not paper results. It STOPS (exit code 2) if the quality-flag
values are not the NSIDC bit field or a SoilGrids/aridity band is ambiguous.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.track3_smap import common as C  # noqa: E402
from src.track3_smap import drydowns as D  # noqa: E402
from src.track3_smap import export_gee as X  # noqa: E402

CMD = "`.venv-track3\\python.exe -m src.track3_smap.run_all --stage smoke`"


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        timer = self

        class _T:
            def __enter__(s):
                s.t0 = time.perf_counter(); print(f"\n[{name}]"); return s

            def __exit__(s, *a):
                timer.t[name] = time.perf_counter() - s.t0; print(f"[{name}] {timer.t[name]:.1f} s")
        return _T()


def ee_flag_ok(values) -> tuple[bool, str]:
    """The approved rule (stored flag == 0) assumes Earth Engine's 0/1 pass/fail coding (DECISIONS 12 Dec 2026).
    Anything other than 0, 1 (and our fill value) means the stored coding changed: stop and ask."""
    v = sorted({int(x) for x in values})
    other = [x for x in v if x not in (0, 1, C.NODATA_FLAG)]
    if other:
        return False, f"unexpected stored values {other[:20]} (expected 0/1 pass/fail coding)"
    if 0 not in v:
        return False, f"no stored 0 among {v}"
    return True, f"values {v}"


class Tee:
    """Copy everything printed to the console into a log file (reports/logs/track3_<stage>_<date>.log)."""
    def __init__(self, path, stream):
        self.f = open(path, "a", encoding="utf-8"); self.s = stream

    def write(self, x):
        self.s.write(x); self.f.write(x); self.f.flush()

    def flush(self):
        self.s.flush(); self.f.flush()


def run_settings(stage: str) -> dict:
    """Every constant of common.py (the run's parameters) plus stage and environment."""
    import platform
    import ee
    s = {k: (str(v) if not isinstance(v, (int, float, str, list, tuple, dict, type(None))) else v)
         for k, v in vars(C).items() if k.isupper()}
    return {"stage": stage, "started": dt.datetime.now().isoformat(), "python": sys.version,
            "platform": platform.platform(), "earthengine_api": ee.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "settings": s, "code": "src/track3_smap/{common,export_gee,drydowns,run_all}.py"}


def stage_smoke():
    T = Timer()
    out = C.RESULTS_SMOKE; out.mkdir(parents=True, exist_ok=True)
    rep = {"run_started": dt.datetime.now().isoformat()}
    ee = C.init_ee()

    # 1 ---------------------------------------------------------------- catalog facts
    with T("catalog checks"):
        chk = X.catalog_checks(ee)
        ab = chk["aridity_bands"]
        chk["aridity_band"] = ab[0] if len(ab) == 1 else None
        for k, v in chk.items():
            print(f"  {k}: {v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'bands'}}")
        C.write_json(out / "checks.json", chk)
    stops = []
    for k in ("soilgrids_sand_band_0_5", "soilgrids_clay_band_0_5", "aridity_band"):
        if chk.get(k) is None:
            stops.append(f"{k} ambiguous or missing: see checks.json")

    coll = X.smap_collection(ee, chk)
    with T("grid"):
        grid = X.get_grid(ee, coll)
        print(f"  SMAP grid: {grid}")

    # 2 ---------------------------------------------------------------- India cells on the SMAP grid
    with T("india cells"):
        import shapely
        india = C.india_polygon()
        win_in = grid.window(india.bounds)
        lon, lat = grid.centres(*win_in)
        inside = shapely.contains_xy(india, lon, lat)
        n_cells = int(inside.sum())
        print(f"  India window {win_in}; grid cells with centre inside the Natural Earth 50m polygon: {n_cells}")
        # cells with >= 1 good AM retrieval in the smoke year, counted by Earth Engine
        g = ee.Geometry(shapely.geometry.mapping(india.simplify(0.02)), proj="EPSG:4326", geodesic=False)
        y0, y1 = f"{C.SMOKE_YEAR}-01-01", f"{C.SMOKE_YEAR + 1}-01-01"

        def good(img):
            f = img.select("retrieval_qual_flag_am")
            return f.eq(0).And(img.select("vegetation_water_content_am").lte(C.VWC_MAX)).And(
                img.select("soil_moisture_am").mask())
        cnt = coll.filterDate(y0, y1).map(lambda i: good(i).unmask(0)).sum()
        proj = ee.Projection(grid.crs, [grid.dx, 0, grid.x0, 0, -grid.dy, grid.y0])
        # unweighted: every cell whose centre falls in the geometry counts once (plain integers)
        r = cnt.gt(0).rename("v").reduceRegion(ee.Reducer.sum().unweighted().combine(ee.Reducer.count().unweighted(), sharedInputs=True),
                                               g, crs=proj, maxPixels=1e9).getInfo()
        rep["india"] = {"window": win_in, "cells_centre_inside": n_cells,
                        f"cells_with_good_AM_{C.SMOKE_YEAR}_EE": r.get("v_sum"), "cells_counted_EE": r.get("v_count")}
        print(f"  EE: {r}")

    # 3 ---------------------------------------------------------------- flag values (EE histograms over India)
    with T("flag histograms"):
        h = X.flag_histograms(ee, coll, g, [f"{C.SMOKE_YEAR}-01-15", f"{C.SMOKE_YEAR}-07-15"])
        C.write_json(out / "flag_histograms_india.json", h)
        vals = set()
        for d in h.values():
            for k in d.values():
                vals |= {int(float(x)) for x in (k or {}).keys()}
        print(f"  distinct stored flag values over India (2 days, AM+PM): {sorted(vals)}")

    # 4 ---------------------------------------------------------------- smoke box: one year
    win_box = grid.window(C.SMOKE_BOX)
    with T("smoke box export (1 year)"):
        if stops:
            raise SystemExit("STOP before export: " + "; ".join(stops))
        recs = X.export_region(ee, coll, grid, chk, C.SMOKE_RAW, "box", win_box, dt.date(C.SMOKE_YEAR, 1, 1),
                               dt.date(C.SMOKE_YEAR, 12, 31))
    days, A = X.load_daily(C.SMOKE_RAW, "box", "smap", C.SMAP_BANDS)
    _, R = X.load_daily(C.SMOKE_RAW, "box", "chirps", [C.CHIRPS_BAND])
    st = X.load_static(C.SMOKE_RAW, "box")
    box_vals = set(np.unique(A["retrieval_qual_flag_am"]).astype(int)) | set(np.unique(A["retrieval_qual_flag_pm"]).astype(int))
    ok, why = ee_flag_ok(vals | box_vals)
    rep["flag_values_india_2days"] = sorted(vals); rep["flag_values_box_year"] = sorted(int(x) for x in box_vals)
    rep["flag_encoding_ok"] = ok; rep["flag_encoding_reason"] = why
    print(f"  flag encoding check: {ok} ({why})")
    if not ok:
        C.write_json(out / "smoke_report.json", rep)
        print("STOP: stored quality-flag values are not the 0/1 coding the approved rule assumes. Ask Shubham.")
        sys.exit(2)

    # 5 ---------------------------------------------------------------- one production-size chunk (timing)
    with T("production-size chunk (1 month)"):
        tiles = india_tiles(grid, india)
        # tile containing the smoke box centre, else the first tile
        cx, cy = grid.col((C.SMOKE_BOX[0] + C.SMOKE_BOX[2]) / 2), grid.row((C.SMOKE_BOX[1] + C.SMOKE_BOX[3]) / 2)
        tw = next((w for w in tiles if w[0] <= cy < w[0] + w[2] and w[1] <= cx < w[1] + w[3]), tiles[0])
        prod = X.export_region(ee, coll, grid, chk, C.SMOKE_RAW, "prodtile", tw, dt.date(C.SMOKE_YEAR, 7, 1),
                               dt.date(C.SMOKE_YEAR, 7, 31), static=True)
        rep["production_tile"] = {"window": tw, "n_tiles_india": len(tiles),
                                  "chunks": [{k: r[k] for k in ("name", "seconds", "bytes", "n_bands")} for r in prod]}

    # 6 ---------------------------------------------------------------- drydowns on the box
    with T("drydowns (box, 1 year, AM)"):
        h_, w_ = win_box[2], win_box[3]
        n_days = int((np.datetime64(f"{C.SMOKE_YEAR + 1}-01-01") - np.datetime64(f"{C.SMOKE_YEAR}-01-01")).astype(int))
        rng = np.random.default_rng(C.SEED)
        rows, pix = [], []
        lonb, latb = grid.centres(*win_box)
        for i in range(h_):
            for j in range(w_):
                recs_p, nv, nt = D.pixel_drydowns(days, A["soil_moisture_am"][:, i, j], A["retrieval_qual_flag_am"][:, i, j],
                                                  A["vegetation_water_content_am"][:, i, j], n_days, rng)
                for r in recs_p:
                    rows.append({"row": i, "col": j, **r})
                s = D.pixel_summary(recs_p)
                pix.append({"row": i, "col": j, "lon": float(lonb[i, j]), "lat": float(latb[i, j]), "n_valid_am": nv,
                            "n_after_thinning": nt, "sand_pct": float(st["sand_pct"][i, j]),
                            "clay_pct": float(st["clay_pct"][i, j]), "aridity_index": float(st["aridity_index"][i, j]),
                            "rain_mm_year": float(np.where(R[C.CHIRPS_BAND][:, i, j] >= 0, R[C.CHIRPS_BAND][:, i, j], np.nan).sum()),
                            **s})
        dd = pd.DataFrame(rows); px = pd.DataFrame(pix)
        proc = C.PROCESSED / "smoke"; proc.mkdir(parents=True, exist_ok=True)
        dd.to_csv(proc / "smoke_drydowns.csv", index=False); px.to_csv(proc / "smoke_pixels.csv", index=False)
        st_counts = dd["status"].value_counts().to_dict() if len(dd) else {}
        rep["box"] = {"window": win_box, "cells": h_ * w_, "days": int(len(days)), "drydown_status": st_counts,
                      "drydowns_theta_w_fixed": int(dd.loc[dd.status == "kept", "theta_w_fixed"].sum()) if len(dd) else 0,
                      "cells_with_median_tau": int(px["tau_median"].notna().sum()) if "tau_median" in px else 0,
                      "median_valid_am_per_cell": float(px["n_valid_am"].median())}
        kept_n = int((dd.status == "kept").sum()) if len(dd) else 0
        rep["box"]["share_kept_theta_w_fixed"] = round(rep["box"]["drydowns_theta_w_fixed"] / kept_n, 4) if kept_n else None
        print(f"  {rep['box']}")
    # sensitivity variants on the same box (code check of the switches; not timed, not results)
    variants = {"no_gap_limit": dict(max_gap=None), "ignore_flag": dict(ignore_flag=True), "pm": dict(pm=True)}
    rep["box_sensitivity_status"] = {}
    for vname, kw in variants.items():
        pm = kw.pop("pm", False); sfx = "pm" if pm else "am"
        rng = np.random.default_rng(C.SEED); cnts = {}
        for i in range(h_):
            for j in range(w_):
                rr, _, _ = D.pixel_drydowns(days, A[f"soil_moisture_{sfx}"][:, i, j], A[f"retrieval_qual_flag_{sfx}"][:, i, j],
                                            A[f"vegetation_water_content_{sfx}"][:, i, j], n_days, rng, **kw)
                for r in rr:
                    cnts[r["status"]] = cnts.get(r["status"], 0) + 1
        rep["box_sensitivity_status"][vname] = cnts
        print(f"  sensitivity {vname}: {cnts}")
    smoke_figure(dd, px, days, A, win_box)
    man_csv = X.write_manifest_csv(grid)
    print(f"  manifest: {man_csv}")

    # 7 ---------------------------------------------------------------- extrapolation
    tt = T.t
    n_months = len(list(X.months(C.SMAP_FIRST_DAY, dt.date.fromisoformat(chk["smap006"]["last_day"]))))
    pt = {r["kind"]: r for r in prod}
    sec_smap, sec_chirps, sec_static = pt["smap"]["seconds"], pt["chirps"]["seconds"], pt["static"]["seconds"]
    b_smap, b_chirps = pt["smap"]["bytes"], pt["chirps"]["bytes"]
    ntl = len(tiles)
    n_chirps_months = len(list(X.months(C.SMAP_FIRST_DAY, min(dt.date.fromisoformat(chk["smap006"]["last_day"]),
                                                              dt.date.fromisoformat(chk["chirps_last_day"])))))
    est_export_s = ntl * (n_months * sec_smap + n_chirps_months * sec_chirps + sec_static)
    est_bytes = ntl * (n_months * b_smap + n_chirps_months * b_chirps)
    fit_s_per_cell_year = tt["drydowns (box, 1 year, AM)"] / (win_box[2] * win_box[3])
    n_years = n_months / 12
    est_fit_s = fit_s_per_cell_year * n_cells * n_years
    rep["extrapolation"] = {
        "n_tiles": ntl, "n_months_smap": n_months, "n_months_chirps": n_chirps_months,
        "seconds_per_chunk_smap": sec_smap, "seconds_per_chunk_chirps": sec_chirps, "seconds_static": sec_static,
        "export_hours_sequential": round(est_export_s / 3600, 2), "export_GB_compressed": round(est_bytes / 1e9, 2),
        "drydown_seconds_per_cell_year": round(fit_s_per_cell_year, 4), "drydown_hours_india_all_years_one_core": round(est_fit_s / 3600, 2),
        "note": "one timing sample per chunk type; Earth Engine latency varies, so treat as order of magnitude"}
    rep["stage_seconds"] = {k: round(v, 1) for k, v in tt.items()}
    C.write_json(out / "smoke_report.json", rep)
    print("\nEXTRAPOLATION", rep["extrapolation"])

    sm = rep
    C.add_results_rows("Track 3 smoke test (pipeline check, not a paper result)", [
        ("SMAP 005 / 006 in Earth Engine: images, first and last day",
         f"{chk['smap005']['n']}, {chk['smap005']['first_day']} to {chk['smap005']['last_day']} / {chk['smap006']['n']}, "
         f"{chk['smap006']['first_day']} to {chk['smap006']['last_day']}; rule applied: {chk['smap_rule']}",
         "results/track3_smap/smoke/checks.json", CMD),
        ("SMAP grid in Earth Engine (crs, cell size dx, dy)", f"{grid.crs}, {grid.dx:.8f}, {grid.dy:.8f}", "results/track3_smap/smoke/checks.json", CMD),
        ("retrieval_qual_flag stored values (India, 15 Jan + 15 Jul smoke year, AM+PM; smoke box, full year); 0/1 coding check",
         f"{sm['flag_values_india_2days']}; {sm['flag_values_box_year']}; {sm['flag_encoding_ok']}",
         "results/track3_smap/smoke/smoke_report.json", CMD),
        ("SoilGrids 0-5 cm mean band names (sand / clay); aridity band",
         f"{chk['soilgrids_sand_band_0_5']} / {chk['soilgrids_clay_band_0_5']}; {chk['aridity_band']}",
         "results/track3_smap/smoke/checks.json", CMD),
        ("India: SMAP grid cells with centre inside Natural Earth 50m polygon; cells with >= 1 good AM retrieval in the smoke year (EE)",
         f"{n_cells}; {sm['india'][f'cells_with_good_AM_{C.SMOKE_YEAR}_EE']} of {sm['india']['cells_counted_EE']}",
         "results/track3_smap/smoke/smoke_report.json", CMD),
        ("Smoke box drydown candidates by status (1 year, AM, primary rules)", str(sm["box"]["drydown_status"]),
         "data/processed/track3/smoke/smoke_drydowns.csv", CMD),
        ("Smoke box: kept drydowns with theta_w fixed at the period minimum (count, share of kept)",
         f"{sm['box']['drydowns_theta_w_fixed']}, {sm['box']['share_kept_theta_w_fixed']}",
         "data/processed/track3/smoke/smoke_drydowns.csv", CMD),
        ("Smoke box: cells with a median tau (>= 3 kept drydowns) / cells", f"{sm['box']['cells_with_median_tau']} / {sm['box']['cells']}",
         "data/processed/track3/smoke/smoke_pixels.csv", CMD),
        ("Smoke box sensitivity switches, status counts (no gap limit; flag ignored; PM)", str(sm["box_sensitivity_status"]),
         "results/track3_smap/smoke/smoke_report.json", CMD),
        ("Full export estimate: tiles, months, hours (sequential), GB compressed; drydown fitting hours (one core)",
         f"{ntl}, {n_months}, {rep['extrapolation']['export_hours_sequential']}, {rep['extrapolation']['export_GB_compressed']}; "
         f"{rep['extrapolation']['drydown_hours_india_all_years_one_core']}",
         "results/track3_smap/smoke/smoke_report.json", CMD),
    ])
    print("\nsmoke stage finished; report: results/track3_smap/smoke/smoke_report.json")


def india_tiles(grid, india):
    """Production tiles (TILE_CELLS square) over the India window that contain >= 1 India cell centre."""
    import shapely
    r0, c0, h, w = grid.window(india.bounds)
    out = []
    for rr in range(r0, r0 + h, X.TILE_CELLS):
        for cc in range(c0, c0 + w, X.TILE_CELLS):
            hh, ww = min(X.TILE_CELLS, r0 + h - rr), min(X.TILE_CELLS, c0 + w - cc)
            lon, lat = grid.centres(rr, cc, hh, ww)
            if shapely.contains_xy(india, lon, lat).any():
                out.append((rr, cc, hh, ww))
    return out


def smoke_figure(dd, px, days, A, win_box):
    """Two panels: one example drydown fit from the box; per-cell median tau map. Pipeline check only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    kept = dd[dd.status == "kept"] if len(dd) else dd
    if len(kept):
        r = kept.sort_values("r2").iloc[len(kept) // 2]          # median-R2 kept drydown
        sm, fl, vw = (A[b][:, int(r.row), int(r.col)] for b in ("soil_moisture_am", "retrieval_qual_flag_am", "vegetation_water_content_am"))
        ok = D.quality_mask(sm, fl, vw)
        m = ok & (days >= np.datetime64(r.start)) & (days <= np.datetime64(r.end))
        t = (days[m] - days[m][0]).astype(float)
        ax[0].plot(days[ok], sm[ok], "o", color="#c8c8c8", ms=4, label="good AM retrievals")
        ax[0].plot(days[m], sm[m], "o", color="#257de0", ms=6, label="drydown observations")
        tt = np.linspace(0, t[-1], 100)
        ax[0].plot(days[m][0] + tt.astype("timedelta64[D]"), r.dtheta * np.exp(-tt / r.tau) + r.theta_w, color="#f47230",
                   lw=2, label=f"fit: tau = {r.tau:.1f} d, R² = {r.r2:.2f}")
        ax[0].set_ylabel("soil moisture (m³/m³)"); ax[0].legend(fontsize=9)
        ax[0].set_title(f"Example drydown (cell row {int(r.row)}, col {int(r.col)}; median-R² kept drydown)")
    if "tau_median" in px:
        g = np.full((win_box[2], win_box[3]), np.nan)
        for q in px.itertuples():
            g[q.row, q.col] = getattr(q, "tau_median", np.nan)
        im = ax[1].imshow(g, cmap="Blues"); fig.colorbar(im, ax=ax[1], label="median tau (days)")
        ax[1].set_title(f"Median tau per cell (>= 3 kept drydowns): {int(np.isfinite(g).sum())} of {g.size} cells")
    fig.suptitle(f"Track 3 smoke test, 1° box around Kharagpur, {C.SMOKE_YEAR} (pipeline check, not a result)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES / f"track3_smoke_drydowns.{ext}", dpi=200 if ext == "png" else None)
    plt.close(fig)


# ===================================================================== export stage
PLAN = C.CHUNKS / "EXPORT_PLAN.json"
CMD_EXPORT = "`.venv-track3\\python.exe -m src.track3_smap.run_all --stage export`"


def swig_cells(grid) -> pd.DataFrame:
    """SMAP cells holding SWIG feature curves from single-site location blocks (the only blocks with
    coordinates). The Bojnurd row (reported y = 57.18, x = 37.48, swapped) is in a two-site block, so it has
    no coordinates here; the assert below checks that it cannot enter."""
    cur = pd.read_parquet(C.DATA_PROCESSED / "swig_curves_flagged.parquet")[
        ["curve_id", "loc_block_id", "loc_n_sites_in_block", "lat", "lon"]].drop_duplicates("curve_id")
    rows = []
    for g in ("1D", "3D"):
        f = pd.read_parquet(C.DATA_PROCESSED / f"swig_features_{g}.parquet")[["curve_id"]].merge(cur, on="curve_id")
        f = f[(f.loc_n_sites_in_block == 1) & f.lat.notna() & f.lon.notna()].copy()
        f["group"] = g; rows.append(f)
    f = pd.concat(rows)
    assert not (((f.lat - 57.18).abs() < 0.01) & ((f.lon - 37.48).abs() < 0.01)).any(), "Bojnurd row must not enter"
    f["row"] = grid.row(f.lat); f["col"] = grid.col(f.lon)
    cells = (f.groupby(["row", "col"]).agg(lat=("lat", "first"), lon=("lon", "first"),
                                           blocks=("loc_block_id", lambda s: " ".join(str(int(x)) for x in sorted(set(s)))),
                                           n_curves_1D=("group", lambda s: int((s == "1D").sum())),
                                           n_curves_3D=("group", lambda s: int((s == "3D").sum())))
             .reset_index().sort_values(["row", "col"]).reset_index(drop=True))
    return cells


def make_or_load_plan(ee, chk, grid) -> dict:
    """The export plan is fixed on the first run (end dates, tiles, SWIG cells) and reused on every resume,
    so a resumed export never changes what it fetches."""
    if PLAN.exists():
        plan = __import__("json").loads(PLAN.read_text(encoding="utf-8"))
        if plan["grid"] != [grid.crs, grid.dx, grid.x0, grid.dy, grid.y0]:
            raise SystemExit(f"STOP: SMAP grid changed since the plan was made: {plan['grid']} vs {grid}")
        print(f"  resuming the plan made {plan['created']}")
        return plan
    india = C.india_polygon()
    tiles = india_tiles(grid, india)
    cells = swig_cells(grid)
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    cells.to_csv(C.PROCESSED / "swig_cells.csv", index=False)
    smap_end = dt.date.fromisoformat(chk["smap006"]["last_day"])
    chirps_end = min(smap_end, dt.date.fromisoformat(chk["chirps_last_day"]))
    n_m = len(list(X.months(C.SMAP_FIRST_DAY, smap_end))); n_c = len(list(X.months(C.SMAP_FIRST_DAY, chirps_end)))
    plan = {"created": dt.datetime.now().isoformat(), "smap_asset": C.SMAP_006, "smap_rule": chk["smap_rule"],
            "start": str(C.SMAP_FIRST_DAY), "smap_end_incl": str(smap_end), "chirps_end_incl": str(chirps_end),
            "grid": [grid.crs, grid.dx, grid.x0, grid.dy, grid.y0], "tile_cells": X.TILE_CELLS,
            "tiles": [list(map(int, w)) for w in tiles], "india_polygon": f"Natural Earth {C.INDIA_NE_RES} admin-0 'India'",
            "swig_cells": cells[["row", "col"]].astype(int).values.tolist(),
            "soilgrids_bands": [chk["soilgrids_sand_band_0_5"], chk["soilgrids_clay_band_0_5"]], "aridity_band": chk["aridity_band"],
            "expected_chunks": {"per_region": {"static": 1, "smap": n_m, "chirps": n_c},
                                "regions": len(tiles) + 1, "total": (len(tiles) + 1) * (1 + n_m + n_c)}}
    C.write_json(PLAN, plan)
    print(f"  new plan: {len(tiles)} India tiles + {len(cells)} SWIG cells; {plan['expected_chunks']['total']} chunks expected")
    return plan


def stage_export():
    """The ONE full export (DECISIONS 12 Dec 2026): India tiles, then SWIG cells, resumable."""
    ee = C.init_ee()
    print("\n[checks]")
    chk = X.catalog_checks(ee)
    chk["aridity_band"] = chk["aridity_bands"][0] if len(chk["aridity_bands"]) == 1 else None
    smoke = __import__("json").loads((C.RESULTS_SMOKE / "checks.json").read_text(encoding="utf-8"))
    for k in ("smap_rule", "soilgrids_sand_band_0_5", "soilgrids_clay_band_0_5", "aridity_band"):
        if chk[k] != smoke[k]:
            raise SystemExit(f"STOP: {k} differs from the smoke test ({chk[k]} vs {smoke[k]})")
    coll = X.smap_collection(ee, chk)
    grid = X.get_grid(ee, coll)
    # flag coding re-check on one day over India (the rule assumes 0/1)
    india = C.india_polygon()
    import shapely
    g = ee.Geometry(shapely.geometry.mapping(india.simplify(0.02)), proj="EPSG:4326", geodesic=False)
    h = X.flag_histograms(ee, coll, g, [f"{C.SMOKE_YEAR}-07-15"])
    vals = {int(float(x)) for d in h.values() for k in d.values() for x in (k or {}).keys()}
    ok, why = ee_flag_ok(vals)
    print(f"  flag coding: {why}")
    if not ok:
        raise SystemExit("STOP: stored flag coding changed; ask Shubham")
    print("\n[plan]")
    plan = make_or_load_plan(ee, chk, grid)
    start = dt.date.fromisoformat(plan["start"]); s_end = dt.date.fromisoformat(plan["smap_end_incl"])
    c_end = dt.date.fromisoformat(plan["chirps_end_incl"])
    t0 = time.perf_counter(); counter = {"n": 0}

    def log(msg):
        print(msg); counter["n"] += 1
        if counter["n"] % 25 == 0:          # keep MANIFEST.csv current for the progress check
            X.write_manifest_csv(grid)
    regions = [(f"t{w[0]}_{w[1]}", tuple(w), None) for w in plan["tiles"]]
    pts = [tuple(x) for x in plan["swig_cells"]]
    regions.append(("swig", (0, 0, 1, len(pts)), pts))
    for k, (tag, win, points) in enumerate(regions, 1):
        print(f"\n[region {k}/{len(regions)}: {tag}] {dt.datetime.now():%H:%M:%S}")
        X.export_region(ee, coll, grid, chk, C.CHUNKS, tag, win, start, s_end, log=log, chirps_end_incl=c_end, points=points)
        X.write_manifest_csv(grid)
    man = X.read_manifest(C.CHUNKS)
    n_done = len(man); n_exp = plan["expected_chunks"]["total"]
    gb = sum(r["bytes"] for r in man.values()) / 1e9
    print(f"\nexport finished: {n_done} of {n_exp} chunks, {gb:.2f} GB, this run {(time.perf_counter() - t0) / 3600:.2f} h")
    if n_done != n_exp:
        raise SystemExit("STOP: chunk count differs from the plan")
    C.add_results_rows("Track 3 export (raw data pull)", [
        ("Full export: chunks (India tiles + SWIG cells), GB compressed; SMAP and CHIRPS end dates",
         f"{n_done} ({len(plan['tiles'])} tiles + SWIG {len(pts)} cells), {gb:.2f}; {plan['smap_end_incl']}, {plan['chirps_end_incl']}",
         "data/raw/smap/MANIFEST.csv; data/raw/smap/chunks/EXPORT_PLAN.json", CMD_EXPORT)], who="automated (from the manifest)")


def stage_progress():
    """Progress of the export from data/raw/smap/MANIFEST.csv and the plan (no Earth Engine calls)."""
    import json
    if not PLAN.exists():
        print("no export plan yet: the export has not started"); return
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    m = pd.read_csv(C.SMAP_RAW / "MANIFEST.csv") if (C.SMAP_RAW / "MANIFEST.csv").exists() else pd.DataFrame()
    m = m[m["set"] == "production"] if len(m) else m
    n_exp = plan["expected_chunks"]["total"]; n = len(m)
    print(f"MANIFEST.csv: {n} of {n_exp} production chunks ({100 * n / n_exp:.1f} %), {m['bytes'].sum() / 1e9 if n else 0:.2f} GB")
    if n:
        t = pd.to_datetime(m["exported_at"]); span = (t.max() - t.min()).total_seconds()
        if n > 1 and span > 0:
            rate = (n - 1) / span
            print(f"  last chunk {m.loc[t.idxmax(), 'file']} at {t.max():%Y-%m-%d %H:%M}; rate {rate * 3600:.0f} chunks/h; "
                  f"remaining about {(n_exp - n) / rate / 3600:.1f} h (MANIFEST.csv is refreshed every 25 chunks)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "export", "progress", "split", "cv", "cv-progress", "test"])
    ap.add_argument("--workers", type=int, default=4, help="worker processes for the cv drydown step (7.7 GB RAM: 4)")
    a = ap.parse_args()
    if a.stage == "cv-progress":       # read-only check: no log or settings files
        from src.track3_smap.cv import stage_cv_progress
        stage_cv_progress(); return
    if a.stage == "progress":          # read-only check: no log or settings files
        stage_progress(); return
    C.LOGS.mkdir(parents=True, exist_ok=True)
    stamp = dt.date.today().isoformat()
    sys.stdout = Tee(C.LOGS / f"track3_{a.stage}_{stamp}.log", sys.stdout)
    sys.stderr = Tee(C.LOGS / f"track3_{a.stage}_{stamp}.log", sys.stderr)
    print(f"===== track3 --stage {a.stage}  {dt.datetime.now().isoformat()} =====")
    C.write_json(C.LOGS / f"track3_{a.stage}_{stamp}.json", run_settings(a.stage))
    if a.stage == "smoke":
        stage_smoke()
    elif a.stage == "export":
        stage_export()
    elif a.stage == "split":
        from src.track3_smap.split import stage_split
        stage_split("`.venv-track3\\python.exe -m src.track3_smap.run_all --stage split`")
    elif a.stage == "cv":
        from src.track3_smap.cv import stage_cv
        stage_cv("`.venv-track3\\python.exe -m src.track3_smap.run_all --stage cv`", a.workers)
    elif a.stage == "test":            # single held-out evaluation; calls cv.clean_and_check() (DECISIONS 13 Dec 2026)
        from src.track3_smap.test import stage_test
        stage_test("`.venv-track3\\python.exe -m src.track3_smap.run_all --stage test`", a.workers)
    else:
        raise SystemExit(f"stage '{a.stage}' is not written yet")


if __name__ == "__main__":
    main()
