"""Stage 2 of the pilot tube-video pipeline: pour time, wetting front, sorptivity, dry colour.

4-soil pilot, one tube per soil, no repeats. Soil identities are inferred later (infer.py), never assumed here.
Setup (Shubham, 14 Dec 2026): 20 g dry soil, 5 mL water, 3.2 cm soil column, 2.5 cm tube, phone in landscape.

Input : data/processed/pilot_videos/strip_<n>.npz (from extract.py), src/pilot_videos/pilot_geometry.json
Output: results/pilot_videos/front_<n>.csv, measurements.csv, spacetime_<n>.png, swatch_<n>.png, analyse_info.json

All rules below were fixed before looking at the front results (logged in reports/DECISIONS.md, 14 Dec 2026):
  * colour: OpenCV sRGB -> CIELAB (D65) on the mean strip colour; the camera is not colour-calibrated (no colour card,
    automatic white balance), so L*, a*, b* are comparable only between these 4 videos, not to soil colour charts.
  * brightness correction: L* of every strip row minus the change of L* in a background patch (ref) since the start.
  * pour start t0: first time the corrected L* of the zone just above the rack bar falls >= 5 L* below its median over
    the first 1 s and stays >= 5 below for the next 1 s.
  * wetting: dL = L*(y, t) - L*(y, before pour) (baseline = median over [t0 - 1.5 s, t0 - 0.2 s]); smoothed with a
    7-row running mean and a 5-sample (0.5 s) running median in time. A row is wet when dL < -0.5 * W, where W is
    the median darkening of the top 40 visible soil rows over the last 10 s of the video.
  * front: scanning down the soil rows (bar rows skipped), the last wet row before a run of more than 15 dry rows;
    then a running maximum in time (a wetting front does not retreat). Reached bottom: front within 10 px of bottom_y.
  * depth scale: soil column height in pixels = 3.2 cm (column top: see pilot_geometry.json _note_surface);
    cross-check against the outer tube width = 2.5 cm. Depth is also given as a fraction (0 = top, 1 = bottom).
  * sorptivity: least-squares fit z = S * sqrt(t) + c on all 10 Hz samples from t0 until the front reaches the bottom
    (or the end of the common window), front visible. Samples are serially correlated, so R^2 is descriptive only.

RESULT OF THE PRE-SET RULES (14 Dec 2026): they work for tubes 1 and 2 but FAIL for tube 3 (no pour detected: near-black
soil, no ponding above the bar) and tube 4 (front stalls above the bar: W is dominated by ponded water above the bar).
SECONDARY, POST HOC method added after seeing these failures, applied identically to all 4 tubes (method
"rowwise"), logged in DECISIONS.md:
  * per soil row, final darkening D = -median dL over the last 10 s; only rows with D >= 3 L* are used;
  * arrival time of a row = first time after t0 when dL <= -0.5 * D and it stays there for 2 s;
  * front(t) = deepest usable row that has arrived by t; bottom reached when a row within 20 px of bottom_y has arrived.
  * pour time where the rule fails (tube 3 only): visual latest-possible time from pilot_geometry.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data/processed/pilot_videos"
RES = ROOT / "results/pilot_videos"
GEOM = json.loads((Path(__file__).with_name("pilot_geometry.json")).read_text())
SETUP = GEOM["setup"]
CHECK_T = [10, 30, 60, 120, 240]          # seconds after the pour


def lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0-255 (any shape [..., 3]) -> CIELAB (L* 0-100, a*, b*), OpenCV D65 conversion."""
    shp = rgb.shape
    x = (np.clip(rgb, 0, 255) / 255.0).astype(np.float32).reshape(-1, 1, 3)
    return cv2.cvtColor(x, cv2.COLOR_RGB2Lab).reshape(shp)


def run_med(a: np.ndarray, k: int, axis: int) -> np.ndarray:
    from scipy.ndimage import median_filter
    size = [1] * a.ndim; size[axis] = k
    return median_filter(a, size=size, mode="nearest")


def run_mean(a: np.ndarray, k: int, axis: int) -> np.ndarray:
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(a, k, axis=axis, mode="nearest")


def load(n: int) -> dict:
    d = np.load(PROC / f"strip_{n}.npz")
    return {k: d[k] for k in d.files}


def geometry(n: int) -> dict:
    g = dict(GEOM["videos"][str(n)])
    if g["soil_top_hidden"]:
        g["surface_y"] = (g["bar_y"][0] + g["bar_y"][1]) / 2
        g["surface_bounds"] = [g["bar_y"][0], g["soil_top_y"]]
    else:
        g["surface_y"] = g["soil_top_y"]
        g["surface_bounds"] = [g["soil_top_y"], g["soil_top_y"]]
    g["column_px"] = g["bottom_y"] - g["surface_y"]
    g["px_per_cm_height"] = g["column_px"] / SETUP["column_height_cm"]
    g["px_per_cm_width"] = (g["tube_outer_x"][1] - g["tube_outer_x"][0]) / SETUP["tube_diameter_cm"]
    g["height_to_width"] = g["column_px"] / (g["tube_outer_x"][1] - g["tube_outer_x"][0])
    g["column_cm_by_width_scale"] = g["column_px"] / g["px_per_cm_width"]
    lo, hi = g["bottom_y"] - np.array(g["surface_bounds"][::-1])        # column px range from the surface bounds
    g["px_per_cm_height_range"] = [float(lo / SETUP["column_height_cm"]), float(hi / SETUP["column_height_cm"])]
    return g


def prep(n: int) -> dict:
    """Brightness-corrected L*, pour time, smoothed darkening dL (shared by both methods)."""
    d, g = load(n), geometry(n)
    t, y = d["t"], d["y"]
    L = lab(d["rgb"])[..., 0]                                     # [n_t, n_rows]
    Lref = lab(d["ref"][:, None, :])[:, 0, 0]
    first = t < 1.0
    corr = Lref - np.median(Lref[first])
    Lc = L - corr[:, None]

    # ---- pour start (pre-set rule; visual fallback only where the rule finds nothing)
    zone = (y >= g["surf_zone_y"][0]) & (y <= g["surf_zone_y"][1])
    z = Lc[:, zone].mean(1)
    base = np.median(z[first])
    below = z < base - 5.0
    t0, how = None, "rule: zone above bar darkens >= 5 L* for 1 s"
    for i in np.where(below)[0]:
        j = np.searchsorted(t, t[i] + 1.0)
        if below[i:j + 1].all():
            t0 = float(t[i]); break
    if t0 is None:
        if "t_pour_visual_s" not in g:
            raise RuntimeError(f"video {n}: no pour detected and no visual pour time")
        t0, how = float(g["t_pour_visual_s"]), "visual (rule found no pour): latest possible time, see pilot_geometry.json"

    pre = (t >= t0 - 1.5) & (t <= t0 - 0.2)
    if pre.sum() < 3:
        pre = t <= t0 - 0.2
    L0 = np.median(Lc[pre], axis=0)
    dL = Lc - L0[None, :]
    dL = run_mean(dL, 7, axis=1)
    dL = run_med(dL, 5, axis=0)
    bar = (y >= g["bar_y"][0]) & (y <= g["bar_y"][1])
    soil = (y >= g["soil_top_y"]) & (y <= g["bottom_y"]) & ~bar
    return {"d": d, "g": g, "t": t, "y": y, "t0": t0, "pour_how": how, "dL": dL, "soil": soil,
            "soil_rows": np.where(soil)[0], "corr": corr, "base": float(base)}


def front_primary(P: dict) -> tuple[np.ndarray, dict]:
    """Pre-set rule: wet = dL < -0.5 W (W from the top 40 soil rows); last wet row before > 15 dry rows."""
    t, y, dL, rows = P["t"], P["y"], P["dL"], P["soil_rows"]
    end10 = t >= t[-1] - 10
    W = float(np.median(-dL[np.ix_(end10, rows[:40])]))
    wet = dL[:, rows] < -0.5 * W
    front_y = np.full(len(t), np.nan)
    for k in np.where(t >= P["t0"])[0]:
        w = wet[k]; last, dry_run = None, 0
        for r in range(len(w)):
            if w[r]:
                last, dry_run = r, 0
            else:
                dry_run += 1
                if dry_run > 15:
                    break
        if last is not None:
            front_y[k] = y[rows[last]]
    return front_y, {"W_wet_contrast_L": W, "wet_threshold_L": 0.5 * W}


def front_rowwise(P: dict) -> tuple[np.ndarray, dict]:
    """Post hoc: per-row arrival time with a per-row threshold (half that row's own final darkening)."""
    t, y, dL, rows, t0 = P["t"], P["y"], P["dL"], P["soil_rows"], P["t0"]
    end10 = t >= t[-1] - 10
    D = -np.median(dL[np.ix_(end10, rows)], axis=0)               # final darkening per row
    use = D >= 3.0
    arr = np.full(len(rows), np.nan)
    after = np.where(t >= t0)[0]
    for r in np.where(use)[0]:
        ok = dL[after, rows[r]] <= -0.5 * D[r]
        for k in np.where(ok)[0]:
            j = np.searchsorted(t[after], t[after][k] + 2.0)
            if ok[k:j].all():
                arr[r] = t[after][k]; break
    yr = y[rows]
    front_y = np.full(len(t), np.nan)
    for k in after:
        hit = arr <= t[k]
        if hit.any():
            front_y[k] = yr[hit].max()
    return front_y, {"rows_soil": int(len(rows)), "rows_usable_D3": int(use.sum()),
                     "rows_arrived": int(np.isfinite(arr).sum()), "D_median_L": float(np.median(D)),
                     "row_arrival_s": arr - t0, "row_y": yr}


def analyse(n: int, method: str = "primary") -> tuple[dict, pd.DataFrame]:
    P = prep(n); g, t, t0, d = P["g"], P["t"], P["t0"], P["d"]
    front_y, extra = (front_primary if method == "primary" else front_rowwise)(P)
    fy = pd.Series(front_y).cummax().to_numpy()                    # running max (a front does not retreat)
    depth_px = fy - g["surface_y"]
    df = pd.DataFrame({"t_video_s": t, "t_since_pour_s": t - t0, "front_y_px_raw": front_y, "front_y_px": fy,
                       "depth_cm": depth_px / g["px_per_cm_height"], "depth_frac": depth_px / g["column_px"]})
    tol = 10 if method == "primary" else 20
    reached = np.where(fy >= g["bottom_y"] - tol)[0]
    t_bottom = float(t[reached[0]] - t0) if len(reached) else None

    # ---- dry colour (before the pour), visible soil rows with 15 px margins
    y = P["y"]; dry_t = t < t0 - 0.5
    rows = P["soil"] & (y >= g["soil_top_y"] + 15) & (y <= g["bottom_y"] - 15) & ~((y >= g["bar_y"][0] - 15) & (y <= g["bar_y"][1] + 15))
    dry = lab(d["rgb"][np.ix_(dry_t, rows)]).reshape(-1, 3).mean(0)
    info = {"video": n, "method": method, "t_pour_s": t0, "t_pour_how": P["pour_how"], "duration_s_strip": float(t[-1]),
            "pour_zone_baseline_L": P["base"], "n_dry_frames": int(dry_t.sum()),
            "dry_L": float(dry[0]), "dry_a": float(dry[1]), "dry_b": float(dry[2]),
            "t_front_bottom_s": t_bottom, "ref_L_change_max": float(np.abs(P["corr"]).max()),
            "geometry": {k: (v if not isinstance(v, np.generic) else float(v)) for k, v in g.items()}}
    info.update({k: v for k, v in extra.items() if not isinstance(v, np.ndarray)})
    if method == "rowwise":
        pd.DataFrame({"row_y_px": extra["row_y"], "depth_cm": (extra["row_y"] - g["surface_y"]) / g["px_per_cm_height"],
                      "arrival_s_since_pour": extra["row_arrival_s"]}).to_csv(RES / f"row_arrival_{n}.csv", index=False)
    return info, df


def spacetime_image(n: int, info: dict, df: pd.DataFrame, t_end: float | None = None) -> None:
    """Space-time image: x = time (0.1 s per column), y = strip rows; saved as plain PNG (no axes)."""
    d = load(n)
    img = np.clip(d["rgb"], 0, 255).astype(np.uint8).transpose(1, 0, 2)[:, :, ::-1]    # rows x time, BGR
    cv2.imwrite(str(RES / f"spacetime_{n}.png"), img)


def swatch(n: int, info: dict) -> None:
    d, g = load(n), geometry(n)
    first = d["first"]                                            # BGR crop: rows 200:1060, cols tube_x0-40:tube_x1+40
    x0 = g["strip_x"][0] - (g["tube_x"][0] - 40)
    ylo = max(g["soil_top_y"], g["bar_y"][1]) + 20 - 200
    patch = first[ylo:ylo + 200, x0:x0 + 60]
    flat = np.zeros_like(patch)
    rgb = cv2.cvtColor(np.array([[[info["dry_L"], info["dry_a"], info["dry_b"]]]], np.float32), cv2.COLOR_Lab2RGB)[0, 0]
    flat[:] = (np.clip(rgb, 0, 1) * 255)[::-1].astype(np.uint8)
    cv2.imwrite(str(RES / f"swatch_{n}.png"), np.hstack([patch, flat]))


def summarise(n: int, inf: dict, df: pd.DataFrame, window: float, usable: float) -> dict:
    g = inf["geometry"]; tb = inf["t_front_bottom_s"]
    reached = tb is not None and tb <= window
    fit = df[(df.t_since_pour_s >= 0) & (df.t_since_pour_s <= (tb if reached else window)) & df.depth_cm.notna()]
    S = c = r2 = np.nan
    if len(fit) >= 5 and fit.depth_cm.nunique() > 1:
        X = np.column_stack([np.sqrt(fit.t_since_pour_s), np.ones(len(fit))])
        (S, c), *_ = np.linalg.lstsq(X, fit.depth_cm.to_numpy(), rcond=None)
        pred = X @ np.array([S, c])
        r2 = 1 - ((fit.depth_cm - pred) ** 2).sum() / ((fit.depth_cm - fit.depth_cm.mean()) ** 2).sum()
    end = df[df.t_since_pour_s <= window].iloc[-1]
    rnd = lambda v, k: round(float(v), k) if pd.notna(v) else np.nan
    row = {"video": f"soil-test-{n}", "method": inf["method"], "t_pour_s": round(inf["t_pour_s"], 2), "t_pour_how": inf["t_pour_how"],
           "usable_s": round(usable, 1), "common_window_s": round(window, 1),
           "t_front_bottom_s": round(tb, 1) if reached else np.nan,
           "front_bottom_status": "reached" if reached else "not reached within window",
           "depth_end_window_cm": rnd(end.depth_cm, 2), "depth_end_window_frac": rnd(end.depth_frac, 3),
           "S_cm_per_sqrt_s": rnd(S, 4), "S_fit_intercept_cm": rnd(c, 3), "S_fit_R2": rnd(r2, 3),
           "S_fit_n_points": len(fit), "S_fit_n_distinct_depths": int(fit.depth_cm.nunique()),
           "S_fit_t_range_s": f"{fit.t_since_pour_s.min():.1f}-{fit.t_since_pour_s.max():.1f}" if len(fit) else ""}
    for tc in CHECK_T:
        if tc > window:
            row[f"depth_{tc}s_cm"] = row[f"depth_{tc}s_frac"] = np.nan; continue
        k = (df.t_since_pour_s - tc).abs().idxmin()
        row[f"depth_{tc}s_cm"] = rnd(df.depth_cm[k], 2); row[f"depth_{tc}s_frac"] = rnd(df.depth_frac[k], 3)
    row.update({"dry_L": round(inf["dry_L"], 1), "dry_a": round(inf["dry_a"], 1), "dry_b": round(inf["dry_b"], 1),
                "dry_colour_frames": inf["n_dry_frames"],
                "scale": "soil column height = 3.2 cm", "px_per_cm_height": round(g["px_per_cm_height"], 1),
                "px_per_cm_height_range": "-".join(f"{v:.1f}" for v in g["px_per_cm_height_range"]),
                "px_per_cm_width_check": round(g["px_per_cm_width"], 1), "height_to_width": round(g["height_to_width"], 2),
                "column_cm_if_width_scale": round(g["column_cm_by_width_scale"], 2),
                "column_top_hidden_by_bar": g["soil_top_hidden"],
                "wet_contrast_L": rnd(inf.get("W_wet_contrast_L", np.nan), 1),
                "rows_usable_of_soil": f'{inf["rows_usable_D3"]}/{inf["rows_soil"]}' if "rows_soil" in inf else "",
                "ref_L_change_max": round(inf["ref_L_change_max"], 1)})
    return row


if __name__ == "__main__":
    RES.mkdir(parents=True, exist_ok=True)
    out, infos = {}, {}
    for n in (1, 2, 3, 4):
        for m in ("primary", "rowwise"):
            out[(n, m)] = analyse(n, m)
            infos[f"{n}_{m}"] = out[(n, m)][0]
    t0 = {n: out[(n, "rowwise")][0]["t_pour_s"] for n in (1, 2, 3, 4)}
    usable = {n: out[(n, "rowwise")][0]["duration_s_strip"] - t0[n] for n in t0}
    window = min(usable.values())
    rows = []
    for (n, m), (inf, df) in out.items():
        df.to_csv(RES / f"front_{n}_{m}.csv", index=False)
        rows.append(summarise(n, inf, df, window, usable[n]))
        if m == "rowwise":
            spacetime_image(n, inf, df); swatch(n, inf)
    pd.DataFrame(rows).to_csv(RES / "measurements.csv", index=False)
    (RES / "analyse_info.json").write_text(json.dumps(infos, indent=1, default=float))
    print(pd.DataFrame(rows).T.to_string())
