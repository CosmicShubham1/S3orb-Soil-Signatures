"""Drydown identification and exponential fits, following McColl et al. (2017, GRL 44:3682), Sect. 2.1 and 2.3.
Rules copied verbatim into DECISIONS.md (12 Dec 2026); readings (a)-(g) and the missing-rule fills are logged
there too. Summary of what this module does for ONE pixel:

  quality   keep a retrieval if the stored EE retrieval_qual_flag == 0 (= NSIDC recommended quality) and
            vegetation_water_content <= 5 kg/m2 and soil moisture is a valid number
  thinning  f = valid observations / days in the period; if f > 1/3, keep each observation with
            probability (1/3)/f (numpy generator, seed given by the caller)
  identify  a drydown starts at an observation reached by a positive increment and continues while
            increments are <= 0 or positive but < 5 % of the pixel's observed range (max - min); it ends
            before the first positive increment >= 5 % of range, before a gap of > 6 days between
            consecutive observations (OUR rule, not McColl's; sensitivity: no limit), or at the series end
  keep      preceding positive increment >= 0.08 and at least 4 observations
  fit       theta(t) = dtheta * exp(-t / tau) + theta_w, dtheta FIXED to the preceding increment,
            tau > 0 and min_full <= theta_w < min_drydown, scipy curve_fit (trust region reflective),
            t = days since the first drydown observation
  retain    R2 of the fit >= 0.7
  pixel     medians of tau, theta_w, dtheta where >= 3 retained drydowns
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

from src.track3_smap import common as C


def quality_mask(sm, flag, vwc, ignore_flag=False):
    """True where a retrieval passes the quality rule (ignore_flag=True: sensitivity run, any non-missing
    retrieval; the VWC rule is kept)."""
    flag_ok = np.ones(np.shape(sm), bool) if ignore_flag else np.isin(np.rint(flag).astype(np.int64), C.GOOD_FLAGS)
    return flag_ok & (vwc >= 0) & (vwc <= C.VWC_MAX) & np.isfinite(sm) & (sm > C.NODATA_F / 2) & (sm >= 0)


def thin(days: np.ndarray, n_days_period: int, rng) -> np.ndarray:
    """Boolean keep-mask for the valid observations of one pixel (McColl et al. thinning, reading (g))."""
    f = len(days) / n_days_period
    if f <= C.TARGET_F:
        return np.ones(len(days), bool)
    return rng.random(len(days)) < C.TARGET_F / f


def _model(t, tau, theta_w, dtheta):
    return dtheta * np.exp(-t / tau) + theta_w


def identify(t: np.ndarray, th: np.ndarray, max_gap=C.MAX_GAP_DAYS):
    """Yield (start, end_inclusive, dtheta) index ranges of candidate drydowns (before the keep rules).
    max_gap: a drydown also ends where the next observation is more than max_gap days later (our rule;
    None = no limit). The gap is measured on the series used for detection (after quality filter and thinning)."""
    rng_full = th.max() - th.min()
    small = C.SMALL_POS_FRAC * rng_full
    inc = np.diff(th)
    i, n = 1, len(th)
    while i < n:
        if inc[i - 1] > 0:            # observation i is reached by a positive increment -> candidate start
            j = i
            while j + 1 < n and (inc[j] <= 0 or inc[j] < small) and (max_gap is None or t[j + 1] - t[j] <= max_gap):
                j += 1
            yield i, j, float(inc[i - 1])
            i = j + 1
        else:
            i += 1


def fit_drydown(t, th, dtheta, theta_min_full):
    """Fit tau and theta_w with dtheta fixed. Returns (tau, theta_w, r2, theta_w_fixed) or None.
    If the drydown contains the pixel's full-period minimum, the McColl interval for theta_w
    (min_full <= theta_w < min_drydown) is empty; then theta_w is fixed at min_full and only tau is fitted
    (reading (i), DECISIONS.md, flagged per drydown)."""
    tt = t - t[0]
    lo_w, hi_w = theta_min_full, th.min()
    fixed = not hi_w > lo_w
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            if fixed:
                (tau,), _ = curve_fit(lambda x, a: _model(x, a, lo_w, dtheta), tt, th, p0=(max(tt[-1] / 2, 1.0),),
                                      bounds=([1e-6], [np.inf]), method="trf", maxfev=10000)
                tw = lo_w
            else:
                hi_w = hi_w - 1e-9 * max(1.0, abs(hi_w))      # strictly below the drydown minimum
                p0 = (max(tt[-1] / 2, 1.0), lo_w + 0.5 * (hi_w - lo_w))
                (tau, tw), _ = curve_fit(lambda x, a, b: _model(x, a, b, dtheta), tt, th, p0=p0,
                                         bounds=([1e-6, lo_w], [np.inf, hi_w]), method="trf", maxfev=10000)
    except (RuntimeError, ValueError):
        return None
    pred = _model(tt, tau, tw, dtheta)
    ss_tot = float(np.sum((th - th.mean()) ** 2))
    r2 = 1 - float(np.sum((th - pred) ** 2)) / ss_tot if ss_tot > 0 else np.nan
    return float(tau), float(tw), r2, bool(fixed)


def pixel_drydowns(days, sm, flag, vwc, n_days_period, rng, max_gap=C.MAX_GAP_DAYS, ignore_flag=False):
    """All drydowns of one pixel. days: datetime64[D] (n,), sm/flag/vwc: (n,).
    Returns (list of dict per candidate with keep reasons, n_valid, n_after_thinning)."""
    ok = quality_mask(sm, flag, vwc, ignore_flag)
    d, th = days[ok], sm[ok].astype(float)
    n_valid = int(ok.sum())
    if n_valid < C.MIN_OBS + 1:
        return [], n_valid, n_valid
    keep = thin(d, n_days_period, rng)
    d, th = d[keep], th[keep]
    t = (d - d[0]).astype(float)
    out = []
    for s, e, dth in identify(t, th, max_gap):
        rec = {"start": str(d[s]), "end": str(d[e]), "n_obs": e - s + 1, "dtheta": dth,
               "length_days": float(t[e] - t[s]), "tau": np.nan, "theta_w": np.nan, "r2": np.nan,
               "theta_w_fixed": False}
        if dth < C.MIN_INCREMENT:
            rec["status"] = "increment<0.08"
        elif rec["n_obs"] < C.MIN_OBS:
            rec["status"] = "n_obs<4"
        else:
            f = fit_drydown(t[s:e + 1], th[s:e + 1], dth, th.min())
            if f is None:
                rec["status"] = "fit_failed"
            else:
                rec["tau"], rec["theta_w"], rec["r2"], rec["theta_w_fixed"] = f
                rec["status"] = "kept" if f[2] >= C.MIN_R2 else "r2<0.7"
        out.append(rec)
    return out, n_valid, int(keep.sum())


def pixel_summary(recs: list[dict]) -> dict:
    kept = [r for r in recs if r["status"] == "kept"]
    s = {"n_candidates": len(recs), "n_kept": len(kept)}
    if len(kept) >= C.MIN_DRYDOWNS:
        for k in ("tau", "theta_w", "dtheta"):
            v = np.array([r[k] for r in kept])
            s[f"{k}_median"] = float(np.median(v))
        tau = np.array([r["tau"] for r in kept])
        s["tau_iqr"] = float(np.subtract(*np.percentile(tau, [75, 25])))
    return s


# ---------------------------------------------------------------- sensitivity: Shellito et al. (2018) rain rule
SH_EVENT_MM = 5.0      # 'the event precipitation depth must surpass 5 mm in a 24 h period'
SH_STOP_MM = 2.0       # 'end a day before 2 mm or more additional precipitation accumulates'
SH_MIN_DAYS = 3        # 'the dry period must be at least 3 days long'


def shellito_periods(rain_days: np.ndarray, rain: np.ndarray):
    """Dry periods (start_day, end_day inclusive, event_first_day) from daily rain (mm/d), Shellito et al. (2018):
    an event is a run of consecutive days with rain > 0 that contains a day > 5 mm; the dry period starts the day
    after the run and ends the day before the cumulative rain since its start reaches >= 2 mm (or at the series
    end); kept if >= 3 days long. Readings logged in DECISIONS.md (run definition, CHIRPS day boundary)."""
    r = np.where(np.isfinite(rain) & (rain >= 0), rain, np.nan)
    n, k = len(r), 0
    while k < n:
        if not (r[k] > SH_EVENT_MM):
            k += 1; continue
        a = k
        while a - 1 >= 0 and r[a - 1] > 0:
            a -= 1
        L = k
        while L + 1 < n and r[L + 1] > 0:
            L += 1
        s = L + 1
        if s >= n:
            break
        cum, e = 0.0, s
        while e < n:
            cum += 0.0 if np.isnan(r[e]) else r[e]
            if cum >= SH_STOP_MM:
                break
            e += 1
        end = e - 1                       # the day before 2 mm accumulates (or the last day)
        if end - s + 1 >= SH_MIN_DAYS:
            yield rain_days[s], rain_days[end], rain_days[a]
        k = max(e, s + 1)


def pixel_drydowns_shellito(days, sm, flag, vwc, rain_days, rain, n_days_period, rng, max_pre_gap=C.MAX_GAP_DAYS):
    """Drydowns from rain-defined dry periods (sensitivity run). Same quality filter, thinning and exponential
    fit as the primary run; dtheta = first observation in the dry period minus the last observation before the
    event's first rain day (within 6 days; else 'no_pre_obs'); dtheta must be > 0 ('no_rise'); no 0.08 rule;
    >= 4 observations; R2 >= 0.7."""
    ok = quality_mask(sm, flag, vwc)
    d, th = days[ok], sm[ok].astype(float)
    if len(d) < C.MIN_OBS + 1:
        return [], len(d), len(d)
    keep = thin(d, n_days_period, rng)
    d, th = d[keep], th[keep]
    out = []
    for s, e, ev in shellito_periods(rain_days, rain):
        m = (d >= s) & (d <= e)
        rec = {"start": str(s), "end": str(e), "n_obs": int(m.sum()), "dtheta": np.nan, "length_days": float((e - s).astype(int) + 1),
               "tau": np.nan, "theta_w": np.nan, "r2": np.nan, "theta_w_fixed": False}
        pre = np.nonzero(d < ev)[0]
        if not m.any():
            rec["status"] = "n_obs<4"
        elif len(pre) == 0 or (ev - d[pre[-1]]).astype(int) > max_pre_gap:
            rec["status"] = "no_pre_obs"
        else:
            idx = np.nonzero(m)[0]
            dth = float(th[idx[0]] - th[pre[-1]]); rec["dtheta"] = dth
            if dth <= 0:
                rec["status"] = "no_rise"
            elif len(idx) < C.MIN_OBS:
                rec["status"] = "n_obs<4"
            else:
                t = (d[idx] - d[idx[0]]).astype(float)
                f = fit_drydown(t, th[idx], dth, th.min())
                if f is None:
                    rec["status"] = "fit_failed"
                else:
                    rec["tau"], rec["theta_w"], rec["r2"], rec["theta_w_fixed"] = f
                    rec["status"] = "kept" if f[2] >= C.MIN_R2 else "r2<0.7"
        out.append(rec)
    return out, int(ok.sum()), int(keep.sum())
