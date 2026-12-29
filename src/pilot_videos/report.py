"""Stage 3 of the pilot tube-video pipeline: infer soil identities and draw the figures.

4-soil pilot, one tube per soil, no repeats. Soil identities are inferred from absorption behaviour and colour,
not verified. Rules (Shubham's brief, 13 Dec 2026; margins fixed here before reading the measurements):
  red soil   : the tube with the highest dry a*; "clearly highest" = at least 3 a* units above the next tube.
               confidence high if the margin is >= 6, medium if 3-6; otherwise no red assignment.
  sandy soil : the fastest tube = earliest time for the front to reach the bottom (tubes that never reach it are slower),
               checked against the highest S. high if it reaches the bottom in at most half the time of the next tube
               and also has the highest S; medium if time and S agree with a smaller margin; low if they disagree.
  loamy/farm : the remaining two; this pilot has no rule that tells loamy from farm soil, so both are reported as
               "loamy or farm soil (not separable from this test)" and the observed differences are listed.
  conflict   : if the same tube is both the clearly reddest and the fastest, both are reported, nothing is forced.
Inputs : results/pilot_videos/measurements.csv, front_<n>.csv, spacetime_<n>.png, swatch_<n>.png
Outputs: results/pilot_videos/pilot_results.csv; figures/pilot_fig1_front_vs_time, pilot_fig2_front_vs_sqrt_t,
         pilot_fig3_spacetime (PNG + PDF)
    python -m src.pilot_videos.report
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/pilot_videos"
FIG = ROOT / "figures"
COL = {1: "#257de0", 2: "#f47230", 3: "#00b894", 4: "#f2a600"}       # categorical slots 1-4, fixed order by tube
LABEL_BLIND = "4-soil pilot, one tube per soil, no repeats. Soil identities are inferred from absorption behaviour and colour, not verified."
LABEL = ("4-soil pilot, one tube per soil, no repeats. Red confirmed (soil-test-3); other identities inferred from colour and speed, "
         "not verified.")
KEY = ROOT / "soil-test/soil_key.csv"            # soil key given by Shubham AFTER the blind analysis (14 Dec 2026)
FIG_LABEL = {"confirmed": "{soil} ✓", "inferred": "likely {soil}"}
# Did the blind inference (made before the key was known) match the key? Wording fixed 14 Dec 2026 from the
# blind columns below; both sides except soil-test-3 are inferences, so "matched" can only mean "consistent".
MATCH = {
    "soil-test-1": "consistent: blind said loamy or farm; key says likely loamy (both unverified)",
    "soil-test-2": "no: blind said loamy or farm; key says likely sandy (unverified)",
    "soil-test-3": "partly: blind flagged red OR sandy (conflict, not resolved); red now confirmed",
    "soil-test-4": "no: with tube 3 red, blind said sandy; key says likely black (black was not in the blind soil list)",
}
SETUP = "20 g soil, 5 mL water, 3.2 cm column, 2.5 cm tube"


def top_down(n: int) -> float:
    """Spearman correlation between row depth and row arrival time (rowwise method). >= 0.8 = a top-down front."""
    from scipy.stats import spearmanr
    r = pd.read_csv(RES / f"row_arrival_{n}.csv").dropna()
    return float(spearmanr(r.depth_cm, r.arrival_s_since_pour).correlation)


def infer(meas: pd.DataFrame) -> pd.DataFrame:
    """Rules from the brief, applied to the rowwise method (the only method that ran on all 4 tubes)."""
    m = meas[meas.method == "rowwise"].copy().reset_index(drop=True)
    prim = meas[meas.method == "primary"].set_index("video")
    m["n"] = m.video.str[-1].astype(int)
    m["hue_deg"] = np.degrees(np.arctan2(m.dry_b, m.dry_a)).round(1)          # h_ab: smaller = redder
    m["chroma"] = np.hypot(m.dry_a, m.dry_b).round(1)
    m["spearman_depth_arrival"] = [round(top_down(n), 3) for n in m.n]
    m["front_top_down"] = m.spearman_depth_arrival >= 0.8
    m["S_valid"] = m.front_top_down & m.S_cm_per_sqrt_s.notna()
    m["S_reported"] = m.S_cm_per_sqrt_s.where(m.S_valid)
    m["primary_t_front_bottom_s"] = m.video.map(prim.t_front_bottom_s)
    m["primary_S"] = m.video.map(prim.S_cm_per_sqrt_s)
    m["primary_status"] = m.video.map(lambda v: "ok (checked on frames)" if v in ("soil-test-1", "soil-test-2")
                                      else "FAILED (see DECISIONS.md 14 Dec 2026)")
    M = m.set_index("n")

    # red: clearly highest a* (>= 3 above the next)
    a = M.dry_a.sort_values(ascending=False); red_margin = a.iloc[0] - a.iloc[1]
    red_rule = a.index[0] if red_margin >= 3 else None
    hue_red = M.hue_deg.idxmin()
    # fastest: earliest bottom; highest valid S
    fast = M.t_front_bottom_s.fillna(np.inf).idxmin()
    s_top = M.S_reported.idxmax()
    conflict = fast == hue_red or (red_rule is not None and fast == red_rule)
    order = M.t_front_bottom_s.sort_values()
    notes = {
        "red_rule": (f"soil-test-{red_rule} clearly highest a*" if red_rule else
                     f"no tube clearly highest a*: soil-test-{a.index[0]} {a.iloc[0]:.1f} vs soil-test-{a.index[1]} {a.iloc[1]:.1f} (margin {red_margin:.1f} < 3)"),
        "hue": f"reddest hue h_ab = soil-test-{hue_red} ({M.hue_deg[hue_red]:.0f} deg; others " +
               ", ".join(f"{M.hue_deg[k]:.0f}" for k in M.index if k != hue_red) + " deg)",
        "fast": f"fastest to the bottom = soil-test-{fast} ({M.t_front_bottom_s[fast]:.1f} s); order " +
                ", ".join(f"{k}: {v:.1f} s" for k, v in order.items()),
        "S": f"highest valid S = soil-test-{s_top} ({M.S_reported[s_top]:.3f} cm/s^0.5)",
    }
    ident, conf = {}, {}
    if conflict:
        # Reading A (speed first): fast = sandy, red not identifiable unless the a* rule picks a tube.
        # Reading B (colour first): fast = red; sandy = fastest top-down tube among the rest.
        rest_fast = M.drop(index=fast).t_front_bottom_s.idxmin()
        ident[fast], conf[fast] = "red or sandy soil (CONFLICT: fastest and reddest hue)", "low"
        ident[rest_fast], conf[rest_fast] = "sandy soil only if soil-test-%d is red; otherwise red, loamy or farm" % fast, "low"
        for k in M.index.difference([fast, rest_fast]):
            ident[k], conf[k] = "loamy or farm soil (not separable from this test)" + \
                ("; red not excluded (highest a*)" if k == a.index[0] else ""), "low"
    else:
        for k in M.index:
            ident[k], conf[k] = "loamy or farm soil (not separable from this test)", "n/a"
        ident[fast], conf[fast] = "sandy soil", "high" if (fast == s_top) else "low"
        if red_rule is not None:
            ident[red_rule], conf[red_rule] = "red soil", "high" if red_margin >= 6 else "medium"
    m["identity"] = m.n.map(ident); m["confidence"] = m.n.map(conf)
    def ev(r):
        t = (f"front at bottom {r.t_front_bottom_s:.1f} s after pour" if pd.notna(r.t_front_bottom_s)
             else f"front not at bottom within {r.common_window_s:.0f} s")
        sv = f"S {r.S_reported:.3f} cm/s^0.5 (R2 {r.S_fit_R2:.2f})" if r.S_valid else \
             f"no top-down front (Spearman depth vs arrival {r.spearman_depth_arrival:.2f}), S not defined"
        return (f"dry L* {r.dry_L:.1f}, a* {r.dry_a:.1f}, b* {r.dry_b:.1f}, hue {r.hue_deg:.0f} deg; {t}; {sv}; "
                f"depth at 10 s {r.depth_10s_cm:.2f} cm ({r.depth_10s_frac:.2f})")
    m["evidence"] = m.apply(ev, axis=1)
    m["inference_notes"] = " | ".join(notes.values()) + (" | CONFLICT: the fastest tube is also the reddest by hue; not forced." if conflict else "")
    m["label"] = LABEL_BLIND; m["setup"] = SETUP
    m = m.rename(columns={"identity": "blind_identity", "confidence": "blind_confidence", "evidence": "blind_evidence",
                          "inference_notes": "blind_inference_notes", "label": "blind_label"})
    if KEY.exists():                              # add the post-blind key; measurements and blind columns unchanged
        k = pd.read_csv(KEY).set_index("video")
        m["soil_key"] = m.video.map(k.soil)
        m["key_status"] = m.video.map(k.status)
        m["key_confidence"] = m.video.map(k.confidence)
        m["blind inference matched?"] = m.video.map(MATCH)
        m["fig_label"] = [FIG_LABEL[st].format(soil=so.replace(" soil", "")) for so, st in zip(m.soil_key, m.key_status)]
        m["label"] = LABEL
    return m.drop(columns="n")


def short(identity: str) -> str:
    if identity.startswith("red or sandy"): return "red or sandy, conflict"
    if identity.startswith("sandy soil only if"): return "sandy if the other fast tube is red"
    if identity.startswith("loamy or farm"): return "loamy or farm"
    return identity.replace(" soil", "")


def figures(m: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8a8a", "axes.labelcolor": "#2b2b2b", "xtick.color": "#555", "ytick.color": "#555"})
    win = float(m.common_window_s.iloc[0])
    lab = {int(r.video[-1]): (f"{r.video} ({r.fig_label})" if "fig_label" in m else f"{r.video} (inferred: {short(r.blind_identity)})")
           for r in m.itertuples()}
    fr = {n: pd.read_csv(RES / f"front_{n}_rowwise.csv") for n in lab}
    frp = {n: pd.read_csv(RES / f"front_{n}_primary.csv") for n in (1, 2)}
    import textwrap
    wrap = lambda txt, w=150: "\n".join(textwrap.wrap(txt, w))
    foot = f"{LABEL} Setup: {SETUP}. Depth scale: soil column height = 3.2 cm (per video). Common window {win:.0f} s after the pour."

    # ---- Figure 1: depth vs time
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for n, df in fr.items():
        d = df[(df.t_since_pour_s >= 0) & (df.t_since_pour_s <= win)]
        ax.plot(d.t_since_pour_s, d.depth_cm, color=COL[n], lw=2, label=lab[n])
        if n in frp:
            q = frp[n][(frp[n].t_since_pour_s >= 0) & (frp[n].t_since_pour_s <= win)]
            ax.plot(q.t_since_pour_s, q.depth_cm, color=COL[n], lw=1, ls="--", alpha=.8)
    ax.axhline(3.2, color="#9a9a9a", lw=1, ls="--"); ax.text(win, 3.25, "bottom of soil column (3.2 cm)", ha="right", va="top", fontsize=7.5, color="#666")
    ax.set_xlabel("time since pour (s)"); ax.set_ylabel("wetting-front depth (cm)"); ax.set_ylim(3.45, 0); ax.set_xlim(0, win)
    ax.grid(color="#e6e6e6", lw=.6); ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("Wetting front in the centre strip of each tube\nsolid: row-wise method (all tubes); dashed: pre-set rule (tubes 1-2)", fontsize=10, loc="left")
    ax.annotate("soil-test-3 (red) wets from the bottom up\n(no top-down front)", xy=(5, 2.0), xytext=(28, 2.75), fontsize=7.5, color="#555",
                arrowprops=dict(arrowstyle="-", color="#999", lw=.7))
    fig.text(0.01, 0.005, wrap(foot, 140), fontsize=6.8, color="#555", va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"pilot_fig1_front_vs_time.{ext}", dpi=200)
    plt.close(fig)

    # ---- Figure 2: depth vs sqrt(t) with fits
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for r in m.itertuples():
        n = int(r.video[-1]); df = fr[n]
        tmax = r.t_front_bottom_s if pd.notna(r.t_front_bottom_s) else win
        d = df[(df.t_since_pour_s >= 0) & (df.t_since_pour_s <= tmax) & df.depth_cm.notna()]
        ax.plot(np.sqrt(d.t_since_pour_s), d.depth_cm, ".", ms=2.5, color=COL[n], alpha=.5,
                label=None if r.S_valid else f"{lab[n]}: no top-down front, S not defined")
        if r.S_valid:
            xx = np.linspace(np.sqrt(d.t_since_pour_s.min()), np.sqrt(tmax), 50)
            ax.plot(xx, r.S_cm_per_sqrt_s * xx + r.S_fit_intercept_cm, color=COL[n], lw=2,
                    label=f"{lab[n]}: S = {r.S_reported:.3f} cm/s^0.5 (R² {r.S_fit_R2:.2f}, n = {r.S_fit_n_points})")
    ax.set_xlabel("√(time since pour) (s^0.5)"); ax.set_ylabel("wetting-front depth (cm)"); ax.set_ylim(3.45, 0)
    ax.grid(color="#e6e6e6", lw=.6); ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.set_title("Front depth vs √t, fit z = S√t + c before the front reaches the bottom", fontsize=11, loc="left")
    fig.text(0.01, 0.005, wrap(foot + " R² is descriptive (10 Hz samples are serially correlated).", 140), fontsize=6.8, color="#555", va="bottom")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"pilot_fig2_front_vs_sqrt_t.{ext}", dpi=200)
    plt.close(fig)

    # ---- Figure 3: space-time images + dry swatches
    import json
    info = json.loads((RES / "analyse_info.json").read_text())
    fig = plt.figure(figsize=(11, 7.2))
    gs = fig.add_gridspec(2, 4, width_ratios=[5, .55, 5, .55], wspace=.12, hspace=.42)
    for k, n in enumerate(sorted(lab)):
        r, c = divmod(k, 2)
        ax = fig.add_subplot(gs[r, 2 * c]); axs = fig.add_subplot(gs[r, 2 * c + 1])
        img = plt.imread(RES / f"spacetime_{n}.png")
        t = pd.read_csv(RES / f"front_{n}_rowwise.csv").t_video_s
        g = info[f"{n}_rowwise"]["geometry"]; y0 = 250
        ax.imshow(img, aspect="auto", extent=[t.iloc[0], t.iloc[-1], y0 + img.shape[0], y0])
        df = fr[n]; tp = info[f"{n}_rowwise"]["t_pour_s"]
        ax.plot(df.t_video_s, df.front_y_px, color="#00e5ff", lw=1.2)
        ax.axvline(tp, color="#ffffff", lw=.8, ls=":"); ax.axvline(tp + win, color="#ffffff", lw=.8, ls="--")
        ax.set_ylim(g["bottom_y"] + 40, 300)
        yt = [g["surface_y"] + f * g["column_px"] for f in (0, .25, .5, .75, 1)]
        ax.set_yticks(yt); ax.set_yticklabels([f"{f * 3.2:.1f}" for f in (0, .25, .5, .75, 1)], fontsize=7.5)
        ax.set_ylabel("depth (cm)", fontsize=8); ax.set_xlabel("video time (s)", fontsize=8); ax.tick_params(labelsize=7.5)
        ax.set_title(lab[n], fontsize=9, loc="left")
        sw = plt.imread(RES / f"swatch_{n}.png"); axs.imshow(sw, aspect="auto"); axs.set_xticks([]); axs.set_yticks([])
        axs.set_title(f"dry L* {info[f'{n}_rowwise']['dry_L']:.0f}\na* {info[f'{n}_rowwise']['dry_a']:.1f}\nb* {info[f'{n}_rowwise']['dry_b']:.0f}", fontsize=7)
    fig.suptitle("Space-time images of the centre strip (cyan = row-wise front; dotted = pour; dashed = end of common window)",
                 fontsize=10, x=0.01, ha="left")
    fig.text(0.01, 0.005, wrap(foot + " Swatch: strip patch from the first frame (left) and its mean colour (right); camera not colour-calibrated.", 190),
             fontsize=6.8, color="#555", va="bottom")
    fig.subplots_adjust(left=.05, right=.97, top=.86, bottom=.12)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"pilot_fig3_spacetime.{ext}", dpi=170)
    plt.close(fig)


def exposure_check() -> pd.DataFrame:
    """Background-patch CIELAB over the first 1 s of each video (same conversion as analyse.py): is a dark tube dark
    because of the soil or because of the camera exposure?"""
    from src.pilot_videos.analyse import lab, load
    rows = []
    for n in (1, 2, 3, 4):
        d = load(n); ref = d["ref"][d["t"] < 1.0].mean(0)
        L, a, b = lab(ref[None, None, :])[0, 0]
        rows.append({"video": f"soil-test-{n}", "background_L": round(float(L), 1), "background_a": round(float(a), 1),
                     "background_b": round(float(b), 1)})
    out = pd.DataFrame(rows); out.to_csv(RES / "exposure_check.csv", index=False)
    return out


if __name__ == "__main__":
    print(exposure_check().to_string())
    m = pd.read_csv(RES / "measurements.csv")
    out = infer(m)
    out.to_csv(RES / "pilot_results.csv", index=False)
    figures(out)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 200)
    print(out[["video", "blind_identity", "soil_key", "key_status", "key_confidence", "blind inference matched?", "fig_label"]].to_string())
