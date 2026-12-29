"""Figures for Paper 1 and the end-sem presentation, from SAVED results and data only.

No training, no synthetic data: every value plotted is read from data/processed/ or results/track1_swig/.
Each figure is written as PNG (300 dpi) and PDF to figures/, named fig01_... fig11_...

Run from the project root:
    python -m src.track1_swig.make_figures            # all figures
    python -m src.track1_swig.make_figures 5 8        # only figures 5 and 8

Colour scheme (validated with the dataviz palette checker, all-pairs, light background):
    feature set a (fit: S, Ks/B, A, R2) = blue  #257de0
    feature set b (shape on sqrt(t) grid) = orange #f47230
    feature set c (a + b)                 = aqua  #00b894
    CNN bars carry a hatch; LightGBM bars are solid; majority / mean baseline = grey.
Selection rules for example curves (fixed, not chosen by eye):
    Fig 3: per texture class, the kept curve whose I(T) is the class median (ties: lowest curve_id).
    Fig 4: per group, the kept curve whose window-fit R2 is closest to the group median (ties: lowest id).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

from src.common.config import DATA_PROCESSED, FIGURES, RESULTS_SWIG, SWIG_RAW  # noqa: E402
from src.track1_swig.features import WINDOW_H, fit_curve  # noqa: E402

SEC = RESULTS_SWIG / "secondary"
FS_COL = {"a": "#257de0", "b": "#f47230", "c": "#00b894"}
FS_NAME = {"a": "a: fit (S, K/B, R²)", "b": "b: curve shape", "c": "c: fit + shape"}
GREY, TEXT, TEXT2, GRID = "#8c8c8c", "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGE = LinearSegmentedColormap.from_list("bwr_s3orb", ["#ec4647", "#efefef", "#257de0"])
MODELS = [("lgbm", "a"), ("lgbm", "b"), ("lgbm", "c"), ("cnn", "b"), ("cnn", "c")]
MODEL_LABEL = {("baseline", "none"): "Majority/mean", ("lgbm", "a"): "LGBM a", ("lgbm", "b"): "LGBM b",
               ("lgbm", "c"): "LGBM c", ("cnn", "b"): "CNN b", ("cnn", "c"): "CNN c",
               ("linear", "a"): "Linear a", ("linear", "c"): "Linear c"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
    "xtick.labelsize": 12.5, "ytick.labelsize": 12.5, "legend.fontsize": 12, "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.08, "hatch.linewidth": 1.2, "hatch.color": "white",
})


def save(fig, name: str) -> None:
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(FIGURES / f"{name}.{ext}", **kw)
    plt.close(fig)
    print("  saved", name)


def grid_y(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def model_bar_style(model, fs):
    return dict(color=FS_COL[fs], hatch="//" if model == "cnn" else None, edgecolor="white", linewidth=1.5)


def legend_models(ax, **kw):
    h = [Patch(facecolor=FS_COL[f], label=FS_NAME[f]) for f in "abc"]
    h += [Patch(facecolor="#bbbbbb", edgecolor="white", label="LightGBM"),
          Patch(facecolor="#bbbbbb", hatch="//", edgecolor="white", label="1D CNN")]
    return ax.legend(handles=h, frameon=False, **kw)


# ---------------------------------------------------------------- Fig 1: pipeline
def fig01():
    wf = pd.read_csv(RESULTS_SWIG / "swig_cleaning_waterfall.csv").set_index("step")["remaining"]
    fc = pd.read_csv(RESULTS_SWIG / "feature_counts.csv")
    kept = {g: int(fc[(fc.group == g) & (fc.target == "all curves (features)")].n.iloc[0])
            - int(fc[(fc.group == g) & fc.target.str.startswith("excluded")].n.sum()) for g in ("1-D", "3-D")}
    lab = {g: fc[(fc.group == g) & (fc.target == "texture_label")].iloc[0] for g in ("1-D", "3-D")}
    boxes = [
        (0.09, "SWIG database\n(Rahmati et al. 2018)", f"{int(wf['start']):,} measured\ninfiltration curves"),
        (0.29, "Cleaning\n(rules C1–C5)", f"{int(wf['fail_C4_monotonic']):,} curves\n1-D ring / 3-D disc\nanalysed separately"),
        (0.49, "Features\n(fixed window)", f"1-D: {kept['1-D']} · 3-D: {kept['3-D']}\na: physics fit\nb: √t-grid shape\nc: a + b"),
        (0.69, "Small models\n(trained by us)", "Majority / mean\nLightGBM\n1D CNN\n(~24 k parameters)"),
        (0.89, "Evaluation\n(split by site block)", f"5-fold CV ({int(lab['1-D'].train)} / {int(lab['3-D'].train)})\n"
                                                        f"Test once ({int(lab['1-D'].test)} / {int(lab['3-D'].test)})\nSecondary S1–S3"),
    ]
    fig, ax = plt.subplots(figsize=(15, 4.4)); ax.set_axis_off(); ax.set_xlim(-0.012, 0.99); ax.set_ylim(0, 1)
    w = 0.172
    for i, (x, title, body) in enumerate(boxes):
        col = BLUE_RAMP[2 + i] if i < 4 else BLUE_RAMP[6]
        ax.add_patch(FancyBboxPatch((x - w / 2, 0.08), w, 0.84, boxstyle="round,pad=0.008,rounding_size=0.02",
                                    fc="white", ec=col, lw=2.5))
        ax.add_patch(FancyBboxPatch((x - w / 2, 0.66), w, 0.26, boxstyle="round,pad=0.008,rounding_size=0.02",
                                    fc=col, ec=col, lw=2.5))
        ax.text(x, 0.79, title, ha="center", va="center", fontsize=12.5, weight="bold",
                color="white" if i >= 1 else TEXT)
        ax.text(x, 0.37, body, ha="center", va="center", fontsize=12, color=TEXT, linespacing=1.45)
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + w / 2 + 0.004, 0.5), (boxes[i + 1][0] - w / 2 - 0.004, 0.5),
                                         arrowstyle="-|>", mutation_scale=22, color=TEXT2, lw=2))
    ax.text(0.5, 0.0, "Counts in the evaluation box: texture-labelled curves, 1-D / 3-D. "
            "No LLM or pretrained model anywhere in the pipeline.", ha="center", va="bottom", fontsize=11.5, color=TEXT2)
    save(fig, "fig01_pipeline")


# ---------------------------------------------------------------- Fig 2: cleaning waterfall
def fig02():
    wf = pd.read_csv(RESULTS_SWIG / "swig_cleaning_waterfall.csv").set_index("step")
    steps = [("fail_C1_method", "C1: method not\nring or disc"), ("fail_C2_flagged_range", "C2: flagged by\nauthors"),
             ("fail_C3_min_points", "C3: < 5 points"), ("fail_C4_monotonic", "C4: I or t not\nincreasing")]
    fig, ax = plt.subplots(figsize=(12, 5.6))
    x, prev = 0, int(wf.loc["start", "remaining"])
    ax.bar(x, prev, width=0.62, color=BLUE_RAMP[4]); ax.text(x, prev + 60, f"{prev:,}", ha="center", va="bottom", fontsize=13, weight="bold")
    labels = ["All SWIG\ncurves"]
    for step, lab in steps:
        x += 1
        rem, rmv = int(wf.loc[step, "remaining"]), int(wf.loc[step, "removed"])
        ax.bar(x, rmv, bottom=rem, width=0.62, color=GREY)
        ax.bar(x, rem, width=0.62, color=BLUE_RAMP[2])
        ax.text(x, prev + 60, f"−{rmv:,}", ha="center", va="bottom", fontsize=13, color=TEXT2)
        ax.plot([x - 1 + 0.31, x - 0.31], [prev, prev], color=TEXT2, lw=1, ls=":")
        prev = rem; labels.append(lab)
    x += 1
    g1, g3 = int(wf.loc["remaining in group 1-D", "remaining"]), int(wf.loc["remaining in group 3-D", "remaining"])
    ax.bar(x, g3, width=0.62, color=BLUE_RAMP[5]); ax.bar(x, g1, bottom=g3, width=0.62, color=BLUE_RAMP[3])
    ax.text(x, g1 + g3 + 60, f"{g1 + g3:,}", ha="center", va="bottom", fontsize=13, weight="bold")
    ax.text(x, g3 / 2, f"3-D\n{g3:,}", ha="center", va="center", color="white", fontsize=12.5, weight="bold")
    ax.text(x, g3 + g1 / 2, f"1-D\n{g1:,}", ha="center", va="center", color="white", fontsize=12.5, weight="bold")
    labels.append("Clean set")
    ax.set_xticks(range(len(labels)), labels); ax.set_ylabel("Number of curves"); grid_y(ax)
    ax.set_ylim(0, 5600)
    ax.legend(handles=[Patch(color=BLUE_RAMP[2], label="kept"), Patch(color=GREY, label="removed at this step")],
              frameon=False, loc="upper right")
    save(fig, "fig02_cleaning_waterfall")


# ---------------------------------------------------------------- Fig 3: example curves
def _features():
    return {g: pd.read_parquet(DATA_PROCESSED / f"swig_features_{t}.parquet") for g, t in (("1-D", "1D"), ("3-D", "3D"))}


def _points():
    return pd.read_parquet(DATA_PROCESSED / "swig_points_clean.parquet")


def _spread(y, gap):
    """Move label positions apart (at least `gap`) while keeping their order."""
    order = np.argsort(y); ys = np.array(y, float)[order]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    out = np.empty_like(ys); out[order] = ys
    return out


def fig03():
    feats, pts = _features(), _points()
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.6), gridspec_kw={"wspace": 0.62})
    for ax, g in zip(axes, ("1-D", "3-D")):
        f = feats[g][feats[g].texture_label.notna()]
        T = WINDOW_H[g]
        chosen = []
        for cls, d in f.groupby("texture_label"):
            med = d.I_at_T_cm.median()
            d = d.assign(dist=(d.I_at_T_cm - med).abs()).sort_values(["dist", "curve_id"])
            chosen.append((cls, int(d.curve_id.iloc[0]), float(d.Clay.iloc[0]), len(f[f.texture_label == cls])))
        chosen.sort(key=lambda c: c[2])  # colour by clay content of the shown curve
        cmap = LinearSegmentedColormap.from_list("b", BLUE_RAMP[2:])
        clays = np.array([c[2] for c in chosen])
        ends = []
        for cls, cid, clay, n in chosen:
            p = pts[(pts.curve_id == cid) & (pts.t_hour <= T)].sort_values("t_hour")
            col = cmap((clay - clays.min()) / max(np.ptp(clays), 1e-9))
            ax.plot(np.sqrt(p.t_hour), p.I_cm, "-o", color=col, lw=2, ms=4.5)
            ends.append((cls, cid, n, float(p.I_cm.iloc[-1]), col))
        ymax = max(e[3] for e in ends)
        ly = _spread([e[3] for e in ends], gap=ymax * 0.055)
        xr = np.sqrt(T)
        for (cls, cid, n, yend, col), y in zip(ends, ly):
            ax.plot([xr, xr * 1.03], [yend, y], color=col, lw=0.8, clip_on=False)
            ax.text(xr * 1.04, y, f"{cls} #{cid} (n={n})", va="center", fontsize=10, color=TEXT, clip_on=False)
        ax.set_xlim(0, xr * 1.04)
        ax.spines["right"].set_visible(False); ax.set_ylim(0, max(ly.max(), ymax) * 1.06)
        ax.set_xticks(np.round(np.linspace(0, xr, 5), 2))
        ax.set_xlabel(r"$\sqrt{t}$  (h$^{1/2}$)"); ax.set_ylabel("Cumulative infiltration I (cm)")
        ax.set_title(f"{g} ({'double ring' if g == '1-D' else 'disc / tension / mini-disc / BEST / single ring'}), "
                     f"t ≤ {T:g} h", fontsize=13.5)
        grid_y(ax)
    fig.text(0.5, -0.02, "Line colour: clay content of the curve shown (light = low, dark = high). "
             "One real curve per class: the curve with the class-median I at the window end.", ha="center", fontsize=11.5, color=TEXT2)
    save(fig, "fig03_example_curves")


# ---------------------------------------------------------------- Fig 4: fits with residuals
def fig04():
    feats, pts = _features(), _points()
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.4), gridspec_kw={"height_ratios": [3, 1.3]}, sharex="col")
    for j, g in enumerate(("1-D", "3-D")):
        f = feats[g]; med = f.fit_R2.median()
        r = f.assign(dist=(f.fit_R2 - med).abs()).sort_values(["dist", "curve_id"]).iloc[0]
        T = WINDOW_H[g]
        p = pts[(pts.curve_id == r.curve_id) & (pts.t_hour <= T)].sort_values("t_hour")
        t, I = p.t_hour.to_numpy(), p.I_cm.to_numpy()
        fit = fit_curve(t, I, g)
        if not np.isclose(fit["S"], r.fit_S, rtol=1e-6, atol=1e-9):
            raise RuntimeError("refit differs from saved feature fit_S")
        tt = np.linspace(0, T, 300)
        if g == "1-D":
            model = lambda x: fit["S"] * np.sqrt(x) + 0.33 * fit["Ks"] * x + fit["A"] * x ** 1.5
            eq = (f"I = S√t + 0.33·Ks·t + A·t$^{{1.5}}$\nS = {fit['S']:.3f} cm h$^{{-1/2}}$, Ks = {fit['Ks']:.3f} cm h$^{{-1}}$,"
                  f"\nA = {fit['A']:.3f}, R² = {fit['R2']:.4f}")
        else:
            model = lambda x: fit["S"] * np.sqrt(x) + fit["B"] * x
            eq = (f"I = S√t + B·t   (B = 0.47·Ks + A)\nS = {fit['S']:.3f} cm h$^{{-1/2}}$, B = {fit['B']:.3f} cm h$^{{-1}}$,"
                  f"\nR² = {fit['R2']:.4f}")
        ax, axr = axes[0, j], axes[1, j]
        ax.plot(np.sqrt(tt), model(tt), color=FS_COL["a"], lw=2.5, label="non-negative least-squares fit")
        ax.plot(np.sqrt(t), I, "o", ms=8, mfc="white", mec=TEXT, mew=1.6, label="measured", zorder=3)
        ax.text(0.03, 0.97, eq, transform=ax.transAxes, va="top", fontsize=11.5,
                bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=0.4"))
        ax.set_title(f"{g}: curve #{int(r.curve_id)} ({r.instrument}, {r.texture_label if isinstance(r.texture_label, str) else 'no texture label'})",
                     fontsize=13.5)
        ax.set_ylabel("I (cm)"); grid_y(ax); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.70))
        res = I - model(t)
        axr.axhline(0, color=TEXT2, lw=1)
        axr.vlines(np.sqrt(t), 0, res, color=FS_COL["a"], lw=2)
        axr.plot(np.sqrt(t), res, "o", ms=6, color=FS_COL["a"])
        axr.set_ylabel("residual (cm)"); axr.set_xlabel(r"$\sqrt{t}$  (h$^{1/2}$)"); grid_y(axr)
        lim = max(np.abs(res).max() * 1.3, 1e-3); axr.set_ylim(-lim, lim)
    fig.text(0.5, -0.02, "Each example is the curve whose window-fit R² is closest to its group median "
             f"(1-D median {feats['1-D'].fit_R2.median():.3f}, 3-D median {feats['3-D'].fit_R2.median():.3f}).",
             ha="center", fontsize=11.5, color=TEXT2)
    save(fig, "fig04_fit_examples")


# ---------------------------------------------------------------- Fig 5: texture results
def fig05():
    mets = {ph: pd.read_csv(RESULTS_SWIG / f"metrics_{ph}.csv") for ph in ("cv", "test")}
    fig, axes = plt.subplots(2, 4, figsize=(17, 9.4), sharey="row", gridspec_kw={"hspace": 0.5})
    cols = [("1-D", "cv"), ("1-D", "test"), ("3-D", "cv"), ("3-D", "test")]
    for i, (met, mlab) in enumerate((("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy"))):
        for j, (g, ph) in enumerate(cols):
            ax = axes[i, j]
            d = mets[ph][(mets[ph].group == g) & (mets[ph].target == "texture_label")]
            for k, (mo, fs) in enumerate(MODELS):
                v = float(d[(d.model == mo) & (d.featureset == fs)][met].iloc[0])
                ax.bar(k, v, width=0.78, **model_bar_style(mo, fs))
                ax.text(k, v + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=11, color=TEXT)
            base = float(d[d.model == "baseline"][met].iloc[0])
            ax.axhline(base, color=GREY, lw=2.2, ls="--")
            if met == "balanced_accuracy":
                K = int(d.n_classes_true.iloc[0]); ax.axhline(1 / K, color=TEXT, lw=1.6, ls=":")
            ax.set_xticks(range(5), [MODEL_LABEL[m] for m in MODELS], rotation=40, ha="right")
            if i == 0:
                ax.set_title(f"{g} · {'5-fold CV' if ph == 'cv' else 'test (once)'}\n"
                             f"n = {int(d.n.iloc[0])}, {int(d.n_blocks.iloc[0])} blocks, K = {int(d.n_classes_true.iloc[0])}", fontsize=13.5)
            if j == 0:
                ax.set_ylabel(mlab)
            grid_y(ax)
        axes[i, 0].set_ylim(0, 0.3)
    h = [Patch(facecolor=FS_COL[f], label=FS_NAME[f]) for f in "abc"]
    h += [Patch(facecolor="#bbbbbb", edgecolor="white", label="LightGBM"),
          Patch(facecolor="#bbbbbb", hatch="//", edgecolor="white", label="1D CNN"),
          plt.Line2D([], [], color=GREY, ls="--", lw=2.2, label="majority class"),
          plt.Line2D([], [], color=TEXT, ls=":", lw=1.6, label="chance = 1/K (K = classes present)")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=12)
    save(fig, "fig05_texture_results")


# ---------------------------------------------------------------- Fig 6: regression R2 heatmaps
def fig06():
    mets = {ph: pd.read_csv(RESULTS_SWIG / f"metrics_{ph}.csv") for ph in ("cv", "test")}
    rows = [("Sand", "all", "Sand %"), ("Clay", "all", "Clay %"), ("Db", "all", "Bulk density"),
            ("OC", "all", "Organic C"), ("OC", "OC<=20", "Organic C ≤ 20 %")]
    models = [("baseline", "none")] + MODELS
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.6), sharey=True)
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    for ax, (g, ph) in zip(axes, [("1-D", "cv"), ("1-D", "test"), ("3-D", "cv"), ("3-D", "test")]):
        m = mets[ph]
        M = np.array([[float(m[(m.group == g) & (m.target == t) & (m.subset == s) & (m.model == mo) & (m.featureset == fs)].R2.iloc[0])
                       for mo, fs in models] for t, s, _ in rows])
        im = ax.imshow(np.clip(M, -1, 1), cmap=DIVERGE, norm=norm, aspect="auto")
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                v = M[a, b]
                ax.text(b, a, f"{v:.2f}" if v > -10 else f"{v:.0f}", ha="center", va="center", fontsize=10.5,
                        color="white" if v < -0.7 else TEXT, weight="bold" if v > 0 else None)
        ax.set_xticks(range(len(models)), [MODEL_LABEL[x] for x in models], rotation=45, ha="right")
        ax.set_yticks(range(len(rows)), [r[2] for r in rows])
        ax.set_title(f"{g} · {'5-fold CV' if ph == 'cv' else 'test (once)'}", fontsize=13.5)
        ax.spines[:].set_visible(False); ax.tick_params(length=0)
        ax.set_xticks(np.arange(len(models) + 1) - 0.5, minor=True); ax.set_yticks(np.arange(len(rows) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.015, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.set_label("R² (colour clipped to [−1, 1]; numbers are exact)")
    cb.ax.set_yticklabels(["≤ −1", "−0.5", "0", "0.5", "1"])
    save(fig, "fig06_regression_r2")


# ---------------------------------------------------------------- Fig 7: confusion matrix
def fig07():
    cm = pd.read_csv(RESULTS_SWIG / "confusion" / "cm_test_1D_texture_label_lgbm_b.csv", index_col=0)
    labels = [c.replace("pred: ", "") for c in cm.columns]
    C = cm.to_numpy(); rs = C.sum(1, keepdims=True)
    R = np.divide(C, rs, out=np.zeros_like(C, dtype=float), where=rs > 0)
    fig, ax = plt.subplots(figsize=(10.5, 9))
    im = ax.imshow(R, cmap=LinearSegmentedColormap.from_list("b", ["#ffffff"] + BLUE_RAMP), vmin=0, vmax=1)
    for a in range(C.shape[0]):
        for b in range(C.shape[1]):
            if C[a, b]:
                ax.text(b, a, int(C[a, b]), ha="center", va="center", fontsize=12.5,
                        color="white" if R[a, b] > 0.55 else TEXT, weight="bold" if a == b else None)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right"); ax.set_yticks(range(len(labels)), [f"{l} ({int(s)})" for l, s in zip(labels, rs[:, 0])])
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class (n test curves)")
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    ax.set_xticks(np.arange(len(labels) + 1) - 0.5, minor=True); ax.set_yticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=GRID, lw=1); ax.tick_params(which="minor", length=0)
    m = pd.read_csv(RESULTS_SWIG / "metrics_test.csv")
    r = m[(m.group == "1-D") & (m.target == "texture_label") & (m.model == "lgbm") & (m.featureset == "b")].iloc[0]
    ax.set_title(f"1-D texture, LightGBM (shape features b), test set\n"
                 f"n = {int(r.n)}, macro-F1 = {r.macro_f1:.3f}, balanced accuracy = {r.balanced_accuracy:.3f}", fontsize=13.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Share of the true class (row)")
    save(fig, "fig07_confusion_1D_lgbm_b_test")


# ---------------------------------------------------------------- Fig 8: S2 source effect
def fig08():
    m = pd.read_csv(SEC / "s2_metrics.csv")
    groups = [("S2a_block", "1-D", "fine", "1-D: which block?\n(5 blocks)"),
              ("S2a_block", "1-D", "coarse", "1-D: which block?\ncoarse soil key"),
              ("S2a_block", "3-D", "fine", "3-D: which block?\n(10 blocks)"),
              ("S2a_block", "3-D", "coarse", "3-D: which block?\ncoarse soil key"),
              ("S2b_instrument", "3-D", "block", "3-D: which instrument?\n(4 types, unseen blocks)")]
    fig, ax = plt.subplots(figsize=(15, 6.6))
    w = 0.24
    for i, (an, g, key, lab) in enumerate(groups):
        d = m[(m.analysis == an) & (m.group == g) & (m.key == key)]
        for k, fs in enumerate("abc"):
            v = float(d[(d.model == "lgbm") & (d.featureset == fs)].balanced_accuracy.iloc[0])
            x = i + (k - 1) * w
            ax.bar(x, v, width=w * 0.92, color=FS_COL[fs], edgecolor="white", linewidth=1.5)
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=11.5)
        ch = float(d.chance.iloc[0]); base = float(d[d.model == "baseline"].balanced_accuracy.iloc[0])
        ax.plot([i - 1.6 * w, i + 1.6 * w], [ch, ch], color=TEXT, lw=2, ls=":")
        ax.plot([i - 1.6 * w, i + 1.6 * w], [base, base], color=GREY, lw=2.2, ls="--")
        ax.text(i + 1.62 * w, ch, f"1/{int(d.n_classes.iloc[0])}", va="center", fontsize=10.5, color=TEXT)
    ns = [int(m[(m.analysis == an) & (m.group == g) & (m.key == key)].n.iloc[0]) for an, g, key, _ in groups]
    ax.set_xticks(range(len(groups)), [f"{g[3]}\nn = {n}" for g, n in zip(groups, ns)])
    ax.set_ylabel("Balanced accuracy (out-of-fold)"); ax.set_ylim(0, 0.85); grid_y(ax)
    h = [Patch(facecolor=FS_COL[f], label="LightGBM, " + FS_NAME[f]) for f in "abc"]
    h += [plt.Line2D([], [], color=TEXT, ls=":", lw=2, label="chance (1/K)"),
          plt.Line2D([], [], color=GREY, ls="--", lw=2.2, label="majority class")]
    ax.legend(handles=h, frameon=False, loc="upper right", ncol=2)
    ax.set_title("Curves strongly identify their source: block and instrument are predictable from curve features")
    save(fig, "fig08_source_effect_S2")


# ---------------------------------------------------------------- Fig 9: S1 within-block texture
def fig09():
    m = pd.read_csv(SEC / "s1_metrics.csv")
    m = m[(m.key == "coarse") & (m.target == "texture_label") & (m.model != "all")]
    rows = []
    for (g, b), d in m.groupby(["group", "loc_block"]):
        base = float(d[d.model == "baseline"].macro_f1.iloc[0])
        dm = d[d.model != "baseline"].sort_values(["macro_f1", "model", "featureset"], ascending=[False, True, True])
        best = dm.iloc[0]
        rows.append((g, int(b), base, float(best.macro_f1), best.model, best.featureset, int(best.n), int(best.n_classes_true)))
    rows.sort(key=lambda r: (r[0], -r[3]))
    fig, ax = plt.subplots(figsize=(12.5, 7))
    for y, (g, b, base, best, mo, fs, n, k) in enumerate(rows):
        ax.plot([base, best], [y, y], color=GRID if best <= base else "#bbbbbb", lw=4, solid_capstyle="round", zorder=1)
        ax.scatter(base, y, s=120, color=GREY, zorder=2, edgecolor="white", linewidth=2)
        ax.scatter(best, y, s=150, color=FS_COL[fs], marker="s" if mo == "cnn" else ("D" if mo == "linear" else "o"),
                   zorder=3, edgecolor="white", linewidth=2)
        ax.text(max(base, best) + 0.02, y, f"{MODEL_LABEL[(mo, fs)]}  {base:.2f} → {best:.2f}", va="center", fontsize=11.5)
    ax.set_yticks(range(len(rows)), [f"{g} block {b} (n={n}, {k} cl.)" for g, b, _, _, _, _, n, k in rows])
    ax.invert_yaxis(); ax.set_xlim(0, 0.95); ax.set_xlabel("Macro-F1, within-block out-of-fold (coarse soil key)")
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    h = [plt.Line2D([], [], marker="o", ls="", color=GREY, ms=11, label="block majority class"),
         plt.Line2D([], [], marker="o", ls="", color="#bbbbbb", ms=11, label="best LightGBM"),
         plt.Line2D([], [], marker="D", ls="", color="#bbbbbb", ms=10, label="best linear (logistic)")]
    h += [Patch(facecolor=FS_COL[f], label=FS_NAME[f]) for f in "abc"]
    ax.legend(handles=h, frameon=False, loc="lower right", fontsize=11)
    ax.set_title("Within one block (instrument and protocol fixed): texture vs block majority\n"
                 "best model chosen per block after the fact (optimistic)", fontsize=13.5)
    save(fig, "fig09_within_block_S1")


# ---------------------------------------------------------------- Fig 10: S3 per-class F1
def fig10():
    s = pd.read_csv(SEC / "s3_per_class_1D.csv")
    cl = s.drop_duplicates("class").sort_values("support", ascending=False)
    fig, ax = plt.subplots(figsize=(12.5, 9))
    h = 0.16
    for i, r in enumerate(cl.itertuples()):
        for k, (mo, fs) in enumerate(MODELS):
            v = float(s[(s["class"] == r[cl.columns.get_loc("class") + 1]) & (s.model == mo) & (s.featureset == fs)].f1.iloc[0])
            ax.barh(i + (k - 2) * h, v, height=h * 0.9, **model_bar_style(mo, fs))
    names = [f"{'† ' if r.flag_small else ''}{r[cl.columns.get_loc('class') + 1]}  (n={r.support}, {r.n_blocks} bl.)" for r in cl.itertuples()]
    ax.set_yticks(range(len(cl)), names)
    for lab, r in zip(ax.get_yticklabels(), cl.itertuples()):
        if r.flag_small:
            lab.set_color(TEXT2); lab.set_style("italic")
    ax.invert_yaxis(); ax.set_xlim(0, 0.8); ax.set_xlabel("F1 per class (1-D, pooled 5-fold CV)")
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    legend_models(ax, loc="upper right", fontsize=11)
    ax.set_title("1-D texture: which classes do the curves separate?\n† = fewer than 10 curves or fewer than 3 blocks "
                 "(F1 may reflect source, not texture)", fontsize=13.5)
    save(fig, "fig10_per_class_F1_S3")


# ---------------------------------------------------------------- Fig 11: world map
def fig11():
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except ImportError:
        print("  fig11 SKIPPED: cartopy not installed (needed for coastlines)")
        return
    x = pd.read_excel(SWIG_RAW / "SWIG database.xlsx", sheet_name="Locations")
    x = x[pd.to_numeric(x["No."], errors="coerce").notna()].copy()
    # Coordinates as reported in the Locations sheet ('y' = latitude, 'x' = longitude); a non-breaking space
    # before one value is stripped; '-' / empty entries are not plotted.
    for c in ("y", "x"):
        x[c] = pd.to_numeric(x[c].astype(str).str.replace("\xa0", "", regex=False).str.strip(), errors="coerce")
    ok = x[x.y.notna() & x.x.notna()]
    flag = ok[ok["Location"].astype(str).str.contains("Bojnurd", case=False)]
    rest = ok.drop(flag.index)
    fig = plt.figure(figsize=(15, 7.6))
    ax = plt.axes(projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="#f2f2f2"); ax.add_feature(cfeature.OCEAN, facecolor="white")
    ax.add_feature(cfeature.COASTLINE, edgecolor="#b5b5b5", linewidth=0.6)
    ax.add_feature(cfeature.BORDERS, edgecolor="#d5d5d5", linewidth=0.4)
    ax.scatter(rest.x, rest.y, s=46, color=FS_COL["a"], edgecolor="white", linewidth=1, transform=ccrs.PlateCarree(),
               zorder=3, label=f"SWIG site as reported (n = {len(rest)})")
    ax.scatter(flag.x, flag.y, s=110, marker="X", color="#ec4647", edgecolor="white", linewidth=1,
               transform=ccrs.PlateCarree(), zorder=4, label="Bojnurd row (y/x appear swapped)")
    for r in flag.itertuples():
        ax.annotate(f"Row {int(r[1])}: 'Bojnurd, Iran'\nreported y = {r.y:.2f}, x = {r.x:.2f}\n(plotted as reported)",
                    xy=(r.x, r.y), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax), xytext=(95, 22),
                    textcoords="offset points", fontsize=11, arrowprops=dict(arrowstyle="-", color=TEXT2),
                    bbox=dict(fc="white", ec=GRID))
    ax.legend(loc="lower left", frameon=True, fontsize=11.5)
    ax.set_title("SWIG measurement locations (approximate coordinates as reported in the Locations sheet)", pad=14)
    save(fig, "fig11_swig_map")


# ---------------------------------------------------------------- Fig 12: H1 class-mean shapes
def fig12():
    d = pd.read_csv(RESULTS_SWIG / "h1" / "h1_class_mean_shapes.csv")
    res = pd.read_csv(RESULTS_SWIG / "h1" / "h1_permanova.csv")
    x = np.arange(1, 33) / 32  # sqrt(t)/sqrt(T) at the 32 grid points
    cmap = LinearSegmentedColormap.from_list("b", BLUE_RAMP[2:])
    fig, axes = plt.subplots(2, 2, figsize=(20, 11.5), gridspec_kw={"hspace": 0.34, "wspace": 0.78})
    fig.subplots_adjust(left=0.06, right=0.84)
    for j, g in enumerate(("1-D", "3-D")):
        dg = d[d.group == g].sort_values("median_clay_pct")
        cl = dg.median_clay_pct.to_numpy(); norm = lambda v: (v - cl.min()) / max(np.ptp(cl), 1e-9)
        pr = res[(res.group == g) & res.analysis.str.startswith("primary")].iloc[0]
        for i, kind in enumerate(("raw", "centred")):
            ax = axes[i, j]
            cols = [f"{kind}_shape_{k:02d}" for k in range(1, 33)]
            ends = []
            for r in dg.itertuples():
                y = np.array([getattr(r, c) for c in cols]); col = cmap(norm(r.median_clay_pct))
                ax.plot(x, y, color=col, lw=2.2, ls="-" if r.n_units >= 5 else "--")
                ends.append((r.texture_label, r.n_units, r.n_blocks, y[-6] if kind == "centred" else y[15], col))
            if kind == "raw":
                ax.plot(x, x, color=TEXT2, lw=1.2, ls=":"); ax.plot(x, x ** 2, color=TEXT2, lw=1.2, ls=":")
                ax.text(0.30, 0.34, "I ∝ √t", color=TEXT2, fontsize=11, rotation=33)
                ax.text(0.62, 0.30, "I ∝ t", color=TEXT2, fontsize=11, rotation=40)
                ax.axvline(0.5, color=GRID, lw=1)
                ax.set_ylabel("I / I(T), class mean of units")
                ax.set_title(f"{g}: mean curve shape per texture class", fontsize=13.5)
                xl = 0.5
            else:
                ax.axhline(0, color=TEXT2, lw=1)
                ax.set_ylabel("deviation from block mean of I / I(T)")
                ax.set_title(f"{g}: within-block deviation (what H1 tests)\n"
                             f"PERMANOVA R² = {pr.R2:.3f}, p = {pr.p:.3f} (n = {int(pr.n)} units, {int(pr.n_blocks)} blocks)", fontsize=13.5)
                xl = x[-6]
            span = np.ptp([e[3] for e in ends]) or 1
            ylo, yhi = ax.get_ylim()
            ly = _spread([e[3] for e in ends], gap=(yhi - ylo) * 0.045)
            for (lab, nu, nb, ye, col), yy in zip(ends, ly):
                ax.annotate(f"{lab} ({nu} u., {nb} bl.)", xy=(xl, ye), xytext=(1.04, yy), textcoords=("axes fraction", "data"),
                            fontsize=10, va="center", color=TEXT, arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
            ax.set_xlim(0, 1); ax.set_xlabel(r"$\sqrt{t}\,/\,\sqrt{T}$"); grid_y(ax)
    fig.text(0.5, 0.01, "Colour: median clay % of the class (light = low, dark = high); dashed = fewer than 5 units. "
             "Label points: top at √t/√T = 0.5 (t = T/4), bottom at grid point 27. u. = soil units, bl. = blocks.",
             ha="center", fontsize=11.5, color=TEXT2)
    save(fig, "fig12_h1_mean_shapes")


FIGS = {1: fig01, 2: fig02, 3: fig03, 4: fig04, 5: fig05, 6: fig06, 7: fig07, 8: fig08, 9: fig09, 10: fig10, 11: fig11, 12: fig12}

if __name__ == "__main__":
    which = [int(a) for a in sys.argv[1:]] or list(FIGS)
    for k in which:
        print(f"Figure {k}")
        FIGS[k]()
