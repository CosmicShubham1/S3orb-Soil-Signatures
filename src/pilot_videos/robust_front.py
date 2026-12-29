"""Stage 4 (post hoc, 14 Dec 2026): a robust, simpler summary of the wetting front for the deck.

Why: Fig 1 (report.py) draws the front as the DEEPEST row that has arrived. A few deep rows that darken early
(wall flow, reflections) then make the curve jump in steps: tube 4 jumped to the bottom at 22.4 s although most bottom
rows arrived at 27-32 s, and tube 3 (wets bottom-first) looked like a vertical line. Shubham flagged both curves.
Checked on darkening maps of the videos (14 Dec 2026): tube 4 wets top-down, slowly, with flow down the right wall;
tube 3 wets down the walls first and reaches the bottom before the middle.

Method (same row arrivals as analyse.py, row_arrival_<n>.csv; nothing re-measured):
  * 16 layers of 0.2 cm (centres 0.1 ... 3.1 cm); per layer, the MEDIAN arrival time of its rows (rows that never arrive are ignored);
  * time to wet the bottom = median arrival of the bottom 10 % of the column (depth >= 3.2 - 0.32 cm);
  * time to wet 90 % of the column = 90th percentile of all row arrival times.
The old values (deepest-row rule) stay in pilot_results.csv; this file adds the robust ones next to them.
Outputs: results/pilot_videos/robust_front_bins.csv, robust_summary.csv;
         figures/pilot_fig4_front_robust.{png,pdf}
    python -m src.pilot_videos.robust_front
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
COL = {1: "#257de0", 2: "#f47230", 3: "#00b894", 4: "#f2a600"}     # same fixed colours as Figs 1-3
BIN, H, BOTTOM_FRAC = 0.2, 3.2, 0.10


def main() -> None:
    res = pd.read_csv(RES / "pilot_results.csv")
    bins, summ = [], []
    for n in (1, 2, 3, 4):
        r = pd.read_csv(RES / f"row_arrival_{n}.csv")
        a = r.arrival_s_since_pour
        r["bin_cm"] = (np.minimum(np.floor(r.depth_cm / BIN), H / BIN - 1) * BIN + BIN / 2).round(2)   # layer centres 0.1 ... 3.1 cm
        g = r.groupby("bin_cm").arrival_s_since_pour.agg(median_arrival_s="median", n_rows="size",
                                                         n_arrived=lambda s: int(s.notna().sum())).reset_index()
        g.insert(0, "video", f"soil-test-{n}")
        bins.append(g)
        bot = a[r.depth_cm >= H - BOTTOM_FRAC * H]
        old = res[(res.video == f"soil-test-{n}") & (res.method == "rowwise")].iloc[0]
        summ.append({"video": f"soil-test-{n}", "label": old.label if "label" in res else "",
                     "t_bottom_robust_s": round(float(bot.median()), 1), "bottom_rows": int(bot.notna().sum()),
                     "t_90pct_rows_s": round(float(a.quantile(.9)), 1),
                     "rows_never_arrived": int(a.isna().sum()), "rows_total": int(len(a)),
                     "t_front_bottom_s_old_deepest_row": old.t_front_bottom_s})
    bins, summ = pd.concat(bins, ignore_index=True), pd.DataFrame(summ)
    bins.to_csv(RES / "robust_front_bins.csv", index=False)
    summ.to_csv(RES / "robust_summary.csv", index=False)
    print(summ.to_string(index=False))

    # ---- Figure 4: one clean panel, log time axis so the fast and slow tubes are both readable
    lab = dict(zip(res[res.method == "rowwise"].video, res[res.method == "rowwise"].fig_label))
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8a8a", "xtick.color": "#444", "ytick.color": "#444"})
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for n in (1, 2, 4, 3):
        v = f"soil-test-{n}"
        d = bins[(bins.video == v) & bins.median_arrival_s.notna()].sort_values("bin_cm")
        t = d.median_arrival_s.clip(lower=0.25)                # log axis: arrivals before 0.25 s drawn at 0.25 s
        s = summ.set_index("video").loc[v]
        tb = s.t_bottom_robust_s
        name = f"{v} ({lab[v]}): bottom {tb:.1f} s" if tb < 10 else f"{v} ({lab[v]}): bottom {tb:.0f} s"
        if n == 3:
            name += ", wets bottom-first"
        ax.plot(t, d.bin_cm, "-o", color=COL[n], lw=2.2, ms=3.5, label=name)
    ax.set_xscale("log"); ax.set_xlim(0.25, 300); ax.set_ylim(3.35, 0)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100, 200]); ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100", "200"])
    ax.axhline(H, color="#9a9a9a", lw=1, ls="--")
    ax.set_xlabel("time since pour (s, log scale)"); ax.set_ylabel("depth reached by water (cm)")
    ax.grid(color="#e8e8e8", lw=.6)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(x) for x in sorted(l, key=lambda x: x[:11])]
    ax.legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=8.6, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax.set_title("When water reached each depth (median per 0.2 cm layer)", fontsize=11.5, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"pilot_fig4_front_robust.{ext}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
