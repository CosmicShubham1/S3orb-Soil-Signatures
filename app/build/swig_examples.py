"""Build step 4 (offline): real SWIG 1-D (double-ring) example curves for the soak-test tab.

Selection (same fixed rule as Fig 3, src/track1_swig/make_figures.py): among kept 1-D curves with a texture label, per
class the curve whose I at the window end (T = 2 h) is the class median (ties: lowest curve_id). We use the classes
sand ("sandy field"), loam ("loamy field") and clay ("clayey field").
For the quick mode we read, from the measured points (linear interpolation in time), how many minutes the curve
took to take in 25 mm and then the next 25 mm of water (one "fill to the mark" and one repeat), counted from the
first recorded reading.
If a curve never reaches 50 mm, the quick-mode numbers are not given for it (we do not extrapolate).

Output: app/data/swig_examples.csv (example, curve_id, texture, t_min, I_mm) and app/data/swig_examples_quick.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
PICK = {"sandy field": "sand", "loamy field": "loam", "clayey field": "clay"}


def main():
    f = pd.read_parquet(ROOT / "data/processed/swig_features_1D.parquet")
    f = f[f.texture_label.notna()]
    pts = pd.read_parquet(ROOT / "data/processed/swig_points_clean.parquet")
    rows, quick = [], []
    for ex, cls in PICK.items():
        d = f[f.texture_label == cls]
        med = d.I_at_T_cm.median()
        d = d.assign(dist=(d.I_at_T_cm - med).abs()).sort_values(["dist", "curve_id"])
        cid = int(d.curve_id.iloc[0])
        p = pts[pts.curve_id == cid].sort_values("t_hour")
        t_min, I_mm = p.t_hour.to_numpy() * 60, p.I_cm.to_numpy() * 10
        rows += [{"example": ex, "curve_id": cid, "texture": cls, "t_min": a, "I_mm": b} for a, b in zip(t_min, I_mm)]
        q = {"example": ex, "curve_id": cid, "texture": cls, "n_points": len(p), "max_t_min": float(t_min.max()),
             "max_I_mm": float(I_mm.max())}
        # both fills are counted from the FIRST RECORDED READING (some SWIG curves start above 0 mm at t = 0,
        # e.g. curve 1088 starts at 51 mm), so the quick test reads the next 25 mm and the 25 mm after that
        tt, II = t_min - t_min[0], I_mm - I_mm[0]
        q.update(start_I_mm=float(I_mm[0]))
        if II.max() >= 50 and np.all(np.diff(II) >= 0):
            t25, t50 = np.interp(25, II, tt), np.interp(50, II, tt)
            q.update(first_25mm_min=round(float(t25), 1), second_25mm_min=round(float(t50 - t25), 1))
        quick.append(q)
        print(ex, cid, cls, q)
    pd.DataFrame(rows).to_csv(APP / "data" / "swig_examples.csv", index=False)
    pd.DataFrame(quick).to_csv(APP / "data" / "swig_examples_quick.csv", index=False)


if __name__ == "__main__":
    main()
