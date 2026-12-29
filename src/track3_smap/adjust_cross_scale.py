"""Multiple-testing adjustment of the 9 exploratory cross-scale Spearman tests (results/track3_smap/cross_scale_swig.csv).
Adds Bonferroni, Holm (step-down, family-wise) and Benjamini-Hochberg (false discovery rate) adjusted p-values.
Run: .venv-track3\\python.exe -m src.track3_smap.adjust_cross_scale"""
import numpy as np
import pandas as pd

from src.track3_smap import common as C


def holm(p):
    m, o = len(p), np.argsort(p); out = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); out[i] = run
    return out


def bh(p):
    m, o = len(p), np.argsort(p); out = np.empty(m); prev = 1.0
    for k in range(m - 1, -1, -1):
        i = o[k]; prev = min(prev, p[i] * m / (k + 1)); out[i] = prev
    return out


def main():
    x = pd.read_csv(C.RESULTS_SMAP / "cross_scale_swig.csv")
    p = x.p.to_numpy(); m = len(p)
    x["p_bonferroni"] = np.minimum(1.0, p * m); x["p_holm"] = holm(p); x["p_bh"] = bh(p)
    x.to_csv(C.RESULTS_SMAP / "cross_scale_swig_adjusted.csv", index=False)
    print(f"{m} tests; smallest raw p {p.min():.4f}; smallest Holm p {x.p_holm.min():.4f}; smallest BH p {x.p_bh.min():.4f}")
    print(x.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
