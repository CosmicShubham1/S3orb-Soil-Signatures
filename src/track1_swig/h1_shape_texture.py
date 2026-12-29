"""H1 test (DECISIONS.md, 12 Dec 2026): within a fixed source, does infiltration-curve shape differ
by USDA texture class?  Within-block PERMANOVA (Euclidean) at soil-unit level, 1-D and 3-D separately.

Run from the project root:
    python -m src.track1_swig.h1_shape_texture

Design (fixed before running)
  data     all texture-labelled feature curves (train + test)
  unit     location block + exact (Sand, Clay); unit value = mean over its curves
  blocks   only blocks with >= 2 texture classes
  primary  shape_01..shape_32 centred on block means; pseudo-F for texture; R2 = SS_between / SS_total
           of the centred data; p from 9,999 permutations of labels among units WITHIN blocks (seed 42)
  sensitivity (not for the conclusion)
           curve level; drop classes with < 5 units; standardised fit features; naive (no centring,
           free permutation, confounded by source)
Outputs (results/track1_swig/h1/)
  h1_permanova.csv          one row per group x analysis
  h1_class_mean_shapes.csv  per group x class: units, curves, blocks, median shape_16, mean shape (raw
                            and block-centred) on the 32-point grid
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import RESULTS_SWIG  # noqa: E402
from src.track1_swig.modeling_common import GROUPS, SHAPE_COLS, load_group  # noqa: E402

OUT = RESULTS_SWIG / "h1"
N_PERM, SEED, ALPHA = 9999, 42, 0.025
FIT_FEATS = {"1-D": ["fit_S", "fit_Ks", "fit_A"], "3-D": ["fit_S", "fit_B"]}


def ss_between(X: np.ndarray, codes: np.ndarray, k: int) -> float:
    """Between-class sum of squares of rows of X (X is centred overall, so the grand mean is ~0)."""
    sums = np.zeros((k, X.shape[1])); np.add.at(sums, codes, X)
    n = np.bincount(codes, minlength=k).astype(float)
    m = X.mean(0)
    return float(np.sum(n[:, None] * (sums / np.maximum(n, 1)[:, None] - m) ** 2 * (n[:, None] > 0)))


def permanova(X: np.ndarray, labels: np.ndarray, blocks: np.ndarray | None, rng) -> dict:
    """Pseudo-F test. blocks given -> centre on block means and permute within blocks;
    blocks None -> no centring, free permutation (naive reference)."""
    X = X.astype(float).copy()
    if blocks is not None:
        for b in np.unique(blocks):
            X[blocks == b] -= X[blocks == b].mean(0)
    X -= X.mean(0)
    classes, codes = np.unique(labels, return_inverse=True)
    k, N = len(classes), len(labels)
    nb = 1 if blocks is None else len(np.unique(blocks))
    sst = float(np.sum(X ** 2))
    df1, df2 = k - 1, N - nb - (k - 1)
    def F(c):
        ssb = ss_between(X, c, k)
        return (ssb / df1) / ((sst - ssb) / df2), ssb
    f_obs, ssb_obs = F(codes)
    # permutation index sets
    groups = [np.arange(N)] if blocks is None else [np.where(blocks == b)[0] for b in np.unique(blocks)]
    ge = 0
    perm = codes.copy()
    for _ in range(N_PERM):
        for idx in groups:
            perm[idx] = codes[rng.permutation(idx)]
        ge += F(perm)[0] >= f_obs - 1e-12
    return {"n": N, "n_blocks": nb if blocks is not None else np.nan, "n_classes": k, "df1": df1, "df2": df2,
            "pseudo_F": f_obs, "R2": ssb_obs / sst, "p": (1 + ge) / (N_PERM + 1), "n_perm": N_PERM}


def prepare(group: str):
    df = load_group(group)
    df = df[df["texture_label"].notna()].copy()
    df["unit"] = df["loc_block"].astype(str) + "#" + df[["Sand", "Clay"]].round(3).astype(str).agg("|".join, axis=1)
    if (df.groupby("unit")["texture_label"].nunique() > 1).any():
        raise RuntimeError("a unit has more than one texture class")
    bc = df.groupby("loc_block")["texture_label"].nunique()
    df = df[df["loc_block"].isin(bc[bc >= 2].index)]
    cols = SHAPE_COLS + FIT_FEATS[group]
    units = df.groupby("unit").agg(loc_block=("loc_block", "first"), texture_label=("texture_label", "first"),
                                   n_curves=("curve_id", "size"), **{c: (c, "mean") for c in cols}).reset_index()
    return df, units


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, desc = [], []
    for group in GROUPS:
        df, u = prepare(group)
        if not np.isfinite(u[SHAPE_COLS + FIT_FEATS[group]].to_numpy(float)).all():
            raise RuntimeError("non-finite values")
        print(f"{group}: {len(df)} curves, {len(u)} units, {u.loc_block.nunique()} blocks, {u.texture_label.nunique()} classes")
        rng = np.random.default_rng(SEED)
        runs = []
        runs.append(("primary: shape, unit level, within-block", u[SHAPE_COLS].to_numpy(), u.texture_label.to_numpy(), u.loc_block.to_numpy()))
        runs.append(("sensitivity: shape, curve level, within-block", df[SHAPE_COLS].to_numpy(), df.texture_label.to_numpy(), df.loc_block.to_numpy()))
        vc = u.texture_label.value_counts(); keep = u[u.texture_label.isin(vc[vc >= 5].index)]
        bc = keep.groupby("loc_block").texture_label.nunique(); keep = keep[keep.loc_block.isin(bc[bc >= 2].index)]
        runs.append(("sensitivity: shape, classes with >= 5 units", keep[SHAPE_COLS].to_numpy(), keep.texture_label.to_numpy(), keep.loc_block.to_numpy()))
        Z = u[FIT_FEATS[group]].to_numpy(float); Z = (Z - Z.mean(0)) / Z.std(0)
        runs.append((f"sensitivity: standardised fit features ({', '.join(FIT_FEATS[group])}), within-block", Z, u.texture_label.to_numpy(), u.loc_block.to_numpy()))
        runs.append(("reference: shape, naive (no centring, free permutation)", u[SHAPE_COLS].to_numpy(), u.texture_label.to_numpy(), None))
        for name, X, lab, blk in runs:
            r = permanova(X, lab, blk, rng)
            r.update(group=group, analysis=name, significant_at_0025=r["p"] < ALPHA)
            rows.append(r)
            print(f"   {name}: n={r['n']}, k={r['n_classes']}, F={r['pseudo_F']:.3f}, R2={r['R2']:.4f}, p={r['p']:.4f}")
        # descriptive: class means, raw and block-centred (unit level)
        cen = u[SHAPE_COLS].to_numpy(float).copy()
        for b in u.loc_block.unique():
            m = (u.loc_block == b).to_numpy(); cen[m] -= cen[m].mean(0)
        for cls, g in u.groupby("texture_label"):
            idx = g.index.to_numpy()
            desc.append({"group": group, "texture_label": cls, "n_units": len(g), "n_curves": int(g.n_curves.sum()),
                         "n_blocks": g.loc_block.nunique(), "median_shape_16": float(g["shape_16"].median()),
                         "median_clay_pct": float(df[df.texture_label == cls].Clay.median()),
                         **{f"raw_{c}": float(g[c].mean()) for c in SHAPE_COLS},
                         **{f"centred_{c}": float(cen[idx, j].mean()) for j, c in enumerate(SHAPE_COLS)}})
    res = pd.DataFrame(rows)[["group", "analysis", "n", "n_blocks", "n_classes", "df1", "df2", "pseudo_F", "R2", "p",
                              "n_perm", "significant_at_0025"]]
    res.to_csv(OUT / "h1_permanova.csv", index=False)
    pd.DataFrame(desc).to_csv(OUT / "h1_class_mean_shapes.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70, "display.float_format", "{:.4f}".format):
        print(res.to_string(index=False))
        print(pd.DataFrame(desc)[["group", "texture_label", "n_units", "n_curves", "n_blocks", "median_shape_16", "median_clay_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
