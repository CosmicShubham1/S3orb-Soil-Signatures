"""Track 3 spatial split (DECISIONS.md 12 Dec 2026), run ONCE right after the export and before any feature:

  cells      every SMAP cell of the export plan's India tiles whose centre is inside the Natural Earth 50m
             India polygon (the same rule as the smoke-stage count)
  block      2 deg x 2 deg, from the cell-centre coordinates only: block = (floor(lon / 2), floor(lat / 2))
  test set   20 % of the blocks (round half up), drawn with numpy default_rng(42).permutation of the block ids
             sorted as strings; every cell of a test block is a test cell
  CV folds   the remaining blocks get folds 0-4: default_rng(42) permutation of the sorted train block ids,
             fold = position mod 5
No soil, climate or moisture value is read: only coordinates. The split file is never overwritten.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.track3_smap import common as C
from src.track3_smap import export_gee as X

SPLIT_FILE = C.PROCESSED / "split_cells.parquet"
BLOCK_FILE = C.PROCESSED / "split_blocks.csv"
BLOCK_DEG, TEST_FRAC, N_FOLDS = 2.0, 0.20, 5


def plan_and_grid():
    plan = json.loads((C.CHUNKS / "EXPORT_PLAN.json").read_text(encoding="utf-8"))
    crs, dx, x0, dy, y0 = plan["grid"]
    return plan, X.Grid(crs, dx, x0, dy, y0)


def india_cells(plan, grid) -> pd.DataFrame:
    """One row per India cell: region tag, row/col inside the tile, global row/col, lon/lat of the centre."""
    import shapely
    india = C.india_polygon()
    out = []
    for r0, c0, h, w in plan["tiles"]:
        lon, lat = grid.centres(r0, c0, h, w)
        m = shapely.contains_xy(india, lon, lat)
        ii, jj = np.nonzero(m)
        out.append(pd.DataFrame({"tag": f"t{r0}_{c0}", "i": ii, "j": jj, "grow": r0 + ii, "gcol": c0 + jj,
                                 "lon": lon[ii, jj], "lat": lat[ii, jj]}))
    cells = pd.concat(out, ignore_index=True)
    if cells[["grow", "gcol"]].duplicated().any():
        raise RuntimeError("a cell appears in two tiles")
    return cells


def make_split() -> pd.DataFrame:
    if SPLIT_FILE.exists():
        raise SystemExit(f"STOP: {SPLIT_FILE} already exists; the split is fixed once and never remade")
    plan, grid = plan_and_grid()
    cells = india_cells(plan, grid)
    bx = np.floor(cells.lon / BLOCK_DEG).astype(int); by = np.floor(cells.lat / BLOCK_DEG).astype(int)
    cells["block"] = [f"{a:+04d}_{b:+03d}" for a, b in zip(bx, by)]          # e.g. '+043_+011'
    blocks = sorted(cells.block.unique())
    rng = np.random.default_rng(C.SEED)
    perm = [blocks[k] for k in rng.permutation(len(blocks))]
    n_test = int(np.floor(TEST_FRAC * len(blocks) + 0.5))
    test = set(perm[:n_test])
    train = sorted(b for b in blocks if b not in test)
    perm_tr = [train[k] for k in np.random.default_rng(C.SEED).permutation(len(train))]
    fold = {b: k % N_FOLDS for k, b in enumerate(perm_tr)}
    cells["split"] = np.where(cells.block.isin(test), "test", "train")
    cells["fold"] = cells.block.map(fold).fillna(-1).astype(int)
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(SPLIT_FILE, index=False)
    bt = (cells.groupby("block").agg(split=("split", "first"), fold=("fold", "first"), n_cells=("i", "size"),
                                     lon_min=("lon", "min"), lat_min=("lat", "min")).reset_index())
    bt.to_csv(BLOCK_FILE, index=False)
    return cells


def split_figure(cells: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 8.5))
    tr = cells[cells.split == "train"]; te = cells[cells.split == "test"]
    ax.scatter(tr.lon, tr.lat, s=0.6, c=[["#257de0", "#00b894", "#8c8c8c", "#f47230", "#6c5ce7"][f] for f in tr.fold],
               marker="s", linewidths=0)
    ax.scatter(te.lon, te.lat, s=0.6, c="#1b1b1b", marker="s", linewidths=0)
    for f, col in enumerate(["#257de0", "#00b894", "#8c8c8c", "#f47230", "#6c5ce7"]):
        ax.scatter([], [], s=40, c=col, marker="s", label=f"CV fold {f} ({tr[tr.fold == f].block.nunique()} blocks)")
    ax.scatter([], [], s=40, c="#1b1b1b", marker="s", label=f"test ({te.block.nunique()} blocks, {len(te)} cells)")
    ax.set_xlabel("longitude (°E)"); ax.set_ylabel("latitude (°N)"); ax.set_aspect("equal")
    ax.legend(loc="lower left", bbox_to_anchor=(0.47, 0.05), fontsize=9, frameon=True)   # Bay of Bengal: no cells under it
    ax.set_title("Track 3 spatial split: 2° × 2° blocks over India SMAP cells\n(fixed from coordinates before any feature)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES / f"track3_split_blocks.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)


def stage_split(cmd: str):
    cells = make_split()
    split_figure(cells)
    nb = cells.block.nunique(); te = cells[cells.split == "test"]
    test_blocks = sorted(te.block.unique())
    print(f"cells {len(cells)}, blocks {nb}, test blocks {len(test_blocks)}, test cells {len(te)}")
    print("test blocks:", " ".join(test_blocks))
    fold_cells = cells[cells.split == "train"].groupby("fold").size().to_dict()
    print("train cells per fold:", fold_cells)
    C.add_results_rows("Track 3 spatial split (fixed before any feature)", [
        ("India cells; 2°×2° blocks; test blocks / test cells; train cells per CV fold 0-4",
         f"{len(cells)}; {nb}; {len(test_blocks)} / {len(te)}; {' / '.join(str(fold_cells.get(k, 0)) for k in range(N_FOLDS))}",
         "data/processed/track3/split_cells.parquet, split_blocks.csv", cmd),
        ("Test blocks (floor(lon/2), floor(lat/2))", " ".join(test_blocks), "data/processed/track3/split_blocks.csv", cmd),
    ])
