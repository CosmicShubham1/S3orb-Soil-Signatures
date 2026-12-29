"""Build step 2 (needs internet + Earth Engine, run once): state and district name for every SMAP cell centre.

Source: FAO GAUL 2025, level 2 (districts), Earth Engine asset FAO/GAUL_SIMPLIFIED_500m/2025/level2
(properties GAUL0_NAME, GAUL1_NAME, GAUL2_NAME; checked with ee.data.getAsset on 13 Dec 2026; the 2015 edition is
marked deprecated in Earth Engine and superseded by this one). Filter GAUL0_NAME == 'India'.
Cells outside every Indian GAUL district polygon (e.g. areas GAUL lists under other GAUL0 names) get no name; the app
then asks the farmer to choose the state and district.

Output: app/data/cell_admin.csv (cell_id, gaul_state, gaul_district) and app/data/cell_admin_meta.json.
Run:  .venv-track3\\python.exe -m app.build.label_cells_admin
"""
import json
import time
from pathlib import Path

import ee
import pandas as pd

APP = Path(__file__).resolve().parents[1]
ASSET = "FAO/GAUL_SIMPLIFIED_500m/2025/level2"


def main():
    ee.Initialize(project="s3orb-earthengine")
    cells = pd.read_parquet(APP / "data" / "cells.parquet")[["cell_id", "lon", "lat"]]
    dist = ee.FeatureCollection(ASSET).filter(ee.Filter.eq("GAUL0_NAME", "India"))
    join = ee.Join.saveFirst("d")
    out = []
    step = 3000
    for i in range(0, len(cells), step):
        part = cells.iloc[i:i + step]
        pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.lon), float(r.lat)]), {"cell_id": int(r.cell_id)})
                                    for r in part.itertuples()])
        j = join.apply(pts, dist, ee.Filter.intersects(leftField=".geo", rightField=".geo"))
        j = j.map(lambda f: ee.Feature(None, {"cell_id": f.get("cell_id"),
                                              "gaul_state": ee.Feature(f.get("d")).get("GAUL1_NAME"),
                                              "gaul_district": ee.Feature(f.get("d")).get("GAUL2_NAME")}))
        feats = j.getInfo()["features"]
        out += [f["properties"] for f in feats]
        print(f"  {i + len(part)}/{len(cells)} cells, matched so far {len(out)}", flush=True)
    res = pd.DataFrame(out)
    res.to_csv(APP / "data" / "cell_admin.csv", index=False)
    (APP / "data" / "cell_admin_meta.json").write_text(json.dumps(
        {"asset": ASSET, "filter": "GAUL0_NAME == India", "join": "point-in-polygon (cell centre)",
         "n_cells": len(cells), "n_named": int(len(res)), "exported": time.strftime("%Y-%m-%d %H:%M")}, indent=2))
    print("saved", len(res), "named cells")


if __name__ == "__main__":
    main()
