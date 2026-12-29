"""Earth Engine side of Track 3: catalog checks, the SMAP grid, and ONE resumable chunked export.

The export is one fixed request specification (SMAP daily AM/PM moisture + flags + VWC, CHIRPS daily rain
on the SMAP grid, static SoilGrids sand/clay 0-5 cm and aridity on the SMAP grid), cut into chunks
(tile x month for daily layers, tile for static layers). Each chunk is fetched with ee.data.computePixels,
written atomically as .npz and recorded in a JSON-lines manifest. Re-running skips every chunk already in
the manifest whose file exists with the same SHA-256, so a failed run resumes where it stopped.
Raw chunk files are never edited after writing.
"""
from __future__ import annotations

import calendar
import datetime as dt
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.track3_smap import common as C

TILE_CELLS = 96   # tile edge in SMAP cells for production chunks (about 8.6 deg at 9 km)


# ---------------------------------------------------------------- grid
@dataclass(frozen=True)
class Grid:
    """SMAP grid as stored in Earth Engine: crs + affine transform [dx, 0, x0, 0, -dy, y0]."""
    crs: str
    dx: float
    x0: float
    dy: float
    y0: float

    def col(self, x):
        return np.floor((np.asarray(x) - self.x0) / self.dx).astype(int)

    def row(self, y):
        return np.floor((self.y0 - np.asarray(y)) / self.dy).astype(int)

    def centres(self, r0, c0, h, w):
        xs = self.x0 + (c0 + np.arange(w) + 0.5) * self.dx
        ys = self.y0 - (r0 + np.arange(h) + 0.5) * self.dy
        return np.meshgrid(xs, ys)

    def window(self, box):
        """(r0, c0, h, w) of the cells whose centres fall inside lon/lat box (lon0, lat0, lon1, lat1)."""
        lon0, lat0, lon1, lat1 = box
        c0 = int(np.ceil((lon0 - self.x0) / self.dx - 0.5)); c1 = int(np.floor((lon1 - self.x0) / self.dx - 0.5))
        r0 = int(np.ceil((self.y0 - lat1) / self.dy - 0.5)); r1 = int(np.floor((self.y0 - lat0) / self.dy - 0.5))
        return r0, c0, r1 - r0 + 1, c1 - c0 + 1

    def ee_grid(self, r0, c0, h, w):
        return {"dimensions": {"width": int(w), "height": int(h)},
                "affineTransform": {"scaleX": self.dx, "shearX": 0, "translateX": self.x0 + c0 * self.dx,
                                    "shearY": 0, "scaleY": -self.dy, "translateY": self.y0 - r0 * self.dy},
                "crsCode": self.crs}


def smap_collection(ee, checks: dict):
    """The SMAP collection chosen by the version rule (DECISIONS 12 Dec 2026): 006 only if it starts on
    2015-03-31, otherwise 005 before 2023-12-04 plus 006 from then on."""
    c6 = ee.ImageCollection(C.SMAP_006)
    if checks["smap_rule"] == "006_only":
        return c6
    c5 = ee.ImageCollection(C.SMAP_005).filterDate(str(C.SMAP_FIRST_DAY), str(C.SMAP_SWITCH_DAY))
    return c5.merge(c6.filterDate(str(C.SMAP_SWITCH_DAY), "2100-01-01"))


def get_grid(ee, coll) -> Grid:
    p = coll.first().select("soil_moisture_am").projection().getInfo()
    t = p.get("transform")
    if p.get("crs") != "EPSG:4326" or t is None or t[1] != 0 or t[3] != 0:
        raise RuntimeError(f"SMAP projection is not a plain EPSG:4326 grid: {p}. STOP: extend the grid code first.")
    return Grid(p["crs"], float(t[0]), float(t[2]), float(-t[4]), float(t[5]))


# ---------------------------------------------------------------- catalog checks (smoke stage)
def catalog_checks(ee) -> dict:
    """Facts read from Earth Engine itself; every later step depends on them."""
    out = {}
    for name, aid in (("smap005", C.SMAP_005), ("smap006", C.SMAP_006)):
        c = ee.ImageCollection(aid)
        r = ee.Dictionary({"n": c.size(), "t0": c.aggregate_min("system:time_start"),
                           "t1": c.aggregate_max("system:time_start"),
                           "bands": c.first().bandNames()}).getInfo()
        r["first_day"] = dt.datetime.utcfromtimestamp(r["t0"] / 1000).date().isoformat()
        r["last_day"] = dt.datetime.utcfromtimestamp(r["t1"] / 1000).date().isoformat()
        missing = [b for b in C.SMAP_BANDS if b not in r["bands"]]
        if missing:
            raise RuntimeError(f"{aid}: bands {missing} not found")
        out[name] = r
    out["smap_rule"] = "006_only" if out["smap006"]["first_day"] <= str(C.SMAP_FIRST_DAY) else "005_then_006"
    for k, aid in C.SOILGRIDS.items():
        b = ee.Image(aid).bandNames().getInfo()
        cand = [x for x in b if x.startswith(f"{k}_0-5cm") and x.endswith("_mean")]
        out[f"soilgrids_{k}_bands"] = b
        out[f"soilgrids_{k}_band_0_5"] = cand[0] if len(cand) == 1 else None
    out["aridity_bands"] = ee.Image(C.ARIDITY).bandNames().getInfo()
    out["chirps_bands"] = ee.ImageCollection(C.CHIRPS).first().bandNames().getInfo()
    out["chirps_last_day"] = dt.datetime.utcfromtimestamp(
        ee.ImageCollection(C.CHIRPS).aggregate_max("system:time_start").getInfo() / 1000).date().isoformat()
    return out


def flag_histograms(ee, coll, geom, dates: list[str]) -> dict:
    """Frequency histogram of retrieval_qual_flag_am/pm over a region on given days (raw stored values)."""
    res = {}
    for d in dates:
        img = coll.filterDate(d, (dt.date.fromisoformat(d) + dt.timedelta(days=1)).isoformat()).first()
        h = img.select(["retrieval_qual_flag_am", "retrieval_qual_flag_pm"]).reduceRegion(
            ee.Reducer.frequencyHistogram(), geom, scale=9000, maxPixels=1e9, bestEffort=False).getInfo()
        res[d] = h
    return res


# ---------------------------------------------------------------- images to fetch
def daily_smap_image(ee, coll, start: dt.date, end: dt.date):
    """All SMAP days in [start, end) stacked as bands '<system:index>_<band>' (float32, masked -> fill)."""
    c = coll.filterDate(str(start), str(end)).select(C.SMAP_BANDS)

    def prep(img):
        sm = img.select(["soil_moisture_am", "soil_moisture_pm", "vegetation_water_content_am",
                         "vegetation_water_content_pm"]).unmask(C.NODATA_F)
        fl = img.select(["retrieval_qual_flag_am", "retrieval_qual_flag_pm"]).unmask(C.NODATA_FLAG)
        return sm.addBands(fl).toFloat().copyProperties(img, ["system:time_start", "system:index"])
    c = c.map(prep)
    return c, c.toBands()


def daily_chirps_image(ee, grid: Grid, start: dt.date, end: dt.date):
    """CHIRPS daily rain averaged onto the SMAP grid (area-weighted mean of 0.05 deg cells)."""
    c = ee.ImageCollection(C.CHIRPS).filterDate(str(start), str(end)).select(C.CHIRPS_BAND)
    proj = ee.Projection(grid.crs, [grid.dx, 0, grid.x0, 0, -grid.dy, grid.y0])

    def prep(img):
        return (img.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(proj)
                .unmask(C.NODATA_F).toFloat().copyProperties(img, ["system:time_start", "system:index"]))
    c = c.map(prep)
    return c, c.toBands()


def static_image(ee, grid: Grid, checks: dict):
    """SoilGrids sand/clay 0-5 cm (%) and aridity index (ratio) as area-weighted means on the SMAP grid."""
    proj = ee.Projection(grid.crs, [grid.dx, 0, grid.x0, 0, -grid.dy, grid.y0])
    parts = []
    for k in ("sand", "clay"):
        b = checks[f"soilgrids_{k}_band_0_5"]
        img = ee.Image(C.SOILGRIDS[k]).select(b).divide(C.SOILGRIDS_DIVISOR)
        parts.append(img.reduceResolution(ee.Reducer.mean(), maxPixels=4096).reproject(proj).rename(f"{k}_pct"))
    ab = checks["aridity_band"]
    ai = ee.Image(C.ARIDITY).select(ab).divide(C.ARIDITY_DIVISOR)
    parts.append(ai.reduceResolution(ee.Reducer.mean(), maxPixels=4096).reproject(proj).rename("aridity_index"))
    return ee.Image.cat(parts).unmask(C.NODATA_F).toFloat()


# ---------------------------------------------------------------- chunk I/O with manifest
def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_manifest(folder: Path) -> dict:
    m = folder / "manifest.jsonl"
    if not m.exists():
        return {}
    out = {}
    for line in m.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line); out[r["name"]] = r
    return out


_VERIFIED: set = set()   # files whose SHA-256 was already checked in this run (avoid hashing twice)


def chunk_done(folder: Path, name: str, manifest: dict) -> bool:
    """True if the chunk is in the manifest and its file exists with the recorded SHA-256."""
    key = str(folder / name)
    if key in _VERIFIED:
        return True
    r = manifest.get(name)
    p = folder / name
    ok = bool(r) and p.exists() and _sha(p) == r["sha256"]
    if ok:
        _VERIFIED.add(key)
    return ok


def _points_request(ee, image, points, grid: Grid):
    """Values of every band at given SMAP cell centres (list of (row, col)), as a structured array of
    shape (1, n_points) like computePixels returns (one Earth Engine request)."""
    xs = [grid.x0 + (c + 0.5) * grid.dx for _, c in points]
    ys = [grid.y0 - (r + 0.5) * grid.dy for r, _ in points]
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([x, y]), {"pid": i}) for i, (x, y) in enumerate(zip(xs, ys))])
    names = image.bandNames().getInfo()
    tr = [grid.dx, 0, grid.x0, 0, -grid.dy, grid.y0]
    # one reduceRegion per point (mapped over the collection): each point is computed on its own small
    # region, so resampled layers (CHIRPS, SoilGrids, aridity) are never reprojected over the whole globe
    out = fc.map(lambda f: f.set(image.reduceRegion(ee.Reducer.first(), f.geometry(), crs=grid.crs, crsTransform=tr)))
    feats = sorted(out.getInfo()["features"], key=lambda f: f["properties"]["pid"])
    vals = {n: [f["properties"].get(n, np.nan) for f in feats] for n in names}
    arr = np.zeros((1, len(points)), dtype=[(n, "f4") for n in names])
    for n in names:
        arr[n][0] = np.array([np.nan if v is None else v for v in vals[n]], dtype="f4")
    return arr


def fetch_chunk(ee, folder: Path, name: str, image, grid: Grid, win, meta: dict, manifest: dict,
                retries: int = 4, points=None) -> tuple[dict, bool]:
    """Fetch one chunk unless already done. Returns (manifest record, fetched_now).
    points=None: rectangular window via computePixels (win = r0, c0, h, w).
    points=[(row, col), ...]: cell-centre values via reduceRegions (win is then (0, 0, 1, n_points))."""
    if chunk_done(folder, name, manifest):
        return manifest[name], False
    folder.mkdir(parents=True, exist_ok=True)
    r0, c0, h, w = win
    req = {"expression": image, "fileFormat": "NUMPY_NDARRAY", "grid": grid.ee_grid(r0, c0, h, w)}
    for k in range(retries):
        try:
            t = time.perf_counter()
            arr = ee.data.computePixels(req) if points is None else _points_request(ee, image, points, grid)
            sec = time.perf_counter() - t
            break
        except Exception as e:  # network or quota error: back off and retry, then give up loudly
            msg = str(e).lower()
            transient = any(s in msg for s in ("429", "too many", "quota", "timed out", "timeout", "deadline", "503",
                                               "502", "500", "internal error", "unavailable", "connection", "reset"))
            if k == retries - 1 or not transient:
                raise
            wait = 10 * 2 ** k
            print(f"    {name}: {type(e).__name__}: {str(e)[:120]} -> retry in {wait} s")
            time.sleep(wait)
    names = list(arr.dtype.names)
    tmp = folder / (name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, data=np.stack([arr[n] for n in names]).astype(np.float32),
                            bands=np.array(names), win=np.array(win))
    tmp.replace(folder / name)
    rec = {"name": name, "sha256": _sha(folder / name), "n_bands": len(names), "shape": [h, w], "win": list(win),
           "band_names_first": names[:6],
           "seconds": round(sec, 2), "bytes": (folder / name).stat().st_size, "fetched": dt.datetime.now().isoformat(),
           **meta}
    with open(folder / "manifest.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    manifest[name] = rec
    _VERIFIED.add(str(folder / name))
    return rec, True


def index_time(ee, coll) -> dict:
    """system:index -> system:time_start (ms) for every image of a collection."""
    return ee.Dictionary.fromLists(coll.aggregate_array("system:index"),
                                   coll.aggregate_array("system:time_start")).getInfo()


def months(start: dt.date, end_incl: dt.date):
    y, m = start.year, start.month
    while (y, m) <= (end_incl.year, end_incl.month):
        a = dt.date(y, m, 1); b = dt.date(y, m, calendar.monthrange(y, m)[1]) + dt.timedelta(days=1)
        yield max(a, start), min(b, end_incl + dt.timedelta(days=1))
        y, m = (y + (m == 12), m % 12 + 1)


def export_region(ee, coll, grid: Grid, checks: dict, folder: Path, tag: str, win, start: dt.date,
                  end_incl: dt.date, chirps: bool = True, static: bool = True, log=print,
                  chirps_end_incl: dt.date | None = None, points=None) -> list[dict]:
    """All chunks of one region window: static (once), then SMAP and CHIRPS per month.
    chirps_end_incl: last CHIRPS day to request (months after it get no CHIRPS chunk; the last month is cut).
    points: list of (row, col) SMAP cells to sample instead of a rectangular window (win = (0, 0, 1, n))."""
    man = read_manifest(folder)
    recs = []
    if static:
        rec, new = fetch_chunk(ee, folder, f"{tag}_static.npz", static_image(ee, grid, checks), grid, win,
                               {"kind": "static", "tag": tag}, man, points=points)
        recs.append(rec); log(f"  {rec['name']}: {'fetched' if new else 'already done'} ({rec['seconds']} s)")
    for a, b in months(start, end_incl):
        c, img = daily_smap_image(ee, coll, a, b)
        name = f"{tag}_smap_{a:%Y-%m}.npz"
        meta = {} if chunk_done(folder, name, man) else {"index_time": index_time(ee, c)}
        rec, new = fetch_chunk(ee, folder, name, img, grid, win,
                               {"kind": "smap", "tag": tag, "start": str(a), "end": str(b), **meta}, man, points=points)
        recs.append(rec); log(f"  {rec['name']}: {'fetched' if new else 'already done'} ({rec['seconds']} s, {rec['n_bands']} bands)")
        if chirps and (chirps_end_incl is None or a <= chirps_end_incl):
            if chirps_end_incl is not None:
                b = min(b, chirps_end_incl + dt.timedelta(days=1))
            c, img = daily_chirps_image(ee, grid, a, b)
            name = f"{tag}_chirps_{a:%Y-%m}.npz"
            meta = {} if chunk_done(folder, name, man) else {"index_time": index_time(ee, c)}
            rec, new = fetch_chunk(ee, folder, name, img, grid, win,
                                   {"kind": "chirps", "tag": tag, "start": str(a), "end": str(b), **meta}, man, points=points)
            recs.append(rec); log(f"  {rec['name']}: {'fetched' if new else 'already done'} ({rec['seconds']} s)")
    return recs


def write_manifest_csv(grid: Grid) -> Path:
    """data/raw/smap/MANIFEST.csv from every manifest.jsonl under data/raw/smap/ (production and smoke):
    file, asset ID(s), version, bands, region (cell window and lon/lat box of cell edges), dates,
    export time, size, SHA-256. Rewritten from the JSON-lines manifests each time (they are the record)."""
    import csv
    rows = []
    for mf in sorted(C.SMAP_RAW.rglob("manifest.jsonl")):
        folder = mf.parent
        for r in read_manifest(folder).values():
            win = r.get("win") or [int(x) for x in np.load(folder / r["name"])["win"]]
            r0, c0, h, w = win
            box = (grid.x0 + c0 * grid.dx, grid.y0 - (r0 + h) * grid.dy, grid.x0 + (c0 + w) * grid.dx, grid.y0 - r0 * grid.dy)
            aid, ver, bands = C.ASSET_INFO[r["kind"]]
            region_ll = (f"SWIG cell centres, n = {w} (list in EXPORT_PLAN.json)" if r.get("tag") == "swig"
                         else " ".join(f"{v:.4f}" for v in box))
            rows.append({"file": str((folder / r["name"]).relative_to(C.SMAP_RAW)).replace("\\", "/"),
                         "set": "smoke" if folder.name == "smoke" else "production", "kind": r["kind"],
                         "ee_asset": aid, "version": ver, "bands": bands, "n_bands_in_file": r["n_bands"],
                         "region_cells_r0_c0_h_w": " ".join(map(str, win)),
                         "region_lonlat_box": region_ll, "grid": f"{grid.crs} {grid.dx} deg",
                         "date_start": r.get("start", ""), "date_end_exclusive": r.get("end", ""),
                         "exported_at": r["fetched"], "bytes": r["bytes"], "sha256": r["sha256"]})
    out = C.SMAP_RAW / "MANIFEST.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    return out


# ---------------------------------------------------------------- reading chunks back
def _split(band: str, suffixes) -> tuple[str, str]:
    """'<system:index>_<suffix>' -> (system:index, suffix)."""
    for s in suffixes:
        if band.endswith("_" + s):
            return band[: -len(s) - 1], s
    raise ValueError(band)


def load_daily(folder: Path, tag: str, kind: str, suffixes) -> tuple[np.ndarray, dict]:
    """Stack a region's daily chunks of one kind ('smap' or 'chirps'): returns dates (datetime64[D], sorted)
    and dict suffix -> array (n_days, h, w). Dates come from system:time_start saved in the manifest."""
    man = read_manifest(folder)
    days, out = [], {s: [] for s in suffixes}
    for f in sorted(folder.glob(f"{tag}_{kind}_*.npz")):
        z = np.load(f); bands = [str(b) for b in z["bands"]]
        tmap = man[f.name]["index_time"]
        for i in sorted({_split(b, suffixes)[0] for b in bands}, key=lambda i: tmap[i]):
            days.append(np.datetime64(dt.datetime.utcfromtimestamp(tmap[i] / 1000).date(), "D"))
            for s in suffixes:
                out[s].append(z["data"][bands.index(f"{i}_{s}")])
    days = np.array(days)
    if len(np.unique(days)) != len(days):
        raise RuntimeError(f"{tag}/{kind}: duplicate days")
    return days, {k: np.stack(v) for k, v in out.items()}


def load_static(folder: Path, tag: str) -> dict:
    z = np.load(folder / f"{tag}_static.npz")
    return {str(b): z["data"][i] for i, b in enumerate(z["bands"])}
