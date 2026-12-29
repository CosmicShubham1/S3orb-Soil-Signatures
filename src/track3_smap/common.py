"""Track 3 (SMAP drydowns vs soil texture): constants, paths and small helpers shared by all stages.

Every asset ID and band below was checked against official pages on 12 Dec 2026 (DECISIONS.md):
  SMAP L3 Enhanced 9 km   Earth Engine Data Catalog pages NASA_SMAP_SPL3SMP_E_005 / _006
  retrieval_qual_flag     NSIDC SPL3SMP_E v006 user guide, Table 6 (bit 0 = recommended quality;
                          'a value of either 0 or 8 indicates high-quality retrievals')
  SoilGrids 2.0           gee-community-catalog.org/projects/isric (g/kg -> divide by 10 for %)
  Aridity index v3        gee-community-catalog.org/projects/ai0 (stored x 10,000)
  CHIRPS daily            Earth Engine Data Catalog page UCSB-CHG_CHIRPS_DAILY (mm/d, 50S-50N)
Band names that the catalog pages do NOT give (SoilGrids depth bands, aridity band) are read from
Earth Engine in the smoke stage and the run stops if they are ambiguous.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import DATA_PROCESSED, EE_PROJECT, FIGURES, REPORTS, RESULTS_SMAP, SEED, SMAP_RAW  # noqa: E402,F401

# ---------------------------------------------------------------- Earth Engine assets
SMAP_005 = "NASA/SMAP/SPL3SMP_E/005"
SMAP_006 = "NASA/SMAP/SPL3SMP_E/006"
SMAP_FIRST_DAY = dt.date(2015, 3, 31)          # first day in the 005 catalog window
SMAP_SWITCH_DAY = dt.date(2023, 12, 4)         # first day of 006 in the catalog window
SMAP_BANDS = ["soil_moisture_am", "soil_moisture_pm", "retrieval_qual_flag_am", "retrieval_qual_flag_pm",
              "vegetation_water_content_am", "vegetation_water_content_pm"]
SOILGRIDS = {"sand": "projects/soilgrids-isric/sand_mean", "clay": "projects/soilgrids-isric/clay_mean"}
SOILGRIDS_DIVISOR = 10.0                        # g/kg -> %
ARIDITY = "projects/sat-io/open-datasets/global_ai/global_ai_yearly"
ARIDITY_DIVISOR = 10000.0
CHIRPS = "UCSB-CHG/CHIRPS/DAILY"
CHIRPS_BAND = "precipitation"

# ---------------------------------------------------------------- quality rule (McColl et al. 2017 + NSIDC)
GOOD_FLAGS = (0,)         # stored EE flag 0 = NSIDC recommended quality (raw 0 or 8); DECISIONS 12 Dec 2026
                          # (EE stores 0/1 only: Google's ingestion script writes 1 if raw bit 0 or bit 2 is set)
VWC_MAX = 5.0             # McColl et al. 2017: dense vegetation cover (> 5 kg/m2) removed
NODATA_F = -9999.0        # what we write for masked float pixels
NODATA_FLAG = 65534       # NSIDC fill value for the uint16 flag fields

# ---------------------------------------------------------------- McColl et al. (2017) drydown rules
MIN_INCREMENT = 0.08      # preceding positive increment must be >= 0.08 (DECISIONS reading (a))
SMALL_POS_FRAC = 0.05     # positive increments < 5 % of the pixel's range do not truncate a drydown
MIN_OBS = 4               # 'more than three SMAP observations'
MIN_R2 = 0.7
MIN_DRYDOWNS = 3          # per-pixel medians only where >= 3 drydowns
TARGET_F = 1.0 / 3.0      # thin to effective sampling frequency 1/3 per day
MAX_GAP_DAYS = 6.0        # OUR rule (not McColl's): break a drydown where consecutive observations are > 6 days apart
                          # (sensitivity run: None = no gap limit). DECISIONS.md 12 Dec 2026.

# ---------------------------------------------------------------- regions
SMOKE_BOX = (87.0, 22.0, 88.0, 23.0)            # lon_min, lat_min, lon_max, lat_max (around Kharagpur)
SMOKE_YEAR = 2016
SHELLITO_END = dt.date(2026, 10, 31)            # CHIRPS last day in EE: end of the Shellito/CHIRPS sensitivity run
INDIA_NE_RES = "50m"                             # Natural Earth admin-0, as proposed

# ---------------------------------------------------------------- paths
CHUNKS = SMAP_RAW / "chunks"
SMOKE_RAW = SMAP_RAW / "smoke"
RESULTS_SMOKE = RESULTS_SMAP / "smoke"
RESULTS_MD = REPORTS / "RESULTS.md"
PROCESSED = DATA_PROCESSED / "track3"
LOGS = REPORTS / "logs"
ASSET_INFO = {   # for MANIFEST.csv: kind -> (asset IDs, version note, bands)
    "smap": (SMAP_006, "SPL3SMP_E version 006 (EE collection 006)", ",".join(SMAP_BANDS)),
    "chirps": (CHIRPS, "CHIRPS daily v2.0 final", CHIRPS_BAND),
    "static": (f"{SOILGRIDS['sand']}; {SOILGRIDS['clay']}; {ARIDITY}",
               "SoilGrids 2.0 (mean); Global Aridity Index v3 (yearly)",
               "sand_0-5cm_mean/10 -> sand_pct; clay_0-5cm_mean/10 -> clay_pct; b1/10000 -> aridity_index"),
}


def init_ee():
    """Initialise Earth Engine with the project's Cloud project (credentials from `earthengine authenticate`)."""
    import ee
    ee.Initialize(project=EE_PROJECT)
    return ee


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def add_results_rows(section: str, rows: list[tuple[str, str, str, str]], who: str = "automated (computed locally)") -> None:
    """Append rows (quantity, value, source file, command) under a section heading in RESULTS.md.
    The section is created once; rows are appended, never rewritten."""
    text = RESULTS_MD.read_text(encoding="utf-8").rstrip("\n") if RESULTS_MD.exists() else "# Results log"
    head = f"## {section}"
    if head not in text:
        text += (f"\n\n{head}\n\n| Date | Quantity | Value | Source file | Command / notebook | Checked by |\n"
                 "|---|---|---|---|---|---|")
    today = dt.date.today().isoformat()
    for q, v, src, cmd in rows:
        text += f"\n| {today} | {q} | {v} | {src} | {cmd} | {who} |"
    RESULTS_MD.write_text(text + "\n", encoding="utf-8")


def india_polygon():
    """India polygon from Natural Earth 1:50m admin-0 (read with pyshp/shapely from the local cartopy cache,
    downloaded 12 Dec 2026). Same boundary as proposed in DECISIONS.md."""
    import shapefile
    from shapely.geometry import shape
    base = Path.home() / ".local" / "share" / "cartopy" / "shapefiles" / "natural_earth" / "cultural"
    shp = base / f"ne_{INDIA_NE_RES}_admin_0_countries.shp"
    if not shp.exists():
        raise FileNotFoundError(f"{shp} not found (Natural Earth 50m admin-0 shapefile)")
    r = shapefile.Reader(str(shp))   # encoding taken from the .cpg file (utf-8)
    names = [f[0] for f in r.fields[1:]]
    i = names.index("ADMIN")
    geoms = [shape(sr.shape.__geo_interface__) for sr in r.shapeRecords() if sr.record[i] == "India"]
    if len(geoms) != 1:
        raise RuntimeError(f"expected one India record, found {len(geoms)}")
    return geoms[0]
