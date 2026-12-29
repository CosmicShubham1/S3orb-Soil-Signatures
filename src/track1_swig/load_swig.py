"""Load the SWIG database (Rahmati et al. 2018, ESSD 10:1237-1263; doi:10.1594/PANGAEA.885492)
into tidy tables. NOTHING IS CLEANED OR DROPPED HERE: every curve and every recorded point is kept,
and quality issues are only *flagged* as extra columns so that cleaning rules can be decided later
(and logged in reports/DECISIONS.md) before any modelling.

Run from the project root:
    python -m src.track1_swig.load_swig

Source file: data/raw/swig/SWIG database.xlsx  (read-only, never modified)
  Why the .xlsx and not the .csv files?  The CSV export rounds values (time to 4 decimals of an
  hour, infiltration to 3 decimals of a cm, e.g. T = 0.004166... h is stored as 0,0042). The xlsx
  holds the full-precision values; both contain the same non-empty cells (checked 12 Dec 2026).

How SWIG is organised (from the database's own "Read me" sheet and ESSD paper Sect. 2.3):
  * sheet "I_cm"       : one column per curve, named I0001..I5023 = cumulative infiltration [cm]
  * sheet "T_Hour"     : one column per curve, named T0001..T5023 = time [h]
  * sheet "Tension_cm" : one column per curve, Ten0001..Ten5023 = pressure/tension head [cm], if any
                         (mostly empty; some cells contain the text "No flux")
    Row k of Txxxx, Ixxxx (and Tenxxxx) is the k-th point of curve xxxx (same row alignment).
  * sheet "Metadata"   : one row per curve; column "Code" = curve number (1..5023).
                         Row 1 = units, row 2 = column names.
  * sheet "Statistics" : one row per curve ("Code"); the database authors' Philip (1-D) / simplified
                         Haverkamp (3-D) fit results, an Included/Excluded flag and a 1-D/3-D flag.
  * sheet "Locations"  : one row per site. "From"/"To" give the curve-code range of a dataset;
                         rows with an empty From/To are extra sites of the dataset above them, and the
                         database does NOT say which curve belongs to which of those sites.

Outputs (data/processed/):
  swig_points.parquet : long/tidy table, one row per recorded point (curve_id, point_idx, t_hour,
                        I_cm, tension_raw, tension_cm) joined with all curve-level columns.
  swig_curves.parquet : one row per curve (metadata + Statistics + location block + derived flags).
  Both also saved as .csv for quick inspection.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make "src" importable when run as a module from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import SWIG_RAW, DATA_PROCESSED  # noqa: E402

XLSX = SWIG_RAW / "SWIG database.xlsx"

# Instrument codes, copied from the database's "Read me" sheet, Table 1 (row "Instrument").
INSTRUMENT_NAMES = {
    1: "Double ring", 2: "Single ring", 3: "Rainfall simulator", 4: "Guelph permeameter",
    5: "Disc infiltrometer", 6: "Micro-infiltrometer", 7: "Mini-infiltrometer",
    8: "Aardvark Permeameter", 9: "Linear source method", 10: "Point source method",
    11: "Hood infiltrometer", 12: "Tension infiltrometer", 13: "BEST method",
}

# Curve ranges singled out by the database authors in ESSD paper Sect. 3.7 (not removed by them).
FLAG_RANGES = {"flag_1211_1420_water_repellent": (1211, 1420),
               "flag_3746_3833_macropore": (3746, 3833)}


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------
def to_number(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Convert a column to float without guessing.

    Accepts real numbers, numeric strings with '.' or ',' as decimal sign. Blank/whitespace cells
    and the literal text 'NaN' become NaN. Anything else also becomes NaN, but is returned in the
    second output so the caller can REPORT it (nothing is silently discarded).
    """
    def clean(v):
        if isinstance(v, str):
            v = v.strip()
            return np.nan if v in ("", "NaN", "nan") else v.replace(",", ".")
        return v

    s = series.map(clean)                                  # blanks -> NaN, ',' -> '.'
    num = pd.to_numeric(s, errors="coerce")
    unparsed = series[s.notna() & num.isna()]              # non-blank but not a number
    return num.astype(float), unparsed


def curve_sheet_to_long(df: pd.DataFrame, prefix: str, value_name: str) -> tuple[pd.DataFrame, dict]:
    """Wide sheet (one column per curve, e.g. 'I0001') -> long table (curve_id, point_idx, value)."""
    report = {}
    cols = [c for c in df.columns if isinstance(c, str) and re.fullmatch(prefix + r"\d{4}", c)]
    report["n_columns"] = len(cols)
    report["unexpected_columns"] = [c for c in df.columns if c not in cols and not str(c).startswith("Unnamed")]
    long_parts, unparsed_tokens = [], {}
    for c in cols:
        num, bad = to_number(df[c])
        for v in bad:
            unparsed_tokens[str(v)] = unparsed_tokens.get(str(v), 0) + 1
        part = pd.DataFrame({"curve_id": int(c[len(prefix):]), "point_idx": np.arange(len(df)),
                             value_name: num.values})
        long_parts.append(part)
    report["unparsed_tokens"] = unparsed_tokens
    return pd.concat(long_parts, ignore_index=True), report


def usda_class_matches(sand: float, silt: float, clay: float) -> list[str]:
    """All USDA texture classes whose official definition the point satisfies.

    SOURCE (verified 12 Dec 2026): Soil Science Division Staff (2017), Soil Survey Manual,
    USDA Handbook 18, Chapter 3, section "Definitions of Soil Texture Classes and Subclasses",
    pp. 122-124. https://www.nrcs.usda.gov/sites/default/files/2022-09/SSM-ch3.pdf
    Each line below transcribes one class definition word for word into inequalities
    ("more than" -> >, "or more" -> >=, "less than" -> <, "or less" -> <=, "between 70 and 90" -> 70<=x<=90).
    Every rule is tested independently (no if/elif order), so for fractions summing to 100 exactly
    one class matches; for fractions that do not sum to 100 zero or several may match.
    """
    rules = {
        # "more than 85 percent sand, and silt plus 1.5 times clay is less than 15"
        "sand": sand > 85 and silt + 1.5 * clay < 15,
        # "between 70 and 90 percent sand, silt + 1.5 clay is 15 or more, silt + 2 clay is less than 30"
        "loamy sand": 70 <= sand <= 90 and silt + 1.5 * clay >= 15 and silt + 2 * clay < 30,
        # "7 to less than 20 percent clay and more than 52 percent sand, and silt + 2 clay is 30 or more;
        #  OR less than 7 percent clay and less than 50 percent silt, and silt + 2 clay is 30 or more"
        "sandy loam": (7 <= clay < 20 and sand > 52 and silt + 2 * clay >= 30)
                      or (clay < 7 and silt < 50 and silt + 2 * clay >= 30),
        # "7 to less than 27 percent clay, 28 to less than 50 percent silt, and 52 percent sand or less"
        "loam": 7 <= clay < 27 and 28 <= silt < 50 and sand <= 52,
        # "50 percent or more silt and 12 to less than 27 percent clay;
        #  OR 50 to less than 80 percent silt and less than 12 percent clay"
        "silt loam": (silt >= 50 and 12 <= clay < 27) or (50 <= silt < 80 and clay < 12),
        # "80 percent or more silt and less than 12 percent clay"
        "silt": silt >= 80 and clay < 12,
        # "20 to less than 35 percent clay, less than 28 percent silt, and more than 45 percent sand"
        "sandy clay loam": 20 <= clay < 35 and silt < 28 and sand > 45,
        # "27 to less than 40 percent clay and more than 20 to 45 percent sand"
        "clay loam": 27 <= clay < 40 and 20 < sand <= 45,
        # "27 to less than 40 percent clay and 20 percent or less sand"
        "silty clay loam": 27 <= clay < 40 and sand <= 20,
        # "35 percent or more clay and more than 45 percent sand"
        "sandy clay": clay >= 35 and sand > 45,
        # "40 percent or more clay and 40 percent or more silt"
        "silty clay": clay >= 40 and silt >= 40,
        # "40 percent or more clay, 45 percent or less sand, and less than 40 percent silt"
        "clay": clay >= 40 and sand <= 45 and silt < 40,
    }
    return [k for k, ok in rules.items() if ok]


def usda_texture_class(sand: float, silt: float, clay: float) -> str | float:
    """USDA texture class (Soil Survey Manual 2017, Ch. 3; see usda_class_matches).

    Applied to the values exactly as reported (no renormalisation to 100 %).
    NaN if a fraction is missing; 'unclassified' if no definition matches; 'ambiguous' if more
    than one matches (possible only when the fractions do not sum to 100). Both are counted in
    the inventory; rule C5 (sum within 100 +/- 1) decides which labels are used.
    """
    if any(pd.isna(v) for v in (sand, silt, clay)):
        return np.nan
    m = usda_class_matches(sand, silt, clay)
    if len(m) == 1:
        return m[0]
    return "unclassified" if not m else "ambiguous"


# Database label -> USDA name, only to compare the database's own "Texture Class" with ours.
DB_TEXTURE_LABEL = {
    "SAND": "sand", "LOAMY SAND": "loamy sand", "SANDY LOAM": "sandy loam", "LOAM": "loam",
    "SILTY LOAM": "silt loam", "SILT LOAM": "silt loam", "SILT": "silt",
    "SANDY CLAY LOAM": "sandy clay loam", "CLAY LOAM": "clay loam",
    "SILTY CLAY LOAM": "silty clay loam", "SANDY CLAY": "sandy clay", "SILTY CLAY": "silty clay",
    "CLAY": "clay",
}


# ----------------------------------------------------------------------------------------------
# Loaders for each sheet
# ----------------------------------------------------------------------------------------------
def load_metadata(xl: pd.ExcelFile) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_excel(xl, "Metadata", header=None, dtype=object)
    units, names = raw.iloc[0].tolist(), raw.iloc[1].tolist()
    body = raw.iloc[2:].reset_index(drop=True)
    body.columns = names
    body = body.loc[:, [isinstance(n, str) for n in names]]  # drop unnamed trailing column(s)
    report = {"units_row": dict(zip([n for n in names if isinstance(n, str)],
                                    [u for u, n in zip(units, names) if isinstance(n, str)])),
              "unparsed": {}}
    out = pd.DataFrame(index=body.index)
    for col in body.columns:
        num, bad = to_number(body[col])
        n_nonblank = int(num.notna().sum() + len(bad))
        if len(bad) == 0:
            out[col] = num                       # purely numeric column
        elif len(bad) == n_nonblank:
            out[col] = body[col].map(lambda v: v.strip() if isinstance(v, str) else v)  # text column
        else:                                     # mixed: keep raw text AND the numeric part
            out[col] = body[col].astype(object)
            out[col + "__num"] = num
            report["unparsed"][col] = bad.astype(str).value_counts().to_dict()
    out = out.rename(columns={"Code": "curve_id"})
    out["curve_id"] = out["curve_id"].astype(int)
    return out, report


def load_statistics(xl: pd.ExcelFile) -> pd.DataFrame:
    st = pd.read_excel(xl, "Statistics", dtype=object)
    rename = {
        "Code": "curve_id",
        "S (cm/h^0.5)": "stat_S_cm_h05",
        "Ks (cm/hr)": "stat_Ks_cm_h",
        "A (cm/hr^1.5 for 1D and cm/hr for 3D)": "stat_A",
        "R2": "stat_R2",
        "RMSE (cm)": "stat_RMSE_cm",
        "Included = 1, Excluded = 0": "stat_included",
        "1D = 1, 3D =3": "stat_dim",
    }
    missing = [k for k in rename if k not in st.columns]
    if missing:
        raise ValueError(f"Statistics sheet columns changed, missing: {missing}")
    st = st[list(rename)].rename(columns=rename)
    for c in st.columns:
        st[c], _ = to_number(st[c])
    st["curve_id"] = st["curve_id"].astype(int)
    return st


def load_locations(xl: pd.ExcelFile) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (site rows, curve->block table, report).

    A 'block' starts at every Locations row that has a 'From' code; following rows with an empty
    From/To are additional sites of the same block. Curves are linked to blocks only (not to sites),
    because SWIG does not state which curve was measured at which of a block's sites.
    """
    raw = pd.read_excel(xl, "Locations", header=None, dtype=object)
    rows = raw.iloc[2:, :8].copy()
    rows.columns = ["loc_no", "from", "to", "provider", "location", "country", "lat", "lon"]
    rows = rows[rows["loc_no"].notna()].reset_index(drop=True)
    rows["from_n"], _ = to_number(rows["from"])
    rows["to_n"], _ = to_number(rows["to"].replace("-", np.nan))
    rows["lat_n"], bad_lat = to_number(rows["lat"])
    rows["lon_n"], bad_lon = to_number(rows["lon"])
    report = {"unparsed_lat": bad_lat.astype(str).tolist(), "unparsed_lon": bad_lon.astype(str).tolist()}

    # Assign block ids (block = Locations row with a From code + following rows without one).
    rows["block_id"] = rows["from_n"].notna().cumsum()
    blocks = []
    for bid, g in rows.groupby("block_id"):
        first = g.iloc[0]
        lo = int(first["from_n"])
        hi = int(first["to_n"]) if pd.notna(first["to_n"]) else lo   # To '-' = single curve
        single_site = len(g) == 1
        blocks.append({
            "loc_block_id": int(bid), "loc_block_from": lo, "loc_block_to": hi,
            "loc_provider_raw": first["provider"] if isinstance(first["provider"], str) else np.nan,
            "loc_n_sites_in_block": len(g),
            "loc_sites": " | ".join(f"{str(r.location).strip()} ({r.country}; {r.lat}, {r.lon})" for r in g.itertuples()),
            # Coordinates only when the block has exactly one site; otherwise unknown per curve.
            "lat": first["lat_n"] if single_site else np.nan,
            "lon": first["lon_n"] if single_site else np.nan,
            "country": str(first["country"]).strip() if single_site else np.nan,
        })
    blocks = pd.DataFrame(blocks)
    curve_map = []
    for b in blocks.itertuples():
        for cid in range(b.loc_block_from, b.loc_block_to + 1):
            curve_map.append({"curve_id": cid, "loc_block_id": b.loc_block_id})
    curve_map = pd.DataFrame(curve_map)
    dup = curve_map["curve_id"].duplicated(keep=False)
    report["curves_in_more_than_one_block"] = sorted(curve_map.loc[dup, "curve_id"].unique().tolist())
    curve_map = curve_map.drop_duplicates("curve_id", keep="first")  # only matters if dup non-empty (reported)
    curve_map = curve_map.merge(blocks, on="loc_block_id", how="left")
    return rows, curve_map, report


# ----------------------------------------------------------------------------------------------
# Per-curve derived descriptors (flags only, nothing removed)
# ----------------------------------------------------------------------------------------------
def curve_descriptors(points: pd.DataFrame) -> pd.DataFrame:
    def per_curve(g: pd.DataFrame) -> pd.Series:
        both = g.dropna(subset=["t_hour", "I_cm"]).sort_values("point_idx")
        dI = np.diff(both["I_cm"].values)
        dt = np.diff(both["t_hour"].values)
        return pd.Series({
            "n_points": len(both),                                       # rows with both t and I
            "n_rows_t_only": int((g["t_hour"].notna() & g["I_cm"].isna()).sum()),
            "n_rows_I_only": int((g["I_cm"].notna() & g["t_hour"].isna()).sum()),
            "n_tension_values": int(g["tension_raw"].notna().sum()),
            "first_t_hour": both["t_hour"].iloc[0] if len(both) else np.nan,
            "first_I_cm": both["I_cm"].iloc[0] if len(both) else np.nan,
            "last_t_hour": both["t_hour"].iloc[-1] if len(both) else np.nan,
            "last_I_cm": both["I_cm"].iloc[-1] if len(both) else np.nan,
            "n_I_decreases": int((dI < 0).sum()),                        # I goes down between rows
            "n_I_zero_steps": int((dI == 0).sum()),                      # I unchanged between rows
            "n_t_nonincreasing_steps": int((dt <= 0).sum()),             # time not strictly increasing
        })
    return points.groupby("curve_id").apply(per_curve).reset_index()


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def main() -> None:
    print(f"Reading {XLSX}")
    xl = pd.ExcelFile(XLSX, engine="openpyxl")
    print("Sheets:", xl.sheet_names)

    # --- curves (time, cumulative infiltration, tension) ---
    T, rep_T = curve_sheet_to_long(pd.read_excel(xl, "T_Hour", dtype=object), "T", "t_hour")
    I, rep_I = curve_sheet_to_long(pd.read_excel(xl, "I_cm", dtype=object), "I", "I_cm")
    ten_raw_df = pd.read_excel(xl, "Tension_cm", dtype=object)
    # In the Tension_cm sheet some column headers are written "Ixxxx" or "Txxxx" instead of
    # "Tenxxxx" (a labelling slip in the source file, present in both xlsx and csv). We accept such a
    # column ONLY if its 4-digit number equals its position (column 1 = curve 1, ...); the count of
    # relabelled headers is printed. Any other mismatch stops the script.
    ten_parts, n_relabelled = [], 0
    ten_cols = [c for c in ten_raw_df.columns if not str(c).startswith("Unnamed")]
    for pos, c in enumerate(ten_cols, start=1):
        m = re.fullmatch(r"(Ten|I|T)(\d{4})", str(c))
        if not m or int(m.group(2)) != pos:
            raise ValueError(f"Tension_cm column {pos} has unexpected header {c!r}")
        n_relabelled += m.group(1) != "Ten"
        raw = ten_raw_df[c].map(lambda v: v.strip() if isinstance(v, str) else v)
        raw = raw.where(~raw.isin(["", "NaN"]), np.nan)
        num, _ = to_number(raw)
        ten_parts.append(pd.DataFrame({"curve_id": pos, "point_idx": np.arange(len(raw)),
                                       "tension_raw": raw.astype(object).values, "tension_cm": num.values}))
    TEN = pd.concat(ten_parts, ignore_index=True)
    ten_text = TEN.loc[TEN["tension_raw"].notna() & TEN["tension_cm"].isna(), "tension_raw"].astype(str).value_counts().to_dict()

    for name, rep in [("T_Hour", rep_T), ("I_cm", rep_I)]:
        print(f"{name}: {rep['n_columns']} curve columns; unexpected columns: {rep['unexpected_columns']}; "
              f"unparsed tokens: {rep['unparsed_tokens']}")
    print(f"Tension_cm: {len(ten_cols)} curve columns ({n_relabelled} with header 'I..'/'T..' "
          f"instead of 'Ten..', matched by position); text values: {ten_text}")

    points = T.merge(I, on=["curve_id", "point_idx"], how="outer").merge(TEN, on=["curve_id", "point_idx"], how="left")
    points = points[points[["t_hour", "I_cm", "tension_raw"]].notna().any(axis=1)].copy()
    points = points.sort_values(["curve_id", "point_idx"]).reset_index(drop=True)

    # --- curve-level tables ---
    meta, rep_meta = load_metadata(xl)
    stats = load_statistics(xl)
    _, loc_map, rep_loc = load_locations(xl)
    print("Metadata units row:", rep_meta["units_row"])
    print("Metadata columns with some non-numeric values (kept as text + __num):",
          {k: dict(list(v.items())[:5]) for k, v in rep_meta["unparsed"].items()})
    print("Locations: unparsed lat:", rep_loc["unparsed_lat"], "unparsed lon:", rep_loc["unparsed_lon"],
          "curves in >1 block:", rep_loc["curves_in_more_than_one_block"])

    all_ids = sorted(set(points["curve_id"]) | set(meta["curve_id"]) | set(stats["curve_id"]))
    curves = pd.DataFrame({"curve_id": all_ids})
    curves["in_curve_sheets"] = curves["curve_id"].isin(points["curve_id"])
    curves["in_metadata"] = curves["curve_id"].isin(meta["curve_id"])
    curves["in_statistics"] = curves["curve_id"].isin(stats["curve_id"])
    curves = (curves.merge(meta, on="curve_id", how="left")
                    .merge(stats, on="curve_id", how="left")
                    .merge(loc_map, on="curve_id", how="left")
                    .merge(curve_descriptors(points), on="curve_id", how="left"))

    curves["instrument_name"] = curves["Instrument"].map(INSTRUMENT_NAMES)
    curves["texture_fractions_complete"] = curves[["Sand", "Silt", "Clay"]].notna().all(axis=1)
    curves["sand_silt_clay_sum"] = curves[["Sand", "Silt", "Clay"]].sum(axis=1, min_count=3)
    curves["usda_class_computed"] = [usda_texture_class(s, si, c) for s, si, c in
                                     zip(curves["Sand"], curves["Silt"], curves["Clay"])]
    curves["db_texture_class_as_usda"] = curves["Texture Class"].map(
        lambda v: DB_TEXTURE_LABEL.get(v.strip().upper(), np.nan) if isinstance(v, str) else np.nan)
    for name, (lo, hi) in FLAG_RANGES.items():
        curves[name] = curves["curve_id"].between(lo, hi)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    tidy = points.merge(curves, on="curve_id", how="left")
    # Mixed-type object columns are stored as strings in parquet (values unchanged; NaN kept).
    for df in (curves, tidy):
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].map(lambda v: v if pd.isna(v) else str(v))
    curves.to_parquet(DATA_PROCESSED / "swig_curves.parquet", index=False)
    curves.to_csv(DATA_PROCESSED / "swig_curves.csv", index=False)
    tidy.to_parquet(DATA_PROCESSED / "swig_points.parquet", index=False)
    print(f"Saved {len(curves)} curves -> {DATA_PROCESSED / 'swig_curves.parquet'} (+ .csv)")
    print(f"Saved {len(tidy)} point rows -> {DATA_PROCESSED / 'swig_points.parquet'}")


if __name__ == "__main__":
    main()
