"""Count what is in SWIG (no cleaning, no filtering). Reads data/processed/swig_curves.parquet
(made by load_swig.py) and writes results/track1_swig/swig_inventory.csv.

Run from the project root, after load_swig:
    python -m src.track1_swig.swig_inventory

Every row of the output = (section, item, count, definition). The definition column states exactly
how each count was computed so that it can be quoted in reports/RESULTS.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import DATA_PROCESSED, RESULTS_SWIG  # noqa: E402

USDA_ORDER = ["sand", "loamy sand", "sandy loam", "loam", "silt loam", "silt", "sandy clay loam",
              "clay loam", "silty clay loam", "sandy clay", "silty clay", "clay", "unclassified", "ambiguous"]


def main() -> None:
    c = pd.read_parquet(DATA_PROCESSED / "swig_curves.parquet")
    rows = []

    def add(section, item, count, definition):
        rows.append({"section": section, "item": item, "count": int(count), "definition": definition})

    # --- totals ---
    add("totals", "curves (union of all sheets)", len(c), "distinct curve ids in I_cm/T_Hour/Metadata/Statistics")
    add("totals", "curves with >=1 point", (c["n_points"] > 0).sum(), "curves with at least one row having both T and I")
    add("totals", "curves in Metadata", c["in_metadata"].sum(), "curve id present in Metadata sheet")
    add("totals", "curves in Statistics", c["in_statistics"].sum(), "curve id present in Statistics sheet")
    add("totals", "points (rows with T and I)", c["n_points"].sum(), "sum over curves of rows with both T_Hour and I_cm")

    # --- label availability ---
    add("labels", "texture fractions (sand, silt, clay all present)", c["texture_fractions_complete"].sum(),
        "Metadata Sand, Silt, Clay all non-empty")
    add("labels", "texture class given by database (not empty, not 'Error')",
        c["db_texture_class_as_usda"].notna().sum(), "Metadata 'Texture Class' maps to a USDA name")
    add("labels", "database texture class = 'Error'",
        (c["Texture Class"].astype(str).str.strip().str.upper() == "ERROR").sum(), "Metadata 'Texture Class' == Error")
    for col, label in [("Db", "bulk density Db (g/cm3)"), ("OC", "organic carbon OC (%)"),
                       ("WC_i", "initial water content WC_i (cm3/cm3)"), ("Ksat", "measured Ksat (cm/h)")]:
        add("labels", label, c[col].notna().sum(), f"Metadata '{col}' non-empty")
    add("labels", "texture + Db + OC all present",
        (c["texture_fractions_complete"] & c["Db"].notna() & c["OC"].notna()).sum(), "all three non-empty")
    add("labels", "texture + Db + OC + WC_i all present",
        (c["texture_fractions_complete"] & c["Db"].notna() & c["OC"].notna() & c["WC_i"].notna()).sum(),
        "all four non-empty")
    s = c["sand_silt_clay_sum"]
    add("labels", "sand+silt+clay differs from 100 by >1", ((s - 100).abs() > 1).sum(), "|Sand+Silt+Clay-100| > 1 (texture-complete curves)")
    add("labels", "sand+silt+clay differs from 100 by >5", ((s - 100).abs() > 5).sum(), "|Sand+Silt+Clay-100| > 5")

    # --- measurement method ---
    inst = c["Instrument"].map(lambda v: f"{int(v)}: " if pd.notna(v) else "") + c["instrument_name"].fillna("not reported")
    for k, v in inst.value_counts().sort_index().items():
        add("method: Metadata Instrument", k, v, "Metadata 'Instrument' code (names from Read me Table 1)")
    dim = c["stat_dim"].map({1.0: "1-D (Statistics '1D = 1, 3D =3' = 1)", 3.0: "3-D (= 3)"}).fillna("empty (not fitted by authors)")
    for k, v in dim.value_counts().items():
        add("method: Statistics 1-D/3-D", k, v, "Statistics column '1D = 1, 3D =3'")
    inc = c["stat_included"].map({1.0: "Included = 1", 0.0: "Excluded = 0"}).fillna("empty")
    for k, v in inc.value_counts().items():
        add("method: Statistics included", k, v, "Statistics column 'Included = 1, Excluded = 0'")
    ct = pd.crosstab(inst, dim)
    for i in ct.index:
        for j in ct.columns:
            if ct.loc[i, j]:
                add("method: Instrument x 1-D/3-D", f"{i} | {j}", ct.loc[i, j], "cross-tabulation")

    # --- texture classes ---
    vc = c["usda_class_computed"].value_counts()
    for k in USDA_ORDER:
        add("texture: USDA class computed from fractions", k, vc.get(k, 0),
            "NRCS triangle inequalities on Sand/Silt/Clay as reported (src/track1_swig/load_swig.py::usda_texture_class)")
    vc = c["db_texture_class_as_usda"].value_counts()
    for k in USDA_ORDER[:-1]:
        add("texture: class given by database", k, vc.get(k, 0), "Metadata 'Texture Class'")
    both = c["usda_class_computed"].notna() & c["db_texture_class_as_usda"].notna()
    add("texture: agreement", "both computed and database class available", both.sum(), "")
    add("texture: agreement", "computed == database class",
        (both & (c["usda_class_computed"] == c["db_texture_class_as_usda"])).sum(), "")
    add("texture: agreement", "database class present but fractions missing",
        (c["db_texture_class_as_usda"].notna() & ~c["texture_fractions_complete"]).sum(), "")

    # --- flagged ranges ---
    for col, label in [("flag_1211_1420_water_repellent", "curves 1211-1420 (water repellency, ESSD Sect. 3.7)"),
                       ("flag_3746_3833_macropore", "curves 3746-3833 (possible macropore flow, ESSD Sect. 3.7)")]:
        add("flagged ranges", label, c[col].sum(), "curve id in range (inclusive)")
        add("flagged ranges", label + " with >=1 point", (c[col] & (c["n_points"] > 0)).sum(), "")

    # --- curve quality (counted, not removed) ---
    n = c["n_points"]
    add("quality", "curves with 0 points", (n == 0).sum(), "no row with both T and I")
    add("quality", "curves with fewer than 5 points", (n < 5).sum(), "n_points < 5 (points = rows with both T and I, including a (0,0) start row)")
    add("quality", "curves with I decreasing at least once", (c["n_I_decreases"] > 0).sum(), "any I[k+1] < I[k] in row order")
    add("quality", "curves with I unchanged at least once", (c["n_I_zero_steps"] > 0).sum(), "any I[k+1] == I[k] (plateau)")
    add("quality", "curves non-increasing in I (decrease OR plateau)",
        ((c["n_I_decreases"] > 0) | (c["n_I_zero_steps"] > 0)).sum(), "union of the two rows above")
    add("quality", "curves with time not strictly increasing", (c["n_t_nonincreasing_steps"] > 0).sum(), "any T[k+1] <= T[k]")
    add("quality", "curves with rows having T but no I", (c["n_rows_t_only"] > 0).sum(), "")
    add("quality", "curves with rows having I but no T", (c["n_rows_I_only"] > 0).sum(), "")
    add("quality", "curves not starting at (0,0)", ((c["first_t_hour"] != 0) | (c["first_I_cm"] != 0)).sum() - (n == 0).sum(),
        "first point has T != 0 or I != 0 (curves with points only)")
    add("quality", "curves with tension values", (c["n_tension_values"] > 0).sum(), "any non-empty Tension_cm cell")
    add("quality", "fewer than 5 points OR I decreasing",
        ((n < 5) | (c["n_I_decreases"] > 0)).sum(), "union")

    # --- locations / sources ---
    add("locations", "location blocks (Locations rows with a From code)", c["loc_block_id"].nunique(), "")
    add("locations", "curves linked to a location block", c["loc_block_id"].notna().sum(), "curve id inside a From-To range")
    add("locations", "curves in single-site blocks with numeric lat/lon", c["lat"].notna().sum(), "")
    add("locations", "curves in multi-site blocks (site per curve unknown)", (c["loc_n_sites_in_block"] > 1).sum(), "")

    out = pd.DataFrame(rows)
    RESULTS_SWIG.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS_SWIG / "swig_inventory.csv", index=False)
    with pd.option_context("display.max_rows", None, "display.width", 250, "display.max_colwidth", 70):
        print(out[["section", "item", "count"]].to_string(index=False))
    print(f"\nSaved {RESULTS_SWIG / 'swig_inventory.csv'}")


if __name__ == "__main__":
    main()
