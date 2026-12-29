"""Build step 3 (offline): match GAUL 2025 state/district names (cell_admin.csv) to Soil Health Card names.

Rules (fixed here, before looking at the app output):
- state: normalised exact match (lower case, '&' -> 'and', letters only), plus a short explicit alias list for GAUL
  spellings that differ (listed below, each checked by eye against both name lists);
- district, inside the matched state: normalised exact match, else difflib close match with cutoff 0.85
  ("fuzzy"), else no match. Unmatched districts make the app fall back to the state and say so.
Output: app/data/district_match.csv (gaul_state, gaul_district, shc_state, shc_district, method) and counts printed.
"""
import difflib
import re
from pathlib import Path

import pandas as pd

APP = Path(__file__).resolve().parents[1]
STATE_ALIAS = {"arunchalpradesh": "arunachalpradesh", "andamanandnicobar": "andamanandnicobarislands"}


def norm(s):
    s = str(s).lower().replace("&", "and")
    return re.sub(r"[^a-z]", "", s)


def main():
    adm = pd.read_csv(APP / "data" / "cell_admin.csv")
    shc = pd.read_csv(APP / "data" / "shc" / "shc_block_levels.csv.gz", usecols=["state_name", "district_name"]).drop_duplicates()
    shc_states = {norm(s): s for s in shc.state_name.unique()}
    pairs = adm[["gaul_state", "gaul_district"]].drop_duplicates()
    rows = []
    for gs, gd in pairs.itertuples(index=False):
        ns = STATE_ALIAS.get(norm(gs), norm(gs))
        ss = shc_states.get(ns)
        if ss is None:
            rows.append((gs, gd, None, None, "no state")); continue
        dmap = {norm(d): d for d in shc[shc.state_name == ss].district_name}
        nd = norm(gd)
        if nd in dmap:
            rows.append((gs, gd, ss, dmap[nd], "exact")); continue
        m = difflib.get_close_matches(nd, list(dmap), n=1, cutoff=0.85)
        rows.append((gs, gd, ss, dmap[m[0]] if m else None, "fuzzy" if m else "state only"))
    out = pd.DataFrame(rows, columns=["gaul_state", "gaul_district", "shc_state", "shc_district", "method"])
    out.to_csv(APP / "data" / "district_match.csv", index=False)
    print(out.method.value_counts().to_string())
    print("fuzzy matches (check):\n", out[out.method == "fuzzy"].to_string())
    print("states not matched:", sorted(out[out.method == "no state"].gaul_state.unique()))


if __name__ == "__main__":
    main()
