"""S3orb Soil Advisor: all non-UI logic (data loading, rules, fits, scoring, report, retrieval).

Every advice text comes from app/rules.yaml (with its source). Nothing here calls the internet or a generative model.
"""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

APP = Path(__file__).resolve().parent
ROOT = APP.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PRESETS = {                                   # name: (lat, lon)
    "Naya Raipur (Chhattisgarh)": (21.16, 81.79),
    "Punjab (Ludhiana)": (30.90, 75.85),
    "Western Rajasthan (Barmer)": (25.75, 71.39),
    "Kerala (Palakkad)": (10.78, 76.65),
    "Deccan black-soil area (Akola, Maharashtra)": (20.70, 77.00),
    "Gangetic plain (Patna, Bihar)": (25.59, 85.14),
}


# ---------------------------------------------------------------- loading
@lru_cache(maxsize=1)
def rules() -> dict:
    return yaml.safe_load((APP / "rules.yaml").read_text(encoding="utf-8"))


def src(key: str) -> dict:
    return rules()["sources"][key]


def cite(key: str, status: str | None = None) -> str:
    s = src(key)
    st = status or s["status"]
    tag = {"verified": "", "s3orb_rule": " [S3orb rule]", "to_verify": " [to verify]"}.get(st, "")
    return f"{s['cite']}{tag}"


@lru_cache(maxsize=1)
def cells() -> pd.DataFrame:
    c = pd.read_parquet(APP / "data" / "cells.parquet")
    adm = pd.read_csv(APP / "data" / "cell_admin.csv")
    m = pd.read_csv(APP / "data" / "district_match.csv")
    c = c.merge(adm, on="cell_id", how="left").merge(m, on=["gaul_state", "gaul_district"], how="left")
    return c


@lru_cache(maxsize=1)
def model_card() -> dict:
    return json.loads((APP / "models" / "model_info.json").read_text())


@lru_cache(maxsize=1)
def shc() -> pd.DataFrame:
    return pd.read_csv(APP / "data" / "shc" / "shc_block_levels.csv.gz")


# ---------------------------------------------------------------- 1. My farm
def nearest_cell(lat: float, lon: float) -> dict:
    c = cells()
    d2 = ((c.lat - lat) ** 2 + ((c.lon - lon) * np.cos(np.radians(lat))) ** 2).to_numpy()
    i = int(np.argmin(d2))
    r = c.iloc[i].to_dict()
    r["distance_km"] = float(np.sqrt(d2[i]) * 111.0)
    return r


def farm_summary(cell: dict) -> dict:
    R = rules()["drying"]
    card = model_card()["targets"]
    out = {"cell": cell, "enough": bool(pd.notna(cell.get("n_kept")) and cell["n_kept"] >= R["min_drydowns"]
                                        and pd.notna(cell.get("est_sand_pct")))}
    if out["enough"]:
        tau = float(cell["tau_median"])
        out["tau"] = tau
        out["meaning"] = R["meaning"]["text"].format(tau=f"{tau:.1f}")
        band = next(b for b in R["interval_hint"]["bands"] if tau <= b["max_tau"])
        out["hint"] = band["text"].format(tau=f"{tau:.1f}")
        out["est_sand"], out["est_clay"] = float(cell["est_sand_pct"]), float(cell["est_clay_pct"])
        out["mae_sand"], out["mae_clay"] = card["sand_pct"]["test_mae"], card["clay_pct"]["test_mae"]
    return out


def texture_from_sand_clay(sand: float, clay: float) -> str:
    """USDA texture class via the research function (src/track1_swig/load_swig.usda_texture_class, transcribed from the
    Soil Survey Manual 2017 Ch. 3, verified 12 Dec 2026); silt = 100 - sand - clay."""
    from src.track1_swig.load_swig import usda_texture_class
    return usda_texture_class(sand, 100 - sand - clay, clay)


def texture_group(cls: str) -> str | None:
    g = rules()["feel"]["texture_group"]
    for k in ("light", "medium", "heavy"):
        if cls in g[k]:
            return k
    return None


# ---------------------------------------------------------------- 2. Water soak test
def philip_fit(t_min: np.ndarray, I_mm: np.ndarray) -> dict | None:
    """Philip two-term fit I = S*sqrt(t) + K*t with our research fit code (src/track1_swig/features.fit_curve,
    non-negative least squares; the 3-D design matrix is exactly [sqrt(t), t]). Units: t in hours, I in mm."""
    from src.track1_swig.features import fit_curve
    t_h, I = np.asarray(t_min, float) / 60.0, np.asarray(I_mm, float)
    ok = t_h > 0
    if ok.sum() < 3:
        return None
    f = fit_curve(t_h[ok], I[ok] - 0.0, "3-D")
    return {"S": f["S"], "K": f["B"], "R2": f["R2"], "RMSE": f["RMSE"]}


def rate_class(rate: float) -> dict:
    S = rules()["soak"]
    cls = next(c for c in S["rate_classes"]["classes"] if rate < c["max"])
    basic = [r["soil"] for r in S["basic_rate_table"]["rows"] if r["lo"] <= rate < r["hi"]]
    return {"label": cls["label"], "range": cls["text"], "basic_like": basic[0] if basic else "below the clay band"}


def soak_advice(rate: float, quick: bool) -> list[dict]:
    out = []
    for a in rules()["soak"]["advice"]:
        if a["id"] == "soak_high" and rate > 30: out.append(a)
        elif a["id"] == "soak_medium" and 5 <= rate <= 30: out.append(a)
        elif a["id"] == "soak_low" and rate < 5: out.append(a)
        elif a["id"] == "soak_quick_caveat" and quick: out.append(a)
    return out


def drainage_from_rate(rate: float) -> str:
    return "poorly" if rate < 5 else ("excessive" if rate > 30 else "well")


@lru_cache(maxsize=1)
def swig_examples() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (pd.read_csv(APP / "data" / "swig_examples.csv"), pd.read_csv(APP / "data" / "swig_examples_quick.csv"))


# ---------------------------------------------------------------- 3. Look and feel
def thien(ball: bool, ribbon: str, feel: str) -> str:
    c = rules()["feel"]["flowchart"]["classes"]
    if not ball: return c["no_ball"]
    if ribbon == "none": return c["no_ribbon"]
    return c[ribbon][feel]


def observations(answers: dict) -> list[dict]:
    return [o for o in rules()["feel"]["observations"] if answers.get(o["id"])]


# ---------------------------------------------------------------- 4. Nutrients
def shc_levels(state: str, district: str | None = None, block: str | None = None) -> tuple[pd.DataFrame, int]:
    d = shc()
    d = d[d.state_name == state]
    if district: d = d[d.district_name == district]
    if block: d = d[d.block_name == block]
    g = d.groupby(["nutrient_name", "nutrient_level"]).value.sum().reset_index()
    tot = g.groupby("nutrient_name").value.transform("sum")
    g["share"] = g.value / tot
    n = int(d[d.nutrient_name == "Nitrogen"].value.sum()) if "Nitrogen" in set(d.nutrient_name) else int(tot.max() if len(tot) else 0)
    return g, n


def nutrient_attention(g: pd.DataFrame) -> list[dict]:
    A = rules()["nutrients"]["attention"]
    out = []
    for nut, sub in g.groupby("nutrient_name"):
        s = dict(zip(sub.nutrient_level, sub.share))
        if nut == "Soil Ph":
            for lv in ("Acidic", "Alkaline"):
                if s.get(lv, 0) >= A["share"]:
                    out.append({"nutrient": "Soil pH", "level": lv, "share": s[lv]})
            continue
        for lv in A["poor_levels"]:
            if s.get(lv, 0) >= A["share"]:
                out.append({"nutrient": nut, "level": lv, "share": s[lv]})
    return out


def block_ph_band(g: pd.DataFrame) -> str | None:
    p = g[g.nutrient_name == "Soil Ph"]
    if p.empty: return None
    return p.sort_values("share").nutrient_level.iloc[-1]


# ---------------------------------------------------------------- 5. Crops
def _range_check(v, opt, ab):
    if v is None or not opt: return None
    if opt[0] <= v <= opt[1]: return "ok"
    if ab[0] <= v <= ab[1]: return "caution"
    return "no"


def _band_check(band, opt, ab):
    if band is None or not opt: return None
    lo, hi = band
    if lo >= opt[0] - 1e-9 and hi <= opt[1] + 1e-9: return "ok"
    if hi > ab[0] and lo < ab[1]: return "caution"     # overlaps the absolute range
    return "no"


def _set_check(v, opt, ab):
    if v is None or not ab: return None
    if "wide" in opt or v in opt: return "ok"
    if "wide" in ab or v in ab: return "caution"
    return "no"


def score_crops(tex_group: str | None, drainage: str | None, rain: float | None, ph_band_name: str | None) -> list[dict]:
    C = rules()["crops"]
    ph_band = C["ph_from_shc"]["bands"].get(ph_band_name) if ph_band_name else None
    out = []
    for cr in C["list"]:
        checks = []
        r = _range_check(rain, cr["rain_opt"], cr["rain_abs"])
        if r == "no" and rain < cr["rain_abs"][0]:
            r = "caution"           # too little rain: irrigation can make up for it (S3orb rule); too much rain stays "no"
        if r: checks.append(("Rainfall", r, f"your area ~{rain:.0f} mm/yr; ECOCROP best {cr['rain_opt'][0]}-{cr['rain_opt'][1]}, "
                                            f"possible {cr['rain_abs'][0]}-{cr['rain_abs'][1]}"
                             + ("" if r == "ok" else (" (less than best: irrigation can make up for it)" if rain < cr["rain_opt"][0]
                                                       else " (more rain than this crop needs at best)"))))
        p = _band_check(ph_band, cr["ph_opt"], cr["ph_abs"])
        if p: checks.append(("Soil pH", p, f"block soils mostly {ph_band_name.lower()}; ECOCROP best pH {cr['ph_opt'][0]}-{cr['ph_opt'][1]}"))
        t = _set_check(tex_group, cr["tex_opt"], cr["tex_abs"])
        if t: checks.append(("Texture", t, f"your soil {tex_group}; ECOCROP best {', '.join(cr['tex_opt']) or 'not listed'}"))
        d = _set_check(drainage, cr["drain_opt"], cr["drain_abs"])
        if d: checks.append(("Drainage", d, f"your field drains {drainage}; ECOCROP best {', '.join(cr['drain_opt']) or 'not listed'}"))
        vals = [c[1] for c in checks]
        overall = "not recommended" if "no" in vals else ("well suited" if vals and all(v == "ok" for v in vals) else "possible")
        if not vals: overall = "not checked"
        out.append({**cr, "checks": checks, "overall": overall})
    order = {"well suited": 0, "possible": 1, "not recommended": 2, "not checked": 3}
    return sorted(out, key=lambda c: (order[c["overall"]], -sum(v[1] == "ok" for v in c["checks"])))


# ---------------------------------------------------------------- 6. Report + PDF
def build_report(S: dict) -> list[dict]:
    """S = st.session_state-like dict. Returns items: section, text, source."""
    items = []
    f = S.get("farm")
    if f:
        if f["enough"]:
            items.append({"section": "Irrigation", "text": f["hint"], "source": cite("mccoll2017") + "; hint thresholds [S3orb rule]"})
            items.append({"section": "Soil (satellite estimate)", "text": f"Sand about {f['est_sand']:.0f} % and clay about {f['est_clay']:.0f} % "
                          f"(typical error about +/- {f['mae_sand']:.1f} and +/- {f['mae_clay']:.1f} percentage points).", "source": cite("s3orb_research")})
        else:
            items.append({"section": "Irrigation", "text": "Not enough satellite drydowns here for a drying-time estimate.", "source": cite("s3orb_research")})
    s = S.get("soak")
    if s:
        for a in s["advice"]:
            items.append({"section": "Irrigation", "text": a["text"], "source": cite(a["source"])})
    fl = S.get("feel")
    if fl:
        items.append({"section": "Soil care", "text": f"Texture by feel: {fl['texture']}.", "source": fl["source"]})
        for o in fl["warnings"]:
            items.append({"section": "Warnings", "text": o["text"], "source": cite(o["source"])})
    n = S.get("nutrients")
    if n:
        for a in n["attention"]:
            items.append({"section": "Nutrients to watch", "text": f"{a['nutrient']}: {a['share']:.0%} of tested samples in your {n['level_name']} are {a['level'].lower()}.",
                          "source": cite("shc_data") + "; flag rule [S3orb rule]"})
        items.append({"section": "Nutrients to watch", "text": rules()["nutrients"]["always"], "source": cite("shc_data")})
    c = S.get("crops")
    if c:
        good = [x["name"] for x in c if x["overall"] == "well suited"][:6]
        poss = [x["name"] for x in c if x["overall"] == "possible"][:6]
        if good: items.append({"section": "Crops", "text": "Well suited: " + ", ".join(good) + ".", "source": cite("ecocrop") + "; scoring [S3orb rule]"})
        if poss: items.append({"section": "Crops", "text": "Possible: " + ", ".join(poss) + ".", "source": cite("ecocrop") + "; scoring [S3orb rule]"})
    order = ["Irrigation", "Crops", "Nutrients to watch", "Soil (satellite estimate)", "Soil care", "Warnings"]
    return sorted(items, key=lambda it: order.index(it["section"]))      # stable: keeps the order within a section


def report_pdf(place: str, items: list[dict]) -> bytes:
    from fpdf import FPDF

    def clean(s: str) -> str:            # core PDF fonts are Latin-1 only
        rep = {"τ": "tau", "≥": ">=", "≤": "<=", "–": "-", "—": "-", "±": "+/-", "³": "3", "✓": "OK", "⚠️": "!", "’": "'", "“": '"', "”": '"'}
        for a, b in rep.items(): s = s.replace(a, b)
        return s.encode("latin-1", "replace").decode("latin-1")

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, margin=18)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 9, clean("S3orb Soil Advisor - farmer card"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, clean(f"Location: {place}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    sec = None
    for it in items:
        if it["section"] != sec:
            sec = it["section"]
            pdf.set_font("Helvetica", "B", 12); pdf.ln(1)
            pdf.cell(0, 7, clean(sec), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 5, clean("- " + it["text"]), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "I", 8); pdf.set_text_color(90, 90, 90)
        pdf.multi_cell(0, 4, clean("  Source: " + it["source"]), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0, 0, 0)
    pdf.ln(4); pdf.set_font("Helvetica", "B", 9)
    pdf.multi_cell(0, 5, clean(rules()["report"]["footer"]), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


# ---------------------------------------------------------------- 7. Q&A (retrieval only)
def kb_entries(report_items: list[dict] | None = None) -> list[dict]:
    """Every verified text the app can answer with: rules, crop facts, method notes, current report."""
    R = rules()
    E = []
    def add(q, a, s): E.append({"q": q, "a": a, "source": s})
    for st in R["soak"]["method"]["steps"]:
        add("How do I do the water soak test with a tin can?", st, cite("fao_tm5"))
    add("How do I do the water soak test? steps", " ".join(R["soak"]["method"]["steps"]), cite("fao_tm5"))
    add("Why should I repeat the soak test?", R["soak"]["method"]["note"], cite("fao_tm5"))
    for c in R["soak"]["rate_classes"]["classes"]:
        add(f"What is a {c['label'].lower()} infiltration rate?", f"{c['label']} infiltration rate: {c['text']}.", cite("fao_tm1"))
    for r in R["soak"]["basic_rate_table"]["rows"]:
        hi = "more" if r["hi"] > 1e8 else f"{r['hi']}"
        add(f"How fast does water soak into {r['soil']} soil?", f"FAO basic infiltration rate for {r['soil']}: {r['lo']}-{hi} mm/hour (steady rate after a long test).", cite("fao_tm5"))
    for a in R["soak"]["advice"]:
        add({"soak_high": "Which irrigation method for sandy soil where water soaks in fast? drip or sprinkler",
             "soak_medium": "Can I use furrow or basin irrigation on my field?",
             "soak_low": "Water soaks in slowly and stands in my field, what should I do?",
             "soak_quick_caveat": "Why is my quick soak test reading high?"}[a["id"]], a["text"], cite(a["source"]))
    for o in R["feel"]["observations"]:
        add(o["question"] + " What does it mean?", o["text"], cite(o["source"]))
    add("How do I find my soil texture by feel?", R["feel"]["flowchart"]["start"] + " Then squeeze it into a ball and push it into a ribbon between thumb and finger; the ribbon length and grittiness tell the texture.", cite("thien1979"))
    for q in R["feel"]["quick"]["options"]:
        add(f"My soil is {q['key']}. What texture is it?", f"{q['label']}: {q['texture']}.", cite("fao_tm1"))
    add("What does the drying time tau mean?", R["drying"]["meaning"]["text"].format(tau="tau") + " " + R["drying"]["meaning"]["note"], cite("mccoll2017"))
    add("How often should I irrigate? irrigation interval", " ".join(b["text"].format(tau="tau") for b in R["drying"]["interval_hint"]["bands"]), cite("mccoll2017") + "; thresholds [S3orb rule]")
    add("Which fertiliser and how much should I apply? dose urea DAP", R["nutrients"]["always"], cite("shc_data"))
    add("Is the nutrient information for my own field?", R["nutrients"]["label"].format(n="many"), cite("shc_data"))
    for cr in R["crops"]["list"]:
        add(f"What soil and rainfall does {cr['name']} need?",
            f"{cr['name']} ({cr['sci']}), FAO ECOCROP: best pH {cr['ph_opt'][0]}-{cr['ph_opt'][1]} (possible {cr['ph_abs'][0]}-{cr['ph_abs'][1]}); "
            f"best annual rainfall {cr['rain_opt'][0]}-{cr['rain_opt'][1]} mm (possible {cr['rain_abs'][0]}-{cr['rain_abs'][1]}); "
            f"texture {', '.join(cr['tex_opt']) or 'not listed'}; drainage {', '.join(cr['drain_opt']) or 'not listed'}.",
            f"FAO ECOCROP data sheet id {cr['id']}")
        E[-1]["crop_words"] = [w for w in re.findall(r"[a-z]+", cr["name"].lower()) if w not in ("bean", "millet", "indian", "cluster")]
    for it in report_items or []:
        add(f"My farm report: {it['section']}", it["text"], "Your current S3orb report; " + it["source"])
    return E


class Retriever:
    """Sentence-embedding retrieval (all-MiniLM-L6-v2, loaded from app/models/minilm, offline). No generation."""
    def __init__(self):
        import os
        os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"   # never contact the internet
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(str(APP / "models" / "minilm"), device="cpu")
        self.n_params = sum(p.numel() for p in self.m.parameters())

    def answer(self, question: str, entries: list[dict]) -> dict:
        # A crop fact is only a candidate if the question names that crop (e.g. 'wheat', 'bajra', 'tur'):
        # stops "tea" or "banana" from being answered with another crop's facts.
        qw = set(re.findall(r"[a-z]+", question.lower()))
        entries = [e for e in entries if not e.get("crop_words") or qw & set(e["crop_words"])]
        keys = [e["q"] + " " + e["a"] for e in entries]
        E = self.m.encode(keys, normalize_embeddings=True, convert_to_numpy=True)
        q = self.m.encode([question], normalize_embeddings=True, convert_to_numpy=True)[0]
        s = E @ q
        i = int(np.argmax(s))
        thr = rules()["qa"]["threshold"]
        if s[i] < thr:
            return {"ok": False, "text": rules()["qa"]["fallback"], "score": float(s[i])}
        return {"ok": True, "text": entries[i]["a"], "source": entries[i]["source"], "score": float(s[i]), "matched": entries[i]["q"]}
