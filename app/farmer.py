"""Plain-language layer for the farmer pages: turns answers into report cards, a sources list and a one-page PDF.

All facts, thresholds and numbers come from logic.py and rules.yaml (unchanged); the wording comes from
rules.yaml -> farmer. Nothing here calls the internet or a generative model.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd

import logic as L


def F() -> dict:
    return L.rules()["farmer"]


@lru_cache(maxsize=1)
def places() -> list[dict]:
    """Presets with their satellite cell and a one-word area soil hint (from the cell's mapped soil texture)."""
    out = []
    for p in F()["places"]["list"]:
        c = L.nearest_cell(p["lat"], p["lon"])
        cls = L.texture_from_sand_clay(c["sand_pct"], c["clay_pct"]) if pd.notna(c["sand_pct"]) else None
        grp = L.texture_group(cls) if isinstance(cls, str) else None
        hint = {"light": "sandy", "medium": "loamy", "heavy": "clayey"}.get(grp, "")
        out.append({**p, "hint": hint, "group": grp, "n_kept": c["n_kept"]})
    return out


# ---------------------------------------------------------------- soak answer -> rate / advice
def soak_from_answer(speed: str | None, minutes: float | None) -> dict | None:
    """speed: fast / medium / slow / none. Minutes (2nd 25 mm fill) override the speed when given."""
    S = F()["soak"]
    if minutes and minutes > 0:
        rate = S["fill_mm"] * 60.0 / minutes
        cat = "fast" if minutes < S["fast_max_min"] else ("slow" if minutes > S["slow_min_min"] else "medium")
        adv = [a for a in L.soak_advice(rate, quick=True) if a["id"] != "soak_quick_caveat"]
        return {"cat": cat, "rate": rate, "advice_id": adv[0]["id"], "advice": adv[0], "from_minutes": True}
    if speed in ("fast", "medium", "slow"):
        aid = S["category_advice"][speed]
        adv = next(a for a in L.rules()["soak"]["advice"] if a["id"] == aid)
        return {"cat": speed, "rate": None, "advice_id": aid, "advice": adv, "from_minutes": False}
    return None


# ---------------------------------------------------------------- nutrients -> pills
def nutrient_pills(g: pd.DataFrame, top: int = 3) -> list[dict]:
    N = F()["nutrients"]
    rows = []
    for nut, sub in g.groupby("nutrient_name"):
        if nut not in N["names"]:
            continue                                     # pH and salinity are not nutrients
        if sub.value.sum() < N["min_tests"]:
            continue                                     # too few area tests for this nutrient (rules.yaml farmer.nutrients.min_tests)
        s = dict(zip(sub.nutrient_level, sub.share))
        poor = sum(s.get(lv, 0.0) for lv in N["poor_levels"])
        lvl = "often" if poor >= N["often"] else ("sometimes" if poor >= N["sometimes"] else "fine")
        rows.append({"name": N["names"][nut], "poor": poor, "level": lvl})
    rows.sort(key=lambda r: -r["poor"])
    return rows[:top]


# ---------------------------------------------------------------- crops -> best / avoid
def crop_picks(scored: list[dict], season: str, tex_group: str | None, rain: float | None = None) -> tuple[list[dict], list[dict]]:
    C = F()["crops"]
    season = season.lower()
    inseason = [c for c in scored if season in c["season"] or "year-round" in c["season"]]

    def rain_gap(c):                                   # 0 inside the best rain range, else relative distance to it
        if rain is None: return 0.0
        lo, hi = c["rain_opt"]
        return 0.0 if lo <= rain <= hi else (lo - rain) / lo if rain < lo else (rain - hi) / hi
    order = {"well suited": 0, "possible": 1, "not recommended": 2, "not checked": 3}
    inseason.sort(key=lambda c: (order[c["overall"]], sum(v[1] == "caution" for v in c["checks"]), rain_gap(c)))

    def short(name):
        return re.sub(r"\s*\(.*\)", "", name)

    def caution_reason(c):
        for fac, v, why in c["checks"]:
            if v == "caution":
                if fac == "Rainfall":
                    return C["caution"]["Rainfall_low" if "less than best" in why else "Rainfall_high"]
                return C["caution"][fac]
        return C["good"]

    def avoid_reason(c):
        for fac, v, why in c["checks"]:
            if v == "no":
                if fac == "Texture":
                    return C["avoid"][f"Texture_{tex_group}"]
                return C["avoid"][fac]
        return ""

    best = [{"name": short(c["name"]), "full": c["name"], "fit": c["overall"],
             "why": C["good"] if c["overall"] == "well suited" else caution_reason(c)}
            for c in inseason if c["overall"] in ("well suited", "possible")][:5]
    avoid = [{"name": short(c["name"]), "full": c["name"], "why": avoid_reason(c)}
             for c in inseason if c["overall"] == "not recommended"][:2]
    return best, avoid


# ---------------------------------------------------------------- the report
def build(place: dict, ans: dict) -> dict:
    """place: {name, region, lat, lon}; ans: feel, standing, crust, cracks (bools), season, speed, minutes."""
    R = L.rules()
    cell = L.nearest_cell(place["lat"], place["lon"])
    farm = L.farm_summary(cell)
    srcs = []                                            # (what, source key or text, status)

    # --- soil
    fm = F()["feel"]["map"].get(ans.get("feel"))
    if fm:
        soil_name, group, soil_from = fm["name"], fm["group"], "your feel test"
        srcs.append(("Soil from feel", L.cite("fao_tm1") + "; mapping to soil group [S3orb rule, to verify]"))
    elif farm["enough"]:
        cls = L.texture_from_sand_clay(farm["est_sand"], farm["est_clay"])
        soil_name, group, soil_from = f"{cls.capitalize()} soil", L.texture_group(cls), "satellite data"
        srcs.append(("Soil from satellite data", L.cite("s3orb_research") +
                     f" Sand about {farm['est_sand']:.0f} %, clay about {farm['est_clay']:.0f} % "
                     f"(test-set mean absolute error {farm['mae_sand']:.1f} / {farm['mae_clay']:.1f} percentage points); "
                     "USDA class; soil group mapping [to verify]"))
    else:
        soil_name, group, soil_from = "Soil type not known", None, None
    soak = soak_from_answer(ans.get("speed"), ans.get("minutes"))
    if soak:
        soil_line = F()["soak"]["said"][soak["cat"]]
        srcs.append(("Soak speed", L.cite("fao_tm5") + "; speed groups and advice bands [S3orb rule]: " + F()["soak"]["note"]))
    elif group:
        soil_line = F()["soil_line"][group]
        srcs.append(("Soak speed by soil type", L.cite("fao_tm5") + " (Table 7, basic infiltration rates)"))
    else:
        soil_line = ""

    # --- water
    if farm["enough"]:
        tau = farm["tau"]
        days = int(round(tau))
        band = next(b for b in F()["water"]["bands"] if tau <= b["max_tau"])
        water = {"days": days, "tau": tau, "line1": F()["water"]["moist"].format(days=days), "line2": band["text"]}
        srcs.append(("Days soil stays moist", L.cite("mccoll2017") + " — " + F()["water"]["note"] +
                     " Hint thresholds [S3orb rule]."))
    else:
        water = {"days": None, "line1": F()["water"]["no_data"], "line2": F()["water"]["no_data_2"]}

    # --- nutrients (district Soil Health Card tests)
    st_, di = cell.get("shc_state"), cell.get("shc_district")
    st_ = st_ if isinstance(st_, str) else None
    di = di if isinstance(di, str) else None
    pills, n_tests, ph, area = [], 0, None, None
    if st_:
        g, _ = L.shc_levels(st_, di)
        pills, ph = nutrient_pills(g), L.block_ph_band(g)
        area = f"{di}, {st_}" if di else st_
        per = g.groupby("nutrient_name").value.sum()      # tests per nutrient (counts differ between nutrients)
        n_tests = int(per.max())
        few = [F()["nutrients"]["names"].get(k, k) for k, v in per.items() if v < F()["nutrients"]["min_tests"]]
        srcs.append(("Nutrients", L.cite("shc_data") + f" {int(per.min()):,} to {n_tests:,} tests per nutrient in {area}. Not your own field. "
                     "Colour levels [S3orb rule]: " + F()["nutrients"]["note"]
                     + (f" Not shown (fewer than {F()['nutrients']['min_tests']} tests) [S3orb rule]: {', '.join(few)}." if few else "")))

    # --- crops
    rain = float(cell["rain_mean_mm_yr"]) if pd.notna(cell.get("rain_mean_mm_yr")) else None
    scored = L.score_crops(group, None, rain, ph)
    season = ans.get("season") or "kharif"
    best, avoid = crop_picks(scored, season, group, rain)
    srcs.append(("Crops", L.cite("ecocrop") + f" Checked: rain ({rain:.0f} mm/year, satellite rainfall)" if rain else L.cite("ecocrop")))
    srcs.append(("Crop scoring", "[S3orb rule] " + R["crops"]["scoring"]["note"] + " " + F()["crops"]["note"]))
    srcs.append(("Crop pH bands and seasons", "[to verify] " + R["crops"]["ph_from_shc"]["note"] + " " + R["crops"]["season"]["note"]))

    # --- warnings
    W = F()["warnings"]
    warns = []
    for oid, key in (("standing_water", "standing"), ("white_crust", "crust"), ("deep_cracks", "cracks")):
        if ans.get(key):
            o = next(x for x in R["feel"]["observations"] if x["id"] == oid)
            warns.append({"id": oid, **W[oid]})
            srcs.append((W[oid]["title"], L.cite(o["source"]) + (f" Note: {o['note']}" if o.get("note") else "")))

    # --- this week (3 actions)
    acts = [w["action"] for w in warns]
    if soak:
        acts.append(F()["soak"]["action"][soak["advice_id"]])
    acts.append(F()["water"]["check_action"])
    acts.append(F()["nutrients"]["shc_action"])
    if not soak:
        acts.append(F()["soak"]["test_action"])
    acts = list(dict.fromkeys(acts))[:3]

    if soak:
        srcs.append(("Quick test note", L.cite("fao_tm5") + " — " + next(a["text"] for a in R["soak"]["advice"] if a["id"] == "soak_quick_caveat")))
    srcs.append(("Place", L.cite("gaul2025") + f" Nearest satellite grid point {cell['lat']:.3f} N, {cell['lon']:.3f} E "
                 f"({cell['distance_km']:.1f} km away). " + F()["places"]["note"]))
    srcs.append(("Disclaimer", R["report"]["footer"]))

    return {"place": place, "cell": cell, "farm": farm,
            "soil": {"name": soil_name, "group": group, "from": soil_from, "line": soil_line, "soak": soak},
            "water": water, "nutrients": {"pills": pills, "n": n_tests, "area": area, "line": F()["nutrients"]["shc_line"]},
            "crops": {"best": best, "avoid": avoid, "season": season, "scored": scored},
            "warnings": warns, "actions": acts, "sources": srcs}


def report_items(rep: dict) -> list[dict]:
    """The report as text items (section, text, source) for the question tab's knowledge base."""
    it = []
    s = rep["soil"]
    it.append({"section": "Your soil", "text": f"{s['name']}. {s['line']}", "source": "your report"})
    it.append({"section": "Water", "text": rep["water"]["line1"] + " " + rep["water"]["line2"], "source": L.cite("mccoll2017")})
    if rep["crops"]["best"]:
        it.append({"section": "Best crops", "text": "Best crops this season: " + ", ".join(c["name"] for c in rep["crops"]["best"]) + ".", "source": L.cite("ecocrop")})
    for p in rep["nutrients"]["pills"]:
        it.append({"section": "Nutrients", "text": f"{p['name']} is {p['level'] if p['level'] != 'fine' else 'usually fine'} low in area soil tests.", "source": L.cite("shc_data")})
    for w in rep["warnings"]:
        it.append({"section": "Watch out", "text": f"{w['title']}: {w['text']}", "source": "your report"})
    return it


# ---------------------------------------------------------------- questions: plain display text
def plain_answer(res: dict) -> str:
    """1-3 plain sentences for a retrieval answer (same facts as the matched entry)."""
    q = res.get("matched", "")
    plain = F()["qa_plain"].get(q)
    if plain:
        txt = plain
    else:
        m = re.match(r"What soil and rainfall does (.+) need\?", q)
        if m:
            cr = next(c for c in L.rules()["crops"]["list"] if c["name"] == m.group(1))
            tex = {"light": "light (sandy)", "medium": "medium (loamy)", "heavy": "heavy (clayey)"}
            soils = ", ".join(tex.get(t, t) for t in cr["tex_opt"] if t not in ("wide", "organic")) or "most"
            txt = (f"{cr['name']} grows best with {cr['rain_opt'][0]}-{cr['rain_opt'][1]} mm of rain a year "
                   f"(it can grow with {cr['rain_abs'][0]}-{cr['rain_abs'][1]} mm). "
                   f"Best soil pH is {cr['ph_opt'][0]}-{cr['ph_opt'][1]}. It likes {soils} soils.")
        else:
            txt = res["text"]
    txt = re.sub(r"FAO: (?=[a-z'])", "FAO notes that ", txt)          # keep the attribution when a quote starts mid-sentence
    txt = txt.replace("FAO: ", "").replace(" (the drying time, tau)", "")
    sents = re.split(r"(?<=[.!?])\s+", txt.strip())
    return " ".join(sents[:3])


# ---------------------------------------------------------------- one-page PDF with the same look
def pdf(rep: dict) -> bytes:
    from fpdf import FPDF

    def t(s: str) -> str:
        for a, b in {"–": "-", "—": "-", "’": "'", "≥": ">=", "→": "->", "✓": "", "✗": ""}.items():
            s = s.replace(a, b)
        return s.encode("latin-1", "replace").decode("latin-1")       # core fonts are Latin-1 (keeps ³)

    BROWN, GREEN, BLUE, CREAM, INK = (94, 60, 34), (47, 125, 50), (46, 120, 190), (251, 246, 234), (45, 35, 25)
    p = FPDF(format="A4", unit="mm")
    p.set_auto_page_break(False)
    p.add_page()
    W, M = 210, 12
    # ---- header banner: sky, title, drop + sprout, soil layers
    p.set_fill_color(*CREAM); p.rect(0, 0, W, 297, "F")
    p.set_fill_color(214, 233, 246); p.rect(0, 0, W, 32, "F")
    for i, col in enumerate([(120, 170, 70), (150, 105, 62), (120, 80, 46), (90, 60, 35)]):
        p.set_fill_color(*col); p.rect(0, 32 + i * 3, W, 3, "F")
    p.set_fill_color(*BLUE)                                           # teardrop: circle + triangle
    p.circle(186, 18, 4.2, "F"); p.polygon([(181.9, 17), (190.1, 17), (186, 9.5)], style="F")
    p.set_draw_color(*GREEN); p.set_line_width(0.8); p.line(197, 32, 197, 24); p.set_line_width(0.2)
    p.set_fill_color(*GREEN); p.ellipse(191.5, 22, 6, 3, "F"); p.ellipse(197.5, 20, 6, 3, "F")
    p.set_xy(M, 7); p.set_text_color(*BROWN); p.set_font("Helvetica", "B", 22); p.cell(0, 9, t("S³orb Soil Advisor"))
    p.set_xy(M, 17); p.set_font("Helvetica", "I", 10.5); p.set_text_color(*INK)
    p.cell(0, 5, t("Every soil has an absorption signature."))
    pl = rep["place"]
    p.set_xy(M, 23); p.set_font("Helvetica", "B", 10.5)
    p.cell(0, 5, t(f"{pl['name']}, {pl['region']}  -  {rep['crops']['season'].capitalize()} season"))

    def card(x, y, w, h, fill, title, title_col):
        p.set_fill_color(*fill); p.set_draw_color(225, 214, 190)
        p.rect(x, y, w, h, "DF", round_corners=True, corner_radius=4)
        p.set_xy(x + 5, y + 4); p.set_font("Helvetica", "B", 13); p.set_text_color(*title_col); p.cell(w - 10, 7, t(title))
        return y + 12.5

    def text(x, y, w, s, size=11, bold=False, col=INK):
        p.set_xy(x, y); p.set_font("Helvetica", "B" if bold else "", size); p.set_text_color(*col)
        p.multi_cell(w, size * 0.48, t(s), align="L"); return p.get_y() + 1.0

    def mark(x, y, ok=True):                                          # round check / cross badge
        p.set_fill_color(*(GREEN if ok else (160, 150, 140))); p.circle(x + 2.2, y + 2.4, 2.2, "F")
        p.set_font("ZapfDingbats", "", 7); p.set_text_color(255, 255, 255); p.set_xy(x, y + 0.6)
        p.cell(4.4, 3.6, "4" if ok else "8", align="C")

    y0, cw, gap = 47, 90, 5

    def n_lines(w, s, size=10.5):
        p.set_font("Helvetica", "", size)
        return len(p.multi_cell(w, size * 0.48, t(s), dry_run=True, output="LINES"))
    # ---- soil card + profile drawing
    s = rep["soil"]
    yy = card(M, y0, cw, 57, (244, 233, 215), "Your soil", BROWN)
    yy = text(M + 5, yy, cw - 10, s["name"], 12, True)
    yy = text(M + 5, yy, cw - 10, s["line"], 10.5)
    grp = s["group"] or "medium"
    base = {"light": (214, 178, 120), "medium": (150, 104, 62), "heavy": (95, 62, 40)}[grp]
    px, pw, py = M + 5, cw - 10, y0 + 31
    ph = y0 + 53 - py
    p.set_fill_color(110, 160, 70); p.rect(px, py, pw, 2.5, "F")
    p.set_fill_color(*base); p.rect(px, py + 2.5, pw, ph - 2.5, "F")
    if s["soak"]:                                                     # water front: lighter band with wavy edge
        depth = py + 2.5 + (ph - 2.5) * {"fast": 0.85, "medium": 0.55, "slow": 0.25}[s["soak"]["cat"]]
        pts = [(px, py + 2.5), (px + pw, py + 2.5)] + [(px + pw - k * pw / 12, depth + (1.2 if k % 2 else -1.2)) for k in range(13)]
        p.set_fill_color(110, 170, 225); p.polygon(pts, style="F")
    rng = np.random.default_rng(7)
    p.set_fill_color(*[max(0, c - 30) for c in base])
    for _ in range({"light": 80, "medium": 45, "heavy": 0}[grp]):
        p.circle(px + rng.uniform(1, pw - 1), py + 3.5 + rng.uniform(0, ph - 5), 0.55, "F")
    if grp == "heavy":
        p.set_draw_color(*[max(0, c - 35) for c in base]); p.set_line_width(0.35)
        for k in range(4):
            p.line(px + 1, py + 6 + k * 3.8, px + pw - 1, py + 6 + k * 3.8)
        p.set_line_width(0.2)
    if s["soak"]:
        p.set_font("Helvetica", "B", 7.5); p.set_text_color(255, 255, 255); p.set_xy(px + 2, py + 3.2)
        p.cell(40, 3.5, t("water soaking in"))
    # ---- water card + gauge
    wtr = rep["water"]
    x2 = M + cw + gap
    yy = card(x2, y0, cw, 57, (225, 238, 250), "Water", BLUE)
    yy = text(x2 + 5, yy, cw - 10, wtr["line1"], 11.5, True, BLUE)
    yy = text(x2 + 5, yy, cw - 10, wtr["line2"], 10.5)
    if wtr["days"] is not None:
        cx, cy, r = x2 + cw / 2, y0 + 47, 11
        p.set_line_width(3.2); p.set_draw_color(200, 215, 230); p.arc(cx - r, cy - r, 2 * r, 180, 360)
        p.set_draw_color(*BLUE); p.arc(cx - r, cy - r, 2 * r, 180, 180 + 180 * min(wtr["tau"] / 10.0, 1.0))
        p.set_line_width(0.2)
        p.set_xy(cx - 15, cy - 6.5); p.set_font("Helvetica", "B", 13); p.set_text_color(*BLUE); p.cell(30, 6, t(f"{wtr['days']} days"), align="C")
        p.set_xy(cx - 25, cy + 2); p.set_font("Helvetica", "", 7.5); p.set_text_color(*INK); p.cell(50, 3, t("soil stays moist (scale 0-10 days)"), align="C")
    # ---- crops
    y1 = y0 + 57 + gap
    cr = rep["crops"]
    n_rows = max(len(cr["best"]), 1) + len(cr["avoid"])
    h = 14 + 6.1 * n_rows
    yy = card(M, y1, W - 2 * M, h, (232, 244, 226), f"Best crops this {cr['season']} season", GREEN)
    for c in cr["best"]:
        mark(M + 5, yy); text(M + 11, yy + 0.3, 170, f"{c['name']}  -  {c['why']}", 11); yy += 6.1
    if not cr["best"]:
        text(M + 5, yy, 170, "No crop matched for this season.", 11); yy += 6.1
    for c in cr["avoid"]:
        mark(M + 5, yy, False); text(M + 11, yy + 0.3, 170, f"Avoid {c['name']}  -  {c['why']}", 11, False, (110, 100, 90)); yy += 6.1
    y2 = y1 + h + gap
    # ---- nutrients
    nu = rep["nutrients"]
    yy = card(M, y2, W - 2 * M, 29, (255, 250, 238), "Nutrients to watch in your area", BROWN)
    xx = M + 5
    col = {"often": (200, 70, 50), "sometimes": (215, 145, 30), "fine": (60, 145, 70)}
    word = {"often": "often low", "sometimes": "sometimes low", "fine": "usually fine"}
    for pi in nu["pills"]:
        label = t(f"{pi['name']}: {word[pi['level']]}")
        p.set_font("Helvetica", "B", 10); wl = p.get_string_width(label) + 9
        p.set_fill_color(*col[pi["level"]]); p.rect(xx, yy, wl, 7, "F", round_corners=True, corner_radius=3.5)
        p.set_xy(xx, yy); p.set_text_color(255, 255, 255); p.cell(wl, 7, label, align="C"); xx += wl + 3.5
    text(M + 5, yy + 8.5, 180, nu["line"] + (f"  (area soil tests: {nu['area']})" if nu["area"] else ""), 10)
    y3 = y2 + 29 + gap
    # ---- warnings
    if rep["warnings"]:
        h = 13 + sum(n_lines(W - 2 * M - 10, f"{w_['title']}: {w_['text']}") * 5.04 + 1.5 for w_ in rep["warnings"])
        yy = card(M, y3, W - 2 * M, h, (253, 236, 220), "Watch out", (175, 80, 30))
        for w_ in rep["warnings"]:
            yy = text(M + 5, yy, W - 2 * M - 10, f"{w_['title']}: {w_['text']}", 10.5) + 0.5
        y3 += h + gap
    # ---- this week
    h = 13 + 6.6 * len(rep["actions"])
    yy = card(M, y3, W - 2 * M, h, (240, 247, 236), "What to do this week", GREEN)
    for a in rep["actions"]:
        p.set_draw_color(*GREEN); p.set_line_width(0.5); p.rect(M + 5, yy + 0.6, 4, 4, round_corners=True, corner_radius=0.8)
        p.set_line_width(0.2); text(M + 12, yy + 0.2, 170, a, 11); yy += 6.6
    # ---- footer
    p.set_draw_color(225, 214, 190); p.line(M, 284, W - M, 284)
    p.set_xy(M, 286); p.set_font("Helvetica", "I", 9); p.set_text_color(110, 90, 70)
    p.cell(W - 2 * M, 5, t(L.rules()["report"]["footer"] + "  Sources: 'Sources and notes' in the app."), align="C")
    return bytes(p.output())
