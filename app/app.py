"""S³orb Soil Advisor: farmer-friendly interface (offline, India only, no generative model, no external API).

Run from the project root:
    .venv-track3\\Scripts\\streamlit.exe run app/app.py
The previous, all-in-tabs version is kept as app/app_full.py. All facts and rules live in logic.py / rules.yaml;
farmer.py turns them into plain-language cards; art.py holds the original SVG drawings.
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import art  # noqa: E402
import farmer as Fm  # noqa: E402
import logic as L  # noqa: E402

st.set_page_config(page_title="S³orb Soil Advisor", page_icon="🌱", layout="wide", initial_sidebar_state="auto")
SS = st.session_state
R = L.rules()
PAGES = ["🌱  My Soil Report", "💬  Ask a question", "🔬  How S³orb works"]


def H(s: str):
    """Render one block of HTML (flattened, so markdown never sees blank lines or indentation)."""
    st.markdown(re.sub(r"\n\s*", "", s), unsafe_allow_html=True)


# =============================================================== style: "earth after rain"
H("""<style>
:root{--soil9:#3b2414;--soil7:#5e3c22;--soil5:#8a5a33;--leaf:#2f7d32;--leafl:#6aaa4b;--sky:#2e78be;--skyl:#dcecf8;
--wheat:#f3e6c8;--cream:#fbf6ea;--ink:#2d2319;--red:#c8462f;--amber:#d38b12;--shadow:0 6px 22px rgba(59,36,20,.10);}
.block-container{padding-top:1.2rem;max-width:1120px;}
[data-testid="stAppDeployButton"],.stAppDeployButton,[data-testid="stMainMenu"]{display:none!important;}
header[data-testid="stHeader"]{background:transparent;}
h1,h2,h3{color:var(--soil9);letter-spacing:-.01em;}
p,li,label{font-size:1.05rem;}
/* ---- sidebar */
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#6a4426 0%,#4a2e19 45%,#3b2414 100%);}
section[data-testid="stSidebar"] *{color:#fbf6ea;}
.brand{display:flex;align-items:center;gap:.7rem;margin:.2rem 0 1.4rem 0;}
.brand b{font-size:1.7rem;line-height:1.05;display:block;font-weight:800;}
.brand span{font-size:.95rem;opacity:.85;letter-spacing:.04em;}
section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.stRadio),section[data-testid="stSidebar"] .stRadio,section[data-testid="stSidebar"] .stRadio>div,section[data-testid="stSidebar"] div[role="radiogroup"]{width:100%!important;}
section[data-testid="stSidebar"] div[role="radiogroup"]{gap:.5rem;display:flex;flex-direction:column;}
section[data-testid="stSidebar"] div[role="radiogroup"] label{background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.10);
 border-radius:16px;padding:.85rem 1rem;width:100%;transition:all .2s;}
section[data-testid="stSidebar"] div[role="radiogroup"] label p{font-size:1.12rem;font-weight:600;}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]{box-sizing:border-box;margin:0;width:100%!important;max-width:none!important;}
section[data-testid="stSidebar"] div[role="radiogroup"]{align-items:stretch!important;}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]>div>div:first-child{display:none;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover{background:rgba(255,255,255,.12);}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"]{background:linear-gradient(90deg,#2f7d32,#4c9a3a);
 border-color:#8fd07a;box-shadow:0 0 0 3px rgba(143,208,122,.25),0 6px 16px rgba(0,0,0,.25);}
section[data-testid="stSidebar"] .stButton button{background:rgba(251,246,234,.12);border:1px dashed rgba(251,246,234,.5);}
section[data-testid="stSidebar"] .stButton button:hover{background:rgba(251,246,234,.22);border-color:#fbf6ea;}
.side-note{font-size:.8rem;opacity:.78;line-height:1.4;margin-top:1.2rem;border-top:1px solid rgba(255,255,255,.15);padding-top:.8rem;}
/* ---- hero */
.hero{display:flex;flex-wrap:wrap;align-items:center;gap:1.2rem;background:linear-gradient(135deg,#e5f1fa 0%,#f6efe0 60%,#efe2c6 100%);
 border-radius:26px;padding:1.4rem 1.6rem;box-shadow:var(--shadow);margin-bottom:1.2rem;overflow:hidden;}
.hero-text{flex:1 1 300px;}
.hero-text h1{font-size:2.6rem;margin:0;padding:0;color:var(--soil9);}
.hero-text p{font-size:1.25rem;color:var(--soil5);font-style:italic;margin:.3rem 0 0 0;}
.hero-art{flex:1 1 300px;max-width:440px;width:100%;}
.hero-drop{animation:drip 3.2s ease-in infinite;}
.hero-ripple{transform-origin:220px 122px;animation:ripple 3.2s ease-out infinite;opacity:0;}
.hero-wet{animation:wet 3.2s ease-in-out infinite;}
@keyframes drip{0%{transform:translateY(-20px);opacity:0}15%{opacity:1}55%{transform:translateY(62px);opacity:1}62%{transform:translateY(70px);opacity:0}100%{opacity:0}}
@keyframes ripple{0%,55%{transform:scale(.2);opacity:0}62%{opacity:.9}100%{transform:scale(2.2);opacity:0}}
@keyframes wet{0%,55%{opacity:.25}80%{opacity:.9}100%{opacity:.4}}
/* ---- stepper */
.stepper{display:flex;align-items:center;gap:.4rem;margin:.2rem 0 1.2rem 0;flex-wrap:wrap;}
.stp{display:flex;align-items:center;gap:.5rem;padding:.55rem 1rem;border-radius:999px;background:#efe6d3;color:#8b7a66;font-weight:700;font-size:1.02rem;}
.stp.on{background:var(--leaf);color:#fff;box-shadow:0 4px 12px rgba(47,125,50,.3);}
.stp.done{background:#d7ecd0;color:#245f27;}
.stp-line{flex:0 0 28px;height:4px;border-radius:2px;background:#e2d5bb;}
.stp-line.on{background:var(--leafl);}
/* ---- section titles */
.sec{display:flex;align-items:center;gap:.7rem;margin:1.4rem 0 .6rem 0;}
.sec .n{width:38px;height:38px;border-radius:50%;background:var(--soil7);color:#fff;display:flex;align-items:center;justify-content:center;font-weight:800;font-size:1.15rem;}
.sec h2{margin:0;padding:0;font-size:1.55rem;}
.sec small{color:#8b7a66;font-size:1rem;font-weight:500;}
.q{font-size:1.15rem;font-weight:700;color:var(--soil7);margin:.9rem 0 .35rem 0;display:flex;align-items:center;gap:.5rem;}
/* ---- choice cards (a transparent button sits on top of each drawn card) */
div[class*="st-key-cc_"]{position:relative;}
div[class*="st-key-cc_"] div[data-testid="stElementContainer"]:has(.stButton){position:absolute;inset:0;z-index:3;margin:0;}
div[class*="st-key-cc_"] .stButton,div[class*="st-key-cc_"] .stButton button{width:100%;height:100%;}
div[class*="st-key-cc_"] .stButton button{opacity:0;cursor:pointer;}
.cc{background:#fffdf7;border:2px solid #eadfc8;border-radius:18px;padding:.7rem .5rem .6rem;text-align:center;transition:all .18s;
 box-shadow:0 2px 8px rgba(59,36,20,.06);min-height:100%;}
.cc .lab{font-weight:700;font-size:1.02rem;color:var(--ink);margin-top:.25rem;line-height:1.2;}
.cc .sub{font-size:.85rem;color:#8b7a66;margin-top:.1rem;}
.cc .big{font-size:2.1rem;line-height:1.1;}
div[class*="st-key-cc_"]:hover .cc{transform:translateY(-3px);border-color:var(--leafl);box-shadow:var(--shadow);}
.cc.sel{border-color:var(--leaf);background:linear-gradient(180deg,#f1f9ec,#e3f2da);box-shadow:0 0 0 3px rgba(106,170,75,.25),var(--shadow);}
.cc.sel .lab{color:#1f5f22;}
.cc.place{padding:0 0 .6rem 0;overflow:hidden;}
.cc.place .lab{margin-top:.45rem;font-size:1.08rem;}
.cc.yn{display:flex;align-items:center;justify-content:center;padding:.55rem .4rem;font-size:1.02rem;font-weight:700;}
.ynrow{display:flex;align-items:center;gap:.6rem;font-size:1.08rem;font-weight:600;color:var(--ink);min-height:52px;}
/* ---- get report button with water ripple */
.st-key-get_report button{background:linear-gradient(135deg,#2e78be,#2f7d32);color:#fff;border:none;border-radius:999px;
 padding:.95rem 2.6rem;font-size:1.25rem;font-weight:800;position:relative;overflow:hidden;box-shadow:0 8px 22px rgba(46,120,190,.35);}
.st-key-get_report button p{font-size:1.25rem;font-weight:800;}
.st-key-get_report button:hover{color:#fff;filter:brightness(1.06);}
.st-key-get_report button::after{content:"";position:absolute;left:50%;top:50%;width:14px;height:14px;border-radius:50%;
 background:rgba(255,255,255,.45);transform:translate(-50%,-50%) scale(0);animation:btnripple 2.8s ease-out infinite;}
@keyframes btnripple{0%{transform:translate(-50%,-50%) scale(0);opacity:.8}70%{transform:translate(-50%,-50%) scale(26);opacity:0}100%{opacity:0}}
/* ---- report */
@keyframes fadeUp{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:none}}
.rep-head{background:linear-gradient(90deg,#5e3c22,#8a5a33);color:#fbf6ea;border-radius:22px;padding:1.1rem 1.4rem;margin:1.2rem 0 1rem 0;
 animation:fadeUp .6s ease both;box-shadow:var(--shadow);}
.rep-head h2{color:#fff;margin:0;padding:0;font-size:1.7rem;}
.rep-head p{margin:.2rem 0 0 0;opacity:.9;font-size:1.05rem;}
.rgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1rem;}
.rc{border-radius:22px;padding:1.1rem 1.3rem;box-shadow:var(--shadow);animation:fadeUp .7s cubic-bezier(.2,.7,.2,1) both;margin-bottom:1rem;}
.rgrid .rc{margin-bottom:0;}
.rc h3{display:flex;align-items:center;gap:.5rem;font-size:1.3rem;margin:0 0 .5rem 0;padding:0;}
.rc .big{font-size:1.65rem;font-weight:800;line-height:1.2;}
.rc .line{font-size:1.12rem;margin:.25rem 0;}
.rc.soil{background:linear-gradient(180deg,#f7ecda,#efdfc4);} .rc.soil h3,.rc.soil .big{color:var(--soil7);}
.rc.water{background:linear-gradient(180deg,#e9f3fb,#d9eaf7);} .rc.water h3,.rc.water .big{color:#1f5f9c;}
.rc.crops{background:linear-gradient(180deg,#eef7e8,#e1f0d8);} .rc.crops h3{color:#245f27;}
.rc.nut{background:#fffaf0;border:1px solid #efe1c2;} .rc.nut h3{color:var(--soil7);}
.rc.warn{background:linear-gradient(180deg,#fdeee2,#fbe1cf);border:1px solid #f2c29d;} .rc.warn h3{color:#a8461a;}
.rc.week{background:#f4faef;border:1px solid #d5e9c9;} .rc.week h3{color:#245f27;}
.water-row{display:flex;align-items:center;gap:1rem;flex-wrap:wrap;}
.water-row .txt{flex:1 1 160px;}
.crop-row{display:flex;flex-wrap:wrap;gap:.7rem;margin-top:.3rem;}
.crop{flex:1 1 150px;max-width:220px;background:#fff;border-radius:16px;padding:.7rem .8rem;box-shadow:0 3px 10px rgba(47,125,50,.12);position:relative;}
.crop .em{font-size:1.9rem;}
.crop .nm{font-weight:800;font-size:1.1rem;color:var(--ink);}
.crop .why{font-size:.92rem;color:#5c6b55;line-height:1.25;margin-top:.15rem;}
.crop .bd{position:absolute;top:.6rem;right:.6rem;background:var(--leaf);color:#fff;border-radius:999px;padding:.1rem .5rem;font-size:.8rem;font-weight:800;}
.crop .bd.can{background:#8dbb6e;}
.crop.avoid{background:#f1ede6;box-shadow:none;border:1px dashed #cbbfae;} .crop.avoid .nm{color:#7b6f62;} .crop.avoid .bd{background:#9c8f80;}
.pills{display:flex;flex-wrap:wrap;gap:.5rem;margin:.3rem 0 .6rem 0;}
.pill{border-radius:999px;padding:.45rem 1rem;font-weight:800;color:#fff;font-size:1.02rem;}
.pill.often{background:var(--red);} .pill.sometimes{background:var(--amber);} .pill.fine{background:#3f9147;}
.wl{display:flex;gap:.6rem;align-items:flex-start;margin:.35rem 0;font-size:1.08rem;}
.wl b{color:#8a3a12;}
.chk{display:flex;gap:.7rem;align-items:center;margin:.45rem 0;font-size:1.12rem;}
.chk i{flex:0 0 24px;height:24px;border-radius:7px;border:2.5px solid var(--leaf);background:#fff;display:inline-block;}
.muted{color:#8b7a66;font-size:.95rem;}
.tag{display:inline-block;border-radius:6px;padding:0 .4rem;font-size:.78rem;font-weight:700;margin-left:.3rem;}
.tag.tv{background:#fff1c7;color:#7a5600;} .tag.sr{background:#e4efe0;color:#2b5e2c;}
.srcs li{font-size:.93rem;margin:.35rem 0;color:#4a3c2e;}
.stDownloadButton button{background:var(--soil7);color:#fff;border-radius:999px;padding:.75rem 1.8rem;border:none;font-weight:700;}
.stDownloadButton button p{font-size:1.1rem;}
.stDownloadButton button:hover{background:var(--soil9);color:#fff;}
div[data-testid="stExpander"]{background:#fffdf7;border-radius:18px;border:1px solid #eadfc8;box-shadow:0 2px 10px rgba(59,36,20,.06);}
div[data-testid="stExpander"] summary p{font-size:1.08rem;font-weight:700;}
/* ---- chat */
.chat{display:flex;flex-direction:column;gap:.9rem;margin:1rem 0 5rem 0;}
.b-me{align-self:flex-end;max-width:78%;background:linear-gradient(135deg,#2f7d32,#4c9a3a);color:#fff;padding:.8rem 1.1rem;
 border-radius:20px 20px 6px 20px;font-size:1.1rem;box-shadow:var(--shadow);animation:fadeUp .4s ease both;}
.b-bot{display:flex;gap:.6rem;align-items:flex-end;max-width:85%;animation:fadeUp .5s ease both;}
.b-bot>svg{flex:0 0 38px;}
.b-bot .bub{background:#fff;border:1px solid #eadfc8;padding:.85rem 1.1rem;border-radius:20px 20px 20px 6px;font-size:1.1rem;box-shadow:var(--shadow);}
.b-bot .bub.no{background:#fff7e6;border-color:#f0d49a;}
.b-bot details{margin-top:.45rem;font-size:.85rem;color:#7b6f62;}
.b-bot summary{cursor:pointer;font-weight:700;}
div[class*="st-key-chip_"] button{border-radius:999px;background:#fff;border:1.5px solid #cfe3c4;color:#245f27;font-weight:600;padding:.4rem 1rem;}
div[class*="st-key-chip_"] button:hover{background:#eef7e8;border-color:var(--leaf);color:#1f5f22;}
/* ---- science page */
.sci-head{background:linear-gradient(120deg,#0f3a20,#1f5a32 60%,#2f7d32);color:#e8f3df;border-radius:24px;padding:1.5rem 1.6rem 1.2rem;
 box-shadow:var(--shadow);margin-bottom:1.2rem;}
.sci-head h1{color:#fff;margin:0;padding:0;font-size:2.2rem;}
.sci-head p{opacity:.9;margin:.3rem 0 1rem 0;font-size:1.1rem;}
.ex-drop{animation:exdrop 4s ease-in infinite;}
.ex-front{animation:exfront 4s ease-out infinite;}
.ex-curve{stroke-dasharray:260;animation:excurve 4s ease-in-out infinite;}
.ex-sat{animation:exsat 4s ease-in-out infinite;}
.ex-beam{animation:exbeam 4s ease-in-out infinite;}
.ex-tick{opacity:0;animation:extick 4s ease infinite;} .ex-tick.t2{animation-delay:.3s;} .ex-tick.t3{animation-delay:.6s;}
@keyframes exdrop{0%{transform:translateY(0);opacity:1}35%{transform:translateY(40px);opacity:1}45%,100%{transform:translateY(44px);opacity:0}}
@keyframes exfront{0%,35%{height:0}80%,100%{height:56px}}
@keyframes excurve{0%{stroke-dashoffset:260}60%,100%{stroke-dashoffset:0}}
@keyframes exsat{0%{transform:translateX(-30px)}50%{transform:translateX(30px)}100%{transform:translateX(-30px)}}
@keyframes exbeam{0%,100%{opacity:.1}50%{opacity:.45}}
@keyframes extick{0%,40%{opacity:0}60%,100%{opacity:1}}
.mbox{background:#fff;border-radius:16px;padding:.8rem 1rem;border:1px solid #eadfc8;}
.mbox b{font-size:1.5rem;color:var(--soil9);display:block;}
.ctab{width:100%;border-collapse:separate;border-spacing:0 6px;font-size:1rem;}
.ctab th{text-align:left;color:#8b7a66;font-weight:700;padding:.3rem .6rem;}
.ctab td{background:#fff;padding:.55rem .6rem;}
.ctab td:first-child{border-radius:12px 0 0 12px;font-weight:700;} .ctab td:last-child{border-radius:0 12px 12px 0;}
@media (max-width:640px){
 .hero-text h1{font-size:2rem;} .hero{padding:1rem;} .rc .big{font-size:1.4rem;} .sec h2{font-size:1.3rem;}
 .stp{padding:.45rem .7rem;font-size:.92rem;} .stp-line{flex-basis:12px;} .b-me,.b-bot{max-width:95%;}
 .crop{max-width:none;flex:1 1 calc(50% - .4rem);min-width:0;padding:.6rem;}
 .crop .bd{position:static;display:inline-block;margin-bottom:.2rem;}
 .crop .em{font-size:1.6rem;}
 div[data-testid="stHorizontalBlock"]>div[data-testid="stLayoutWrapper"]:has(>div[class*="st-key-cc_"]){width:calc(50% - 9px)!important;flex:0 0 calc(50% - 9px)!important;min-width:0!important;}
 div[class*="st-key-cc_"]{width:100%!important;}
 div[data-testid="stHorizontalBlock"]>div[data-testid="stLayoutWrapper"]:has(.ynrow){width:100%!important;flex:0 0 100%!important;}
}
</style>""")


# =============================================================== state
PLACES = Fm.places()
SS.setdefault("place_i", 0)
SS.setdefault("custom_place", None)
SS.setdefault("ans", {"feel": None, "standing": None, "crust": None, "cracks": None, "season": "kharif", "speed": None})
SS.setdefault("show_report", False)
SS.setdefault("chat", [])
SS.setdefault("page", PAGES[0])
SS.setdefault("minutes", None)


def pick(field: str, value):
    SS["ans"] = {**SS["ans"], field: value}


def pick_place(i: int):
    SS["place_i"], SS["custom_place"] = i, None


def demo_farm():
    SS["page"] = PAGES[0]
    SS["place_i"], SS["custom_place"] = 0, None
    SS["ans"] = {"feel": "sticky", "standing": False, "crust": False, "cracks": False, "season": "kharif", "speed": "slow"}
    SS["minutes"] = None
    SS["show_report"] = True


def place() -> dict:
    return SS["custom_place"] if SS["custom_place"] else PLACES[SS["place_i"]]


def current_report() -> dict:
    return Fm.build(place(), {**SS["ans"], "minutes": SS.get("minutes")})


# =============================================================== sidebar
with st.sidebar:
    H(f'<div class="brand">{art.logo(52)}<div><b>S³orb</b><span>Soil Advisor</span></div></div>')
    st.radio("Go to", PAGES, key="page", label_visibility="collapsed")
    st.button("🚜  Demo farm", on_click=demo_farm, width="stretch")
    H(f'<div class="side-note">{R["report"]["footer"]}<br><br>Works offline · India only</div>')


def choice(group: str, value, label: str, icon_html: str, selected: bool, on_click, args, width=128, sub: str = "", cls: str = ""):
    with st.container(key=f"cc_{group}_{value}", width=width):
        H(f'<div class="cc {cls} {"sel" if selected else ""}">{icon_html}<div class="lab">{label}</div>'
          f'{f"<div class=sub>{sub}</div>" if sub else ""}</div>')
        st.button(label, key=f"b_{group}_{value}", on_click=on_click, args=args)


def stepper(s1: bool, s2: bool, s3: bool):
    """Farm -> Soil -> Report: finished steps are light green, the current step is bright green."""
    c1 = "done" if (s2 or s3) else "on"
    c2 = "done" if s3 else ("on" if s2 else "")
    c3 = "on" if s3 else ""
    H(f'<div class="stepper"><div class="stp {c1}">📍 Farm</div><div class="stp-line on"></div>'
      f'<div class="stp {c2}">🟤 Soil</div><div class="stp-line {"on" if (s2 or s3) else ""}"></div>'
      f'<div class="stp {c3}">📄 Report</div></div>')


def tagify(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"\[(S3orb rule[^\]]*)\]", r'<span class="tag sr">\1</span>', s)
    s = re.sub(r"\[(to verify[^\]]*)\]", r'<span class="tag tv">\1</span>', s)
    return s.replace("S3orb rule", "S³orb rule")


# =============================================================== page 1: My Soil Report
def page_report():
    H(f'<div class="hero"><div class="hero-text"><h1>S³orb Soil Advisor</h1><p>Every soil has an absorption signature.</p>'
      f'<p style="font-style:normal;color:#5e3c22;font-size:1.05rem;margin-top:.8rem">Answer a few easy questions. Get a simple plan for water, crops and soil care.</p>'
      f'</div>{art.hero()}</div>')
    a = SS["ans"]
    soil_given = any(a.get(k) is not None for k in ("feel", "standing", "crust", "cracks", "speed")) or bool(SS.get("minutes"))
    stepper(True, soil_given or SS["show_report"], SS["show_report"])

    # ---- step 1
    H('<div class="sec"><div class="n">1</div><h2>Where is your farm?</h2></div>')
    with st.container(horizontal=True, gap="small"):
        for i, p in enumerate(PLACES):
            choice("place", i, p["name"], art.place_swatch(p["hint"]), SS["place_i"] == i and not SS["custom_place"],
                   pick_place, (i,), width=172, sub=f'{p["region"]} · {p["hint"]} soil', cls="place")
    with st.expander("Choose on map ▸", expanded=False):
        c = L.cells()
        sub = c[(c.n_kept >= 3) & c.tau_median.notna()].iloc[::2][["lat", "lon", "tau_median"]].copy()
        sub["days moist"] = sub.tau_median.round(1)
        sel = alt.selection_point(name="pick", fields=["lat", "lon"], on="click", nearest=True)
        ch = (alt.Chart(sub).mark_circle(size=12).encode(
            x=alt.X("lon:Q", scale=alt.Scale(domain=[68, 98]), title=None, axis=None),
            y=alt.Y("lat:Q", scale=alt.Scale(domain=[6, 37.5]), title=None, axis=None),
            color=alt.Color("days moist:Q", scale=alt.Scale(scheme="blues", domain=[1, 10]), title="Days soil stays moist"),
            tooltip=[alt.Tooltip("days moist:Q", title="Days soil stays moist")]).add_params(sel).properties(height=460))
        pl = place()
        ch = ch + alt.Chart(pd.DataFrame({"lat": [pl["lat"]], "lon": [pl["lon"]]})).mark_point(
            shape="triangle", size=260, color="#c8462f", filled=True).encode(x="lon:Q", y="lat:Q")
        ev = st.altair_chart(ch, width="stretch", on_select="rerun", key="map1")
        pts = ev.get("selection", {}).get("pick", []) if ev else []
        if pts and pts[0].get("lat") is not None:
            la, lo = pts[0]["lat"], pts[0]["lon"]
            if not SS["custom_place"] or (SS["custom_place"]["lat"], SS["custom_place"]["lon"]) != (la, lo):
                cell = L.nearest_cell(la, lo)
                reg = ", ".join(x for x in [cell.get("gaul_district"), cell.get("gaul_state")] if isinstance(x, str)) or "India"
                SS["custom_place"] = {"name": "Your spot on the map", "region": reg, "lat": la, "lon": lo}
                st.rerun()
        st.caption("Each dot is a place with satellite data. Click a dot to choose it.")
    pl = place()
    H(f'<p class="muted">📍 Chosen: <b>{html.escape(pl["name"])}</b>, {html.escape(pl["region"])}</p>')

    # ---- step 2
    H('<div class="sec"><div class="n">2</div><h2>Tell us about your soil <small>(optional)</small></h2></div>')
    H('<div class="q">✋ How does wet soil feel when you rub it?</div>')
    with st.container(horizontal=True, gap="small"):
        for v, lab in [("sticky", "Sticky"), ("smooth", "Smooth"), ("gritty", "Gritty"), ("unsure", "Not sure")]:
            choice("feel", v, lab, art.feel_icon(v), (a["feel"] or "unsure") == v, pick, ("feel", v), width=128)
    H('<div class="q">💧 How fast does water soak in? <small class="muted">(tin-can test, 2nd fill)</small></div>')
    with st.container(horizontal=True, gap="small"):
        for v, lab, s in [("fast", "Fast", "under 10 min"), ("medium", "Medium", "10–60 min"), ("slow", "Slow", "over 1 hour"), ("none", "Not tested", "")]:
            choice("speed", v, lab, art.drop_icon(v), (a["speed"] or "none") == v,
                   pick, ("speed", None if v == "none" else v), width=128, sub=s)
    with st.container(width=420):
        st.number_input("⏱️ Minutes (optional): how long the 2nd fill of 25 mm took", min_value=0.5, max_value=1440.0,
                        step=1.0, key="minutes", placeholder="e.g. 20")
    H('<div class="q">👀 What do you see in your field?</div>')
    for fld, icon, text in [("standing", "standing", "Water stands for over a day after rain"),
                            ("crust", "crust", "White crust on the soil"),
                            ("cracks", "cracks", "Deep cracks when dry")]:
        with st.container(horizontal=True, gap="small", vertical_alignment="center"):
            with st.container(width=380):
                H(f'<div class="ynrow">{art.obs_icon(icon)}<span>{text}</span></div>')
            for v, lab in [(True, "Yes"), (False, "No")]:
                choice(fld, "yes" if v else "no", lab, "", a[fld] is v, pick, (fld, v), width=92, cls="yn")
    H('<div class="q">📅 Which season are you planning for?</div>')
    with st.container(horizontal=True, gap="small"):
        for v, lab, em in [("kharif", "Kharif", "🌧️"), ("rabi", "Rabi", "❄️"), ("zaid", "Zaid", "☀️")]:
            choice("season", v, lab, f'<div class="big">{em}</div>', a["season"] == v, pick, ("season", v), width=128,
                   sub={"kharif": "monsoon", "rabi": "winter", "zaid": "summer"}[v])

    # ---- step 3
    H('<div class="sec"><div class="n">3</div><h2>Your report</h2></div>')
    st.button("💧  Get my report", key="get_report", on_click=lambda: SS.update(show_report=True))
    if SS["show_report"]:
        render_report(current_report())


def render_report(rep: dict):
    pl, s, w, cr, nu = rep["place"], rep["soil"], rep["water"], rep["crops"], rep["nutrients"]
    H(f'<div class="rep-head"><h2>📄 Soil report · {html.escape(pl["name"])}</h2>'
      f'<p>{html.escape(pl["region"])} · {cr["season"].capitalize()} season</p></div>')
    src_note = f'<div class="muted">From {s["from"]}</div>' if s["from"] else ""
    H(f'<div class="rgrid">'
      f'<div class="rc soil" style="animation-delay:.05s"><h3>🟤 Your soil</h3><div class="big">{html.escape(s["name"])}</div>'
      f'<div class="line">{html.escape(s["line"])}</div>{src_note}{art.soil_profile(s["group"], s["soak"]["cat"] if s["soak"] else None)}'
      f'<div class="muted" style="font-size:.8rem">Picture, not to scale.</div></div>'
      f'<div class="rc water" style="animation-delay:.15s"><h3>💧 Water</h3><div class="water-row">{art.gauge(w.get("tau"), w["days"])}'
      f'<div class="txt"><div class="big" style="font-size:1.3rem">{html.escape(w["line1"])}</div>'
      f'<div class="line">→ {html.escape(w["line2"])}</div></div></div></div></div>')
    cards = "".join(
        f'<div class="crop"><span class="bd {"" if c["fit"] == "well suited" else "can"}">✓ {"Good fit" if c["fit"] == "well suited" else "Can grow"}</span>'
        f'<div class="em">{art.CROP_EMOJI.get(c["name"], "🌱")}</div><div class="nm">{html.escape(c["name"])}</div>'
        f'<div class="why">{html.escape(c["why"])}</div></div>' for c in cr["best"]) or '<div class="line">No crop matched for this season.</div>'
    avoid = "".join(
        f'<div class="crop avoid"><span class="bd">✗ Avoid</span><div class="em" style="filter:grayscale(1);opacity:.6">{art.CROP_EMOJI.get(c["name"], "🌱")}</div>'
        f'<div class="nm">{html.escape(c["name"])}</div><div class="why">{html.escape(c["why"])}</div></div>' for c in cr["avoid"])
    H(f'<div class="rc crops" style="animation-delay:.25s"><h3>🌾 Best crops this {cr["season"]} season</h3>'
      f'<div class="crop-row">{cards}{avoid}</div></div>')
    word = {"often": "often low", "sometimes": "sometimes low", "fine": "usually fine"}
    pills = "".join(f'<span class="pill {p["level"]}">{html.escape(p["name"])}: {word[p["level"]]}</span>' for p in nu["pills"])
    if nu["area"]:
        H(f'<div class="rc nut" style="animation-delay:.35s"><h3>🧪 Nutrients to watch in your area</h3><div class="pills">{pills}</div>'
          f'<div class="line">👉 {html.escape(nu["line"])}</div><div class="muted">From area soil tests in {html.escape(nu["area"])}, not your own field.</div></div>')
    if rep["warnings"]:
        items = "".join(f'<div class="wl">⚠️ <div><b>{html.escape(x["title"])}.</b> {html.escape(x["text"])}</div></div>' for x in rep["warnings"])
        H(f'<div class="rc warn" style="animation-delay:.45s"><h3>⚠️ Watch out</h3>{items}</div>')
    acts = "".join(f'<div class="chk"><i></i><span>{html.escape(x)}</span></div>' for x in rep["actions"])
    H(f'<div class="rc week" style="animation-delay:.55s"><h3>✅ What to do this week</h3>{acts}</div>')

    fname = "s3orb_report_" + re.sub(r"\W+", "_", pl["name"]).lower() + ".pdf"
    st.download_button("📄  Download my report (PDF)", Fm.pdf(rep), file_name=fname,
                       mime="application/pdf")
    with st.expander("Sources and notes ▸"):
        lis = "".join(f"<li><b>{html.escape(k)}:</b> {tagify(v)}</li>" for k, v in rep["sources"])
        H(f'<ul class="srcs">{lis}</ul><p class="muted">Tags: <span class="tag sr">S³orb rule</span> = a threshold or wording we chose; '
          f'<span class="tag tv">to verify</span> = source not yet checked. All rules: app/rules.yaml.</p>')


# =============================================================== page 2: Ask a question
@st.cache_resource(show_spinner="Getting the question helper ready…")
def retriever():
    return L.Retriever()


def ask(q: str):
    q = q.strip()
    if not q:
        return
    items = Fm.report_items(current_report()) if SS["show_report"] else None
    res = retriever().answer(q, L.kb_entries(items))
    SS["chat"].append({"q": q, "ok": res["ok"], "a": Fm.plain_answer(res) if res["ok"] else res["text"],
                       "src": res.get("source", "")})


def page_ask():
    H(f'<div class="hero" style="padding:1.1rem 1.4rem"><div class="hero-text"><h1 style="font-size:2.1rem">💬 Ask a question</h1>'
      f'<p>About water, soil and crops. Answers come only from S³orb\'s checked facts.</p></div></div>')
    ex = ["How do I do the water soak test?", "Water stands in my field after rain, what should I do?",
          "What does a white crust on my soil mean?", "How much urea should I apply?",
          "What rainfall does pearl millet need?", "My soil cracks deeply in summer, why?"]
    with st.container(horizontal=True, gap="small"):
        for i, q in enumerate(ex):
            st.button(q, key=f"chip_{i}", on_click=ask, args=(q,))
    bubbles = []
    for m in SS["chat"]:
        bubbles.append(f'<div class="b-me">{html.escape(m["q"])}</div>')
        src = f'<details><summary>Source</summary>{tagify(m["src"])}</details>' if m["ok"] else ""
        bubbles.append(f'<div class="b-bot">{art.sprout_avatar()}<div class="bub {"" if m["ok"] else "no"}">{html.escape(m["a"])}{src}</div></div>')
    if not bubbles:
        bubbles.append(f'<div class="b-bot">{art.sprout_avatar()}<div class="bub">Namaste! Ask me about watering, your soil or crops. '
                       f'Tap a question above or type your own below.</div></div>')
    H(f'<div class="chat">{"".join(bubbles)}</div>')
    q = st.chat_input("Type your question…")
    if q:
        ask(q)
        st.rerun()


# =============================================================== page 3: How S³orb works
def page_how():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#8b7a66", "axes.labelcolor": "#3b2414", "xtick.color": "#5e3c22", "ytick.color": "#5e3c22"})
    H(f'<div class="sci-head"><h1>🔬 How S³orb works</h1><p>Water entering soil leaves a signature. We read it in field curves and from space, '
      f'then turn it into advice.</p>{art.explainer()}</div>')
    rep = current_report()
    cell, farm = rep["cell"], rep["farm"]
    mc = L.model_card()

    with st.expander("🛰️  Satellite drying map and soil estimate", expanded=True):
        cols = st.columns(5)
        vals = [("Drying time τ", f"{farm['tau']:.1f} d" if farm["enough"] else "–"),
                ("Drydowns", f"{int(cell['n_kept']) if pd.notna(cell['n_kept']) else 0}"),
                ("SoilGrids sand", f"{cell['sand_pct']:.0f} %"), ("SoilGrids clay", f"{cell['clay_pct']:.0f} %"),
                ("Aridity index", f"{cell['aridity_index']:.2f}")]
        for c_, (k, v) in zip(cols, vals):
            c_.markdown(f'<div class="mbox">{k}<b>{v}</b></div>', unsafe_allow_html=True)
        if farm["enough"]:
            st.markdown(f"**Model estimate (LightGBM, climate + drydown features):** sand ≈ **{farm['est_sand']:.0f} %** "
                        f"(test MAE ± {farm['mae_sand']:.2f}), clay ≈ **{farm['est_clay']:.0f} %** (± {farm['mae_clay']:.2f}) percentage points. "
                        + ("This cell was in the training data (in-sample estimate)." if cell.get("estimate_in_training") else "This cell is in a held-out test block."))
        st.caption(f"Nearest SMAP cell {cell['lat']:.3f} N, {cell['lon']:.3f} E ({cell['distance_km']:.1f} km). τ = e-folding time of "
                   "θ(t) = θw + Δθ·exp(−t/τ), median over kept drydowns (McColl et al. 2017 rules). Target is SoilGrids texture, not lab texture.")
        st.image(str(L.ROOT / "figures/track3_tau_map_cv.png"), caption="Median τ per SMAP cell (training blocks)", width=560)

    with st.expander("💧  Soak test in detail: live Philip fit"):
        ex_all, exq = L.swig_examples()
        st.write("Real SWIG double-ring (1-D) curves, or type your own readings:")
        with st.container(horizontal=True, gap="small"):
            for r in exq.itertuples():
                if st.button(f"{r.example.capitalize()} · SWIG #{r.curve_id} ({r.texture})", key=f"sw_{r.curve_id}"):
                    d = ex_all[ex_all.example == r.example]
                    SS["detail_df"] = pd.DataFrame({"minutes": d.t_min.round(2), "depth soaked (mm)": (d.I_mm - d.I_mm.iloc[0]).round(1)})
                    SS["detail_ex"] = r.example
        df0 = SS.get("detail_df", pd.DataFrame({"minutes": [0, 5, 10, 20, 30, 45, 60], "depth soaked (mm)": [0, 12, 19, 28, 35, 44, 52]}))
        df = st.data_editor(df0, num_rows="dynamic", key=f"ed_{SS.get('detail_ex', 'none')}", height=240).dropna().sort_values("minutes")
        if len(df) >= 3 and df["depth soaked (mm)"].is_monotonic_increasing:
            t, I = df["minutes"].to_numpy(float), df["depth soaked (mm)"].to_numpy(float)
            last = (I[-1] - I[-2]) / (t[-1] - t[-2]) * 60 if t[-1] > t[-2] else np.nan
            fit = L.philip_fit(t, I)
            rc = L.rate_class(last)
            c1, c2 = st.columns([1, 1.3])
            with c1:
                st.markdown(f"**Last-interval rate:** {last:.0f} mm/h → FAO class **{rc['label']}** ({rc['range']}); FAO basic-rate band: **{rc['basic_like']}**.")
                if fit:
                    st.markdown(f"**Philip fit** I = S√t + K·t: **S = {fit['S']:.1f}** mm/h^½, **K = {fit['K']:.1f}** mm/h, R² = {fit['R2']:.3f}")
                st.caption("Fit with the research code (src/track1_swig/features.fit_curve, non-negative least squares). "
                           + R["soak"]["basic_rate_table"]["note"])
                for adv in L.soak_advice(last, False):
                    st.success(adv["text"])
            with c2:
                fig, ax = plt.subplots(figsize=(5.6, 3.3))
                ax.plot(t, I, "o", color="#5e3c22", label="readings")
                if fit:
                    tt = np.linspace(0, t.max(), 200)
                    ax.plot(tt, fit["S"] * np.sqrt(tt / 60) + fit["K"] * tt / 60, "-", color="#2e78be", lw=2.5, label="Philip fit")
                ax.set_xlabel("minutes"); ax.set_ylabel("water soaked in (mm)"); ax.legend(frameon=False); ax.grid(alpha=.25)
                fig.patch.set_alpha(0); st.pyplot(fig, clear_figure=True)
        else:
            st.warning("Enter at least 3 readings with depth increasing over time.")

    with st.expander("📈  SWIG curve explorer and key findings"):
        feats = pd.read_parquet(L.ROOT / "data/processed/swig_features_1D.parquet")
        pts = pd.read_parquet(L.ROOT / "data/processed/swig_points_clean.parquet")
        c1, c2 = st.columns(2)
        cls = c1.selectbox("Texture class (1-D double-ring curves, first 2 hours)", sorted(feats.texture_label.dropna().unique()))
        ids = feats[feats.texture_label == cls].sort_values("curve_id").curve_id.tolist()
        cid = c2.selectbox(f"Curve ({len(ids)} in this class)", ids)
        p = pts[(pts.curve_id == cid) & (pts.t_hour <= 2.0)].sort_values("t_hour")
        r = feats[feats.curve_id == cid].iloc[0]
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        ax.plot(p.t_hour * 60, p.I_cm * 10, "o", color="#5e3c22", label=f"SWIG curve #{cid}")
        tt = np.linspace(0, 2, 200)
        ax.plot(tt * 60, 10 * (r.fit_S * np.sqrt(tt) + 0.33 * r.fit_Ks * tt + r.fit_A * tt ** 1.5), "-", color="#2e78be", lw=2.5,
                label=f"fit: S={r.fit_S:.2f}, Ks={r.fit_Ks:.2f}, A={r.fit_A:.2f}, R²={r.fit_R2:.3f}")
        ax.set_xlabel("minutes"); ax.set_ylabel("I (mm)"); ax.legend(frameon=False, fontsize=9); ax.grid(alpha=.25)
        fig.patch.set_alpha(0)
        pc, _ = st.columns([3, 2]); pc.pyplot(fig, clear_figure=True)
        st.caption("Fit: I = S√t + 0.33·Ks·t + A·t^1.5 (SWIG ESSD Eq. 8; t in h, I in cm), non-negative least squares, research features file.")
        st.markdown("""**Key findings (results/track1_swig)**
- Texture signal is weak: best 1-D test macro-F1 0.143 vs baseline 0.035; 3-D at or below chance in CV.
- Shape beats rate in 1-D: test macro-F1 0.143 (shape) vs 0.069 (physics fit).
- Curves identify their source far better than their texture: location-block balanced accuracy 0.738 (1-D, chance 0.20).
- H1 within-block PERMANOVA: 1-D p = 0.126, 3-D p = 0.741 (threshold 0.025): not supported.
- Soil-property regression: every CV R² negative; best test R² 0.009.""")

    with st.expander("📊  Satellite result: τ adds to climate"):
        st.image(str(L.ROOT / "figures/track3_cv_vs_test.png"), caption="τ-only gain over climate, CV vs test")
        st.markdown(f"""**Primary result (results/track3_smap)**
- ΔR² = R²(climate + τ) − R²(climate). Test: sand +0.043, clay +0.118 (CV +0.026, +0.043).
- 95 % block-bootstrap CIs are **optimistic** (models not refitted); 17 of 22 test blocks had analysed cells.
- About zero in CV under the CHIRPS rain rule; holds under SMAP-side rule variants.
- Target: SoilGrids texture (a model-based map), not lab texture. Consistent with a small soil signal in drying speed.""")

    with st.expander("🧫  Our tube test (pilot)"):
        st.markdown("**4-soil pilot, one tube per soil, no repeats. Red confirmed (soil-test-3); other identities "
                    "inferred from colour and speed, not verified.** Setup: 20 g soil, 5 mL water, 3.2 cm column, "
                    "2.5 cm tube, phone video.")
        fig1 = L.ROOT / "figures/pilot_fig4_front_robust.png"
        res = L.ROOT / "results/pilot_videos/pilot_results.csv"
        rob = L.ROOT / "results/pilot_videos/robust_summary.csv"      # robust bottom times (post hoc, 14 Dec 2026)
        if fig1.exists() and res.exists() and rob.exists():
            st.image(str(fig1), caption="When water reached each depth (median per 0.2 cm layer, centre strip of each tube)")
            pr = pd.read_csv(res)
            pr = pr[pr.method == "rowwise"] if "method" in pr else pr
            pr = pr.merge(pd.read_csv(rob)[["video", "t_bottom_robust_s"]], on="video", how="left")
            tab = pd.DataFrame({
                "Tube": pr.video,
                "Soil": pr.fig_label,
                "Status": [st_ if st_ == "confirmed" else f"{st_} ({c_} confidence)" for st_, c_ in zip(pr.key_status, pr.key_confidence)],
                "Water at bottom (s)": pr.t_bottom_robust_s.map(lambda v: f"{v:.1f}" if pd.notna(v) else "not reached"),
                "S (cm/√s)": pr.S_reported.map(lambda v: f"{v:.3f}" if pd.notna(v) else "not defined"),
                "Dry L* (lightness)": pr.dry_L.map(lambda v: f"{v:.1f}"),
            })
            st.dataframe(tab, hide_index=True, width="stretch")
            st.caption("Fast group: red and likely black (clods and gaps; red wets from the bottom up). Slow group: "
                       "likely sandy and likely loamy. Time = median arrival in the bottom 10 % of the column. In loosely packed tubes, packing and structure can outweigh texture. "
                       "A demonstration that the method separates soils, not an accuracy claim. "
                       "Details: results/pilot_videos/.")
        else:
            st.info("Pilot results are not available yet (run src/pilot_videos).")

    with st.expander("🧪  Area nutrient chart (Soil Health Card tests)"):
        d = L.shc()
        states = sorted(d.state_name.unique())
        st0 = cell.get("shc_state") if isinstance(cell.get("shc_state"), str) else "Chhattisgarh"
        di0 = cell.get("shc_district") if isinstance(cell.get("shc_district"), str) else None
        c1, c2, c3 = st.columns(3)
        state = c1.selectbox("State", states, index=states.index(st0))
        dists = ["(whole state)"] + sorted(d[d.state_name == state].district_name.unique())
        district = c2.selectbox("District", dists, index=dists.index(di0) if di0 in dists else 0)
        blocks = ["(whole district)"] + (sorted(d[(d.state_name == state) & (d.district_name == district)].block_name.unique()) if district != "(whole state)" else [])
        block = c3.selectbox("Block", blocks)
        g, n = L.shc_levels(state, None if district == "(whole state)" else district, None if block == "(whole district)" else block)
        colors = {"Low": "#c8462f", "Deficient": "#c8462f", "Saline": "#c8462f", "Acidic": "#e07b39", "Medium": "#e3b23c",
                  "Neutral": "#3f9147", "High": "#2f7d32", "Sufficient": "#3f9147", "Non Saline": "#3f9147", "Alkaline": "#7b4fa0"}
        gg = g.copy(); gg["nutrient"] = gg.nutrient_name.replace({"Soil Ph": "Soil pH", "Electrical Conductivity": "Salinity (EC)"})
        gg["pct"] = (gg.share * 100).round(1)
        order = [o.replace("Soil Ph", "Soil pH").replace("Electrical Conductivity", "Salinity (EC)") for o in R["nutrients"]["order"]]
        ch = alt.Chart(gg).mark_bar(cornerRadius=4, height=28).encode(
            y=alt.Y("nutrient:N", sort=order, title=None, axis=alt.Axis(labelFontSize=16, labelFontWeight="bold", labelColor="#3b2414", labelLimit=320)),
            x=alt.X("pct:Q", stack="normalize", title="share of tested samples", axis=alt.Axis(format="%", labelFontSize=14, titleFontSize=14)),
            color=alt.Color("nutrient_level:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())), title="Level",
                            legend=alt.Legend(orient="bottom", columns=5, labelFontSize=14, titleFontSize=14)),
            tooltip=["nutrient", "nutrient_level", "pct", "value"]).properties(height=560)
        st.altair_chart(ch, width="stretch")
        per = g.groupby("nutrient_name").value.sum()
        st.caption(f"{int(per.min()):,} to {int(per.max()):,} Soil Health Card tests per nutrient (counts differ between nutrients). " + L.cite("shc_data") + " " + L.src("shc_data")["note"])

    with st.expander("🌾  Full crop table (FAO ECOCROP)"):
        ic = {"ok": '<b style="color:#2f7d32;font-size:1.2rem">✓</b>', "caution": "⚠️", "no": '<b style="color:#c8462f;font-size:1.2rem">✗</b>'}
        rows = ""
        for c_ in rep["crops"]["scored"]:
            chk = {f: (v, why) for f, v, why in c_["checks"]}
            cells_ = "".join(f'<td title="{html.escape(chk[f][1])}">{ic[chk[f][0]]}</td>' if f in chk else "<td>–</td>"
                             for f in ("Rainfall", "Soil pH", "Texture", "Drainage"))
            rows += f'<tr><td>{html.escape(c_["name"])}</td>{cells_}<td>{c_["overall"]}</td><td>{", ".join(c_["season"])}</td><td>{c_["id"]}</td></tr>'
        H(f'<table class="ctab"><tr><th>Crop</th><th>Rain</th><th>pH</th><th>Texture</th><th>Drainage</th><th>Overall</th><th>Season</th><th>ECOCROP id</th></tr>{rows}</table>')
        st.caption("Hover a mark for its reason. Inputs: the current report's soil group, satellite rainfall and district pH band; "
                   "drainage is only scored from detailed soak readings. " + R["crops"]["scoring"]["note"])

    with st.expander("⚙️  About the models"):
        n_par = None
        try:
            n_par = retriever().n_params
        except Exception:
            pass
        t = mc["targets"]["sand_pct"]
        size = f", {n_par / 1e6:.1f} million parameters" if n_par else ""
        st.markdown(f"""
- **Soil estimate:** our own LightGBM (gradient-boosted trees), {t['n_trees']} trees, {mc['params']['num_leaves']} leaves each, trained in {t['train_seconds']:.1f} s (sand) and {mc['targets']['clay_pct']['train_seconds']:.1f} s (clay) on one CPU core ({mc['hardware'].split(',')[1].strip()})
  from {mc['n_train_cells']:,} satellite cells; test error (MAE) sand {mc['targets']['sand_pct']['test_mae']:.2f}, clay {mc['targets']['clay_pct']['test_mae']:.2f} percentage points on held-out regions.
- **Soak test:** a physics fit (Philip equation), non-negative least squares; no machine learning.
- **Questions:** a small pretrained sentence-embedding model (all-MiniLM-L6-v2{size}) that only *finds* the closest checked answer; below a similarity of {R['qa']['threshold']:.2f} it says "I'm not sure".
- **No generative LLM, no chatbot, no internet or external API.** Every advice line comes from app/rules.yaml with its source.""")


# =============================================================== route
{PAGES[0]: page_report, PAGES[1]: page_ask, PAGES[2]: page_how}[SS["page"]]()
