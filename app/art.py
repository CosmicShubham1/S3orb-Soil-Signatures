"""Original SVG drawings for the S3orb Soil Advisor (drawn for this app; no external images, fonts or icons).

Every function returns a one-line SVG string (no blank lines, so it is safe inside st.markdown HTML).
"""
from __future__ import annotations

import math
import re

SOIL = {"light": ("#d9b77d", "#c79f60"), "medium": ("#9a6a3f", "#7e5431"), "heavy": ("#5e3c22", "#4a2e19")}


def _flat(s: str) -> str:
    return re.sub(r"\n\s*", "", s).strip()


def logo(size: int = 44) -> str:
    """Round badge: soil layers, a water drop and a sprout."""
    return _flat(f"""
    <svg width="{size}" height="{size}" viewBox="0 0 64 64" aria-hidden="true">
      <defs><clipPath id="lg"><circle cx="32" cy="32" r="30"/></clipPath></defs>
      <circle cx="32" cy="32" r="30" fill="#dcecf8"/>
      <g clip-path="url(#lg)">
        <rect x="0" y="36" width="64" height="6" fill="#6aaa4b"/>
        <rect x="0" y="42" width="64" height="8" fill="#9a6a3f"/>
        <rect x="0" y="50" width="64" height="14" fill="#5e3c22"/>
      </g>
      <path d="M32 40 C32 32 32 28 32 24" stroke="#2f7d32" stroke-width="2.6" fill="none" stroke-linecap="round"/>
      <path d="M32 28 C24 28 21 22 21 19 C27 19 32 22 32 28Z" fill="#4c9a3a"/>
      <path d="M32 25 C39 25 43 20 43 16 C37 16 32 19 32 25Z" fill="#6aaa4b"/>
      <path d="M46 30 C46 26 49 22 49 22 C49 22 52 26 52 30 A3 3 0 0 1 46 30Z" fill="#2e78be"/>
      <circle cx="32" cy="32" r="30" fill="none" stroke="#fbf6ea" stroke-width="2.5"/>
    </svg>""")


def hero() -> str:
    """Layered soil with a water drop sinking in and a sprout (animated with CSS classes from app.py)."""
    stones = "".join(f'<ellipse cx="{x}" cy="{y}" rx="{r}" ry="{r * 0.7:.1f}" fill="#{c}" opacity=".75"/>'
                     for x, y, r, c in [(40, 150, 5, "b98a5a"), (120, 178, 4, "7e5431"), (250, 160, 6, "b98a5a"),
                                        (330, 200, 5, "4a2e19"), (390, 168, 4, "b98a5a"), (80, 205, 6, "4a2e19"),
                                        (190, 214, 5, "3b2414"), (300, 236, 4, "7e5431"), (150, 244, 6, "3b2414")])
    return _flat(f"""
    <svg class="hero-art" viewBox="0 0 440 260" role="img" aria-label="Soil layers with a water drop sinking in and a sprout">
      <defs>
        <linearGradient id="hsky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#cfe6f7"/><stop offset="1" stop-color="#f6efe0"/></linearGradient>
        <linearGradient id="hwet" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#6fb2e6" stop-opacity=".85"/><stop offset="1" stop-color="#6fb2e6" stop-opacity="0"/></linearGradient>
        <clipPath id="hclip"><rect x="0" y="0" width="440" height="260" rx="22"/></clipPath>
      </defs>
      <g clip-path="url(#hclip)">
        <rect width="440" height="260" fill="url(#hsky)"/>
        <circle cx="372" cy="46" r="24" fill="#f7d77a" opacity=".85"/>
        <path d="M0 118 Q110 104 220 116 T440 112 V260 H0Z" fill="#6aaa4b"/>
        <path d="M0 128 Q110 116 220 126 T440 122 V260 H0Z" fill="#b98a5a"/>
        <path d="M0 160 Q120 150 240 162 T440 156 V260 H0Z" fill="#8a5a33"/>
        <path d="M0 200 Q130 192 250 204 T440 198 V260 H0Z" fill="#5e3c22"/>
        {stones}
        <path class="hero-wet" d="M150 126 Q220 116 290 126 Q300 170 220 200 Q140 170 150 126Z" fill="url(#hwet)"/>
        <g class="hero-drop"><path d="M220 40 C220 40 204 62 204 74 A16 16 0 0 0 236 74 C236 62 220 40 220 40Z" fill="#2e78be"/>
          <ellipse cx="213" cy="70" rx="3.5" ry="6" fill="#fff" opacity=".55"/></g>
        <ellipse class="hero-ripple" cx="220" cy="122" rx="26" ry="5" fill="none" stroke="#2e78be" stroke-width="2"/>
        <g transform="translate(318 118)">
          <path d="M0 0 C0 -18 0 -28 0 -38" stroke="#2f7d32" stroke-width="4" fill="none" stroke-linecap="round"/>
          <path d="M0 -26 C-16 -26 -22 -38 -22 -44 C-10 -44 0 -38 0 -26Z" fill="#4c9a3a"/>
          <path d="M0 -32 C14 -32 22 -44 22 -52 C9 -52 0 -44 0 -32Z" fill="#6aaa4b"/>
          <path d="M0 2 C-6 14 -10 20 -16 26 M0 2 C4 16 10 22 14 30 M0 2 C0 16 -2 26 0 36" stroke="#e9dcc0" stroke-width="2" fill="none" opacity=".8"/>
        </g>
      </g>
    </svg>""")


def feel_icon(kind: str) -> str:
    """Small soil-texture drawings: sticky (smeared clay), smooth (fine powder), gritty (coarse grains), unsure."""
    if kind == "sticky":
        body = ('<path d="M14 40 C10 24 26 14 40 18 C56 22 60 40 50 50 C40 60 18 56 14 40Z" fill="#5e3c22"/>'
                '<path d="M22 34 C30 28 42 30 48 38" stroke="#7e5431" stroke-width="4" fill="none" stroke-linecap="round"/>'
                '<ellipse cx="33" cy="26" rx="7" ry="3" fill="#8a5a33" opacity=".8"/>')
    elif kind == "smooth":
        dots = "".join(f'<circle cx="{14 + (i * 7) % 38}" cy="{22 + (i * 11) % 30}" r="1.6" fill="#7e5431"/>' for i in range(26))
        body = f'<path d="M10 52 C16 30 48 30 54 52Z" fill="#c9a77a"/>{dots}'
    elif kind == "gritty":
        g = [(16, 44, 6), (28, 48, 5), (40, 44, 6), (50, 50, 4), (22, 34, 5), (35, 34, 6), (47, 36, 4), (29, 24, 4), (41, 25, 3)]
        body = "".join(f'<path d="M{x - r} {y} L{x} {y - r} L{x + r} {y - r * .3:.1f} L{x + r * .6:.1f} {y + r * .8:.1f} L{x - r * .5:.1f} {y + r}Z" fill="#d9b77d" stroke="#a9834e" stroke-width="1"/>' for x, y, r in g)
    else:
        body = ('<circle cx="32" cy="34" r="20" fill="#efe4cc"/><text x="32" y="43" text-anchor="middle" '
                'font-size="26" font-weight="700" fill="#8a5a33">?</text>')
    return f'<svg viewBox="0 0 64 64" width="58" height="58" aria-hidden="true">{body}</svg>'


def drop_icon(kind: str) -> str:
    """Water drop with speed marks: fast / medium / slow / none (not tested)."""
    drop = '<path d="M32 8 C32 8 16 30 16 40 A16 16 0 0 0 48 40 C48 30 32 8 32 8Z" fill="{f}" stroke="{s}" stroke-width="2" {d}/>'
    if kind == "none":
        return ('<svg viewBox="0 0 64 64" width="58" height="58" aria-hidden="true">' +
                drop.format(f="none", s="#9bb7cf", d='stroke-dasharray="4 3"') + "</svg>")
    marks = {"fast": 3, "medium": 2, "slow": 1}[kind]
    lines = "".join(f'<path d="M{54 + 0} {20 + i * 10} v10" stroke="#2e78be" stroke-width="3" stroke-linecap="round"/>' for i in range(marks))
    clock = ('<circle cx="52" cy="50" r="9" fill="#fff" stroke="#8a5a33" stroke-width="2"/>'
             '<path d="M52 44 v6 h4" stroke="#8a5a33" stroke-width="2" fill="none"/>') if kind == "slow" else ""
    return ('<svg viewBox="0 0 64 64" width="58" height="58" aria-hidden="true">' +
            drop.format(f="#4f9be0", s="#2e78be", d="") + '<ellipse cx="26" cy="36" rx="3" ry="6" fill="#fff" opacity=".6"/>' +
            lines + clock + "</svg>")


def obs_icon(kind: str) -> str:
    """Field signs: standing water (puddle), white crust, deep cracks."""
    if kind == "standing":
        body = ('<rect x="6" y="34" width="52" height="22" rx="4" fill="#8a5a33"/>'
                '<ellipse cx="32" cy="36" rx="22" ry="7" fill="#6fb2e6"/><ellipse cx="26" cy="35" rx="8" ry="2" fill="#fff" opacity=".6"/>'
                '<path d="M18 18 l-3 7 M32 12 l-3 7 M46 18 l-3 7" stroke="#2e78be" stroke-width="2.5" stroke-linecap="round"/>')
    elif kind == "crust":
        body = ('<rect x="6" y="22" width="52" height="34" rx="4" fill="#8a5a33"/>'
                '<path d="M8 26 C16 22 22 28 30 24 C38 20 44 27 56 23 L56 30 C46 33 40 28 32 31 C24 34 16 29 8 32Z" fill="#f4f1ea"/>'
                '<circle cx="20" cy="42" r="2.5" fill="#f4f1ea"/><circle cx="42" cy="46" r="2" fill="#f4f1ea"/>')
    else:
        body = ('<rect x="6" y="22" width="52" height="34" rx="4" fill="#5e3c22"/>'
                '<path d="M20 22 L24 32 L19 40 L25 56 M42 22 L38 30 L44 38 L40 56 M24 32 L38 30" stroke="#2a190c" stroke-width="3" fill="none" stroke-linejoin="round"/>')
    return f'<svg viewBox="0 0 64 64" width="44" height="44" aria-hidden="true">{body}</svg>'


def place_swatch(hint: str) -> str:
    """Tiny landscape: sky, field, and soil coloured by the area's soil hint."""
    grp = {"sandy": "light", "loamy": "medium", "clayey": "heavy"}.get(hint, "medium")
    a, b = SOIL[grp]
    return _flat(f"""
    <svg viewBox="0 0 120 54" width="100%" height="54" preserveAspectRatio="none" aria-hidden="true">
      <rect width="120" height="22" fill="#dcecf8"/><circle cx="100" cy="10" r="6" fill="#f7d77a"/>
      <path d="M0 22 Q30 16 60 21 T120 19 V28 H0Z" fill="#6aaa4b"/>
      <rect y="27" width="120" height="13" fill="{a}"/><rect y="40" width="120" height="14" fill="{b}"/>
    </svg>""")


def soil_profile(group: str | None, soak_cat: str | None) -> str:
    """Cross-section of the farmer's soil type with the water front drawn from the soak answer (picture, not to scale)."""
    grp = group or "medium"
    a, b = SOIL[grp]
    tex = ""
    if grp == "light":
        tex = "".join(f'<circle cx="{(i * 37) % 300 + 8}" cy="{60 + (i * 23) % 120}" r="{2 + i % 3}" fill="#b08850" opacity=".7"/>' for i in range(70))
    elif grp == "medium":
        tex = "".join(f'<ellipse cx="{(i * 41) % 300 + 6}" cy="{62 + (i * 29) % 118}" rx="{3 + i % 4}" ry="2" fill="#6b4627" opacity=".6"/>' for i in range(45))
        tex += "".join(f'<circle cx="{(i * 53) % 300 + 4}" cy="{64 + (i * 17) % 116}" r="1.4" fill="#c49a68" opacity=".7"/>' for i in range(60))
    else:
        tex = "".join(f'<path d="M0 {72 + k * 22} Q75 {66 + k * 22} 150 {72 + k * 22} T300 {72 + k * 22}" stroke="#3b2414" stroke-width="2" fill="none" opacity=".55"/>' for k in range(5))
    depth = {"fast": 150, "medium": 105, "slow": 70}.get(soak_cat)
    water, label = "", ""
    if depth:
        water = (f'<path class="wfront" d="M0 52 H300 V{depth} Q262 {depth + 12} 225 {depth} T150 {depth} T75 {depth} T0 {depth}Z" fill="url(#wf)"/>'
                 f'<path d="M0 {depth} Q37 {depth + 12} 75 {depth} T150 {depth} T225 {depth} T300 {depth}" stroke="#2e78be" stroke-width="2.5" fill="none" stroke-dasharray="6 4"/>')
        label = f'<text x="292" y="{depth - 8}" text-anchor="end" font-size="13" font-weight="700" fill="#1f5f9c">water front</text>'
    return _flat(f"""
    <svg class="profile" viewBox="0 0 300 190" width="100%" role="img" aria-label="Drawing of your soil with water soaking in">
      <defs><linearGradient id="wf" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#6fb2e6" stop-opacity=".9"/>
      <stop offset="1" stop-color="#6fb2e6" stop-opacity=".35"/></linearGradient>
      <clipPath id="pc"><rect width="300" height="190" rx="14"/></clipPath></defs>
      <g clip-path="url(#pc)">
        <rect width="300" height="44" fill="#e3f0fa"/>
        <rect y="40" width="300" height="14" fill="#6aaa4b"/>
        <rect y="52" width="300" height="70" fill="{a}"/><rect y="122" width="300" height="68" fill="{b}"/>
        {tex}{water}{label}
        <g transform="translate(46 44)"><path d="M0 0 V-22" stroke="#2f7d32" stroke-width="3" stroke-linecap="round"/>
        <path d="M0 -14 C-11 -14 -14 -22 -14 -27 C-6 -27 0 -22 0 -14Z" fill="#4c9a3a"/>
        <path d="M0 -18 C9 -18 14 -26 14 -31 C6 -31 0 -26 0 -18Z" fill="#6aaa4b"/></g>
      </g>
    </svg>""")


def gauge(tau: float | None, days: int | None) -> str:
    """Circular gauge of 'days your soil stays moist' on a 0-10 day scale."""
    r, cx, cy = 54, 70, 70
    circ = 2 * math.pi * r
    frac = 0 if tau is None else min(tau / 10.0, 1.0)
    val = "–" if days is None else str(days)
    return _flat(f"""
    <svg class="gauge" viewBox="0 0 140 140" width="140" height="140" role="img" aria-label="Days soil stays moist: {val}">
      <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#d6e6f3" stroke-width="13"/>
      <circle class="gauge-arc" cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#2e78be" stroke-width="13" stroke-linecap="round"
        stroke-dasharray="{circ * frac:.1f} {circ:.1f}" transform="rotate(-90 {cx} {cy})"/>
      <text x="{cx}" y="{cy + 8}" text-anchor="middle" font-size="40" font-weight="800" fill="#1f5f9c">{val}</text>
      <text x="{cx}" y="{cy + 28}" text-anchor="middle" font-size="13" fill="#3d5a73">days</text>
    </svg>""")


def sprout_avatar() -> str:
    return _flat("""
    <svg viewBox="0 0 40 40" width="38" height="38" aria-hidden="true"><circle cx="20" cy="20" r="19" fill="#e6f2df"/>
    <path d="M20 31 V18" stroke="#2f7d32" stroke-width="2.6" stroke-linecap="round"/>
    <path d="M20 23 C13 23 10 17 10 14 C16 14 20 17 20 23Z" fill="#4c9a3a"/>
    <path d="M20 20 C27 20 30 14 30 11 C24 11 20 14 20 20Z" fill="#6aaa4b"/>
    <rect x="9" y="30" width="22" height="4" rx="2" fill="#8a5a33"/></svg>""")


def explainer() -> str:
    """Animated idea: water enters soil -> absorption curve -> satellite -> advice."""
    arrow = lambda x: f'<path d="M{x} 92 h26 m-8 -7 l8 7 l-8 7" stroke="#b6d7a8" stroke-width="3" fill="none" stroke-linecap="round"/>'
    return _flat(f"""
    <svg class="explainer" viewBox="0 0 1000 200" width="100%" role="img" aria-label="Water enters soil, makes an absorption curve, a satellite watches soil dry, S3orb gives advice">
      <g transform="translate(20 10)">
        <rect width="200" height="150" rx="18" fill="#123d23"/>
        <rect x="16" y="70" width="168" height="66" rx="8" fill="#8a5a33"/><rect x="16" y="62" width="168" height="10" rx="4" fill="#6aaa4b"/>
        <rect class="ex-front" x="60" y="72" width="80" height="0" fill="#6fb2e6" opacity=".85"/>
        <path class="ex-drop" d="M100 14 C100 14 88 32 88 40 A12 12 0 0 0 112 40 C112 32 100 14 100 14Z" fill="#4f9be0"/>
        <text x="100" y="176" text-anchor="middle" fill="#e8f3df" font-size="17" font-weight="700">1 · Water soaks in</text>
      </g>
      {arrow(232)}
      <g transform="translate(270 10)">
        <rect width="200" height="150" rx="18" fill="#123d23"/>
        <path d="M24 126 H180 M24 126 V24" stroke="#6b8f6f" stroke-width="2"/>
        <path class="ex-curve" d="M24 126 C40 70 70 52 110 44 S170 36 180 34" stroke="#f7d77a" stroke-width="4" fill="none" stroke-linecap="round"/>
        <text x="100" y="176" text-anchor="middle" fill="#e8f3df" font-size="17" font-weight="700">2 · Absorption curve</text>
      </g>
      {arrow(482)}
      <g transform="translate(520 10)">
        <rect width="200" height="150" rx="18" fill="#123d23"/>
        <path d="M-10 150 Q100 96 210 150Z" fill="#2f7d32" opacity=".7"/>
        <g class="ex-sat"><rect x="88" y="34" width="24" height="16" rx="3" fill="#dcecf8"/>
          <rect x="60" y="38" width="24" height="8" fill="#6fb2e6"/><rect x="116" y="38" width="24" height="8" fill="#6fb2e6"/></g>
        <path class="ex-beam" d="M100 52 L76 116 L124 116Z" fill="#f7d77a" opacity=".25"/>
        <text x="100" y="176" text-anchor="middle" fill="#e8f3df" font-size="17" font-weight="700">3 · Satellite sees drying</text>
      </g>
      {arrow(732)}
      <g transform="translate(770 10)">
        <rect width="200" height="150" rx="18" fill="#123d23"/>
        <rect x="40" y="22" width="120" height="110" rx="10" fill="#fbf6ea"/>
        <g class="ex-tick"><circle cx="62" cy="50" r="8" fill="#2f7d32"/><path d="M58 50 l3 3 l6 -6" stroke="#fff" stroke-width="2.4" fill="none"/>
          <rect x="76" y="46" width="64" height="8" rx="4" fill="#c8b48e"/></g>
        <g class="ex-tick t2"><circle cx="62" cy="78" r="8" fill="#2f7d32"/><path d="M58 78 l3 3 l6 -6" stroke="#fff" stroke-width="2.4" fill="none"/>
          <rect x="76" y="74" width="52" height="8" rx="4" fill="#c8b48e"/></g>
        <g class="ex-tick t3"><circle cx="62" cy="106" r="8" fill="#2f7d32"/><path d="M58 106 l3 3 l6 -6" stroke="#fff" stroke-width="2.4" fill="none"/>
          <rect x="76" y="102" width="58" height="8" rx="4" fill="#c8b48e"/></g>
        <text x="100" y="176" text-anchor="middle" fill="#e8f3df" font-size="17" font-weight="700">4 · Advice for you</text>
      </g>
    </svg>""")


CROP_EMOJI = {"Rice": "🌾", "Wheat": "🌾", "Maize": "🌽", "Pearl millet": "🌾", "Sorghum": "🌾", "Finger millet": "🌾",
              "Chickpea": "🫘", "Pigeonpea": "🫘", "Groundnut": "🥜", "Indian mustard": "🌼", "Soybean": "🫘", "Cotton": "☁️",
              "Sugarcane": "🎋", "Potato": "🥔", "Mung bean": "🫛", "Sesame": "🌱", "Guar": "🫛", "Onion": "🧅"}
