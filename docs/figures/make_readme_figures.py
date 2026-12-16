"""Illustrations for the repository README: the pipeline schema and one figure per step.

Every figure is an SVG with a transparent background, so it sits on the reader's light or dark
page. To stay readable on both, text is either dark ink inside a light filled shape or mid grey on
the page. Colours are ColorBrewer PRGn, as in src/gleams/plot/style.py: green for data and for
time a strategy is invested or trained, purple for signals and for what is tested. Prices, scores
and returns in the step figures are invented examples; input coverage dates are the real ones.

Run from the repository root (no dependencies beyond Python):
    python docs/figures/make_readme_figures.py
Writes docs/figures/*.svg.
"""
import math
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[2] / "docs" / "figures"

INK, SUB, GREY, ARROW = "#222222", "#4A4A4A", "#808080", "#8C8C8C"
G_DK, G_MID, G_LT = "#1B7837", "#A6DBA0", "#D9F0D3"
P_DK, P_MID, P_LT = "#762A83", "#C2A5CF", "#E7D4E8"
N_FILL, N_EDGE, NOTE_FILL = "#F2F2F2", "#A0A0A0", "#FAFAFA"
SANS = "Calibri, Carlito, 'Segoe UI', -apple-system, Helvetica, Arial, sans-serif"


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h, self.parts = w, h, []
        self.head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
                     f'font-family="{SANS}">\n<title>{escape(title)}</title>\n'
                     '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                     f'orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{ARROW}"/></marker></defs>\n')

    def add(self, s):
        self.parts.append(s)

    def rect(self, x, y, w, h, fill, stroke=None, rx=10, sw=1.5, dash=None, opacity=None):
        s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        s += f' stroke-dasharray="{dash}"' if dash else ""
        s += f' fill-opacity="{opacity}"' if opacity is not None else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"{s}/>')

    def text(self, x, y, s, size=18, fill=INK, weight=None, anchor="start", italic=False):
        a = f' text-anchor="{anchor}"' if anchor != "start" else ""
        a += f' font-weight="{weight}"' if weight else ""
        a += ' font-style="italic"' if italic else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}"{a}>{escape(s)}</text>')

    def arrow(self, x1, y1, x2, y2, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{ARROW}" stroke-width="2" marker-end="url(#a)"{d}/>')

    def line(self, x1, y1, x2, y2, color=ARROW, w=1.5, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{w}"{d}/>')

    def path(self, pts, color, w=2.0, dash=None, fill="none", close=False):
        d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + (" Z" if close else "")
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        stroke = f' stroke="{color}" stroke-width="{w}"' if color else ""
        self.add(f'<path d="{d}" fill="{fill}"{stroke}{ds} stroke-linejoin="round"/>')

    def circle(self, x, y, r, fill, stroke=None, sw=2):
        s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"{s}/>')

    def pill(self, x, y, s, fill, stroke, color, size=16, weight="600", pad=10, h=None, w=None):
        """A filled label; x, y is the top left corner. Returns its width."""
        h = h or size + 12
        w = w or round(len(s) * size * 0.56 + 2 * pad)
        self.rect(x, y, w, h, fill, stroke, rx=h / 2, sw=1.2)
        self.text(x + w / 2, y + h / 2 + size * 0.35, s, size, color, weight, "middle")
        return w

    def step(self, x, y, w, h, name, sub, fill=N_FILL, stroke=N_EDGE, dash=None):
        self.rect(x, y, w, h, fill, stroke, rx=12, dash=dash)
        self.text(x + w / 2, y + h / 2 - 4, name, 21, INK, "600", "middle")
        self.text(x + w / 2, y + h / 2 + 22, sub, 16, SUB, None, "middle")

    def card(self, x, y, w, h, title, owner=None, fill=NOTE_FILL, stroke=N_EDGE):
        self.rect(x, y, w, h, fill, stroke, rx=12)
        self.text(x + 14, y + 28, title, 18, INK, "700")
        if owner:
            self.text(x + 14, y + 48, owner, 14, P_DK, italic=True)

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_text(self.head + "\n".join(self.parts) + "\n</svg>\n", encoding="utf-8")


def series(n, seed, drift=0.0, vol=1.0):
    """A smooth invented path: a sum of sines plus drift, deterministic for a given seed."""
    out, v = [], 0.0
    for i in range(n):
        v += drift + vol * (math.sin(i * 0.37 + seed) * 0.6 + math.sin(i * 0.11 + 2 * seed) * 0.8
                            + math.sin(i * 0.83 + 3 * seed) * 0.35)
        out.append(v)
    return out


def scale(vals, y0, y1):
    lo, hi = min(vals), max(vals)
    return [y1 - (v - lo) / (hi - lo) * (y1 - y0) for v in vals]


def sma(vals, n):
    return [sum(vals[max(0, i - n + 1):i + 1]) / len(vals[max(0, i - n + 1):i + 1]) for i in range(len(vals))]


# ---------------------------------------------------------------------------------------------
THEMES = [
    ("I", "Direction from the price", "Does the path of the GLD price", "say where it goes next?",
     ["moving averages", "ARIMA forecasts", "top detection"]),
    ("II", "Direction from outside the price", "Do rates, the dollar, silver or the", "news say where it goes next?",
     ["macro rules", "boosted trees", "cross asset models", "news events and tone"]),
    ("III", "Risk instead of direction", "If direction cannot be forecast,", "can holding less in turbulence help?",
     ["volatility filter", "volatility target"]),
]


def schema():
    s = Svg(1270, 708, "GLEAMS pipeline: data, three groups of signals, portfolio and evaluation")
    xs = [40, 288, 536, 784, 1032]
    # data
    s.rect(22, 14, 1236, 150, G_DK, "#5AAE61", rx=16, opacity=0.10)
    s.pill(40, 26, "data: one MarketData object, gleams.data", G_LT, G_DK, G_DK, size=17)
    row1 = [("sources", "prices, FRED, news"), ("fetch", "download scripts"), ("build", "panel, factors, tone"),
            ("load", "MarketData"), ("check", "coverage, manifest")]
    for x, (n, sub) in zip(xs, row1):
        s.step(x, 68, 208, 80, n, sub, fill=G_LT, stroke=G_DK)
    for x in xs[:-1]:
        s.arrow(x + 212, 108, x + 242, 108)
    s.arrow(640, 164, 640, 196)
    # signals, in three groups
    s.rect(22, 200, 1236, 228, P_DK, "#9970AB", rx=16, opacity=0.10)
    s.pill(40, 212, "signals: score in [−1, 1] and weight in [0, 1], gleams.signals", P_LT, P_DK, P_DK, size=17)
    for k, (num, name, q1, q2, items) in enumerate(THEMES):
        x, y, w = 40 + k * 404, 252, 388
        s.rect(x, y, w, 160, P_LT, P_DK, rx=12)
        s.text(x + 16, y + 28, f"{num}. {name}", 19, INK, "700")
        s.text(x + 16, y + 50, q1, 15, SUB, italic=True)
        s.text(x + 16, y + 68, q2, 15, SUB, italic=True)
        px, py = x + 14, y + 86
        for item in items:
            wpx = round(len(item) * 15 * 0.53 + 22)
            if px + wpx > x + w - 10:
                px, py = x + 14, py + 38
            s.pill(px, py, item, "#FFFFFF", P_DK, INK, size=15, weight=None, w=wpx)
            px += wpx + 8
    s.arrow(144, 428, 144, 466)
    # portfolio and evaluation
    row3 = [("combine", "equal, factor, regime"), ("size", "long or cash, vol"), ("risk", "bounds, drawdown"),
            ("protocols", "walk forward, splits"), ("inference", "SPA, quality")]
    for x, (n, sub) in zip(xs, row3):
        s.step(x, 472, 208, 84, n, sub)
    for x in xs[:-1]:
        s.arrow(x + 212, 514, x + 242, 514)
    s.arrow(1136, 556, 1136, 596)
    s.step(1032, 602, 208, 84, "results", "tables, tearsheets")
    s.arrow(640, 556, 640, 596, dash="6 5")
    s.step(536, 602, 208, 84, "execute", "deferred", dash="6 5")
    s.rect(40, 618, 26, 22, G_LT, G_DK, rx=5)
    s.text(80, 635, "data stage", 18, GREY)
    s.rect(40, 654, 26, 22, P_LT, P_DK, rx=5)
    s.text(80, 671, "signals, grouped by the question they test", 18, GREY)
    s.save("pipeline_schema.svg")



# ---------------------------------------------------------------------------------------------
def data():
    s = Svg(1000, 380, "Inputs and their coverage, 2004 to 2026")
    x0, x1, y0 = 250, 980, 30
    yr0, yr1 = 2004.0, 2027.0
    X = lambda yr: x0 + (yr - yr0) / (yr1 - yr0) * (x1 - x0)
    rows = [("GLD prices", 2004.88, G_MID, "tracked in git"), ("SLV, UUP prices", 2015.0, G_MID, "tracked in git"),
            ("GLD technical features", 2006.0, G_MID, None), ("real yields, breakevens", 2006.02, G_MID, None),
            ("UUP returns", 2007.24, G_MID, None), ("VIX level and regime", 2010.9, G_MID, "regime flag from May 2011"),
            ("news factors", 2016.0, G_MID, None), ("FinBERT tone", 2016.0, G_MID, None)]
    for yr in range(2004, 2028, 2):
        s.line(X(yr), y0, X(yr), y0 + 8 * 34 + 4, "#DDDDDD", 1)
        s.text(X(yr), y0 + 8 * 34 + 24, str(yr), 14, GREY, anchor="middle")
    for i, (name, start, fill, note) in enumerate(rows):
        y = y0 + i * 34
        s.text(x0 - 12, y + 21, name, 16, GREY, anchor="end")
        edge = G_DK if fill == G_MID else P_DK
        s.rect(X(start), y + 6, X(2026.9) - X(start), 22, fill, edge, rx=6, sw=1.2)
        if note:
            s.text(X(start) + 10, y + 22, note, 13, INK)
    s.rect(4, y0 + 2 * 34 + 1, 990, 4 * 34 - 2, "none", N_EDGE, rx=8, sw=1, dash="4 4")
    s.text(14, y0 + 2 * 34 + 72, "macro", 14, GREY, "600")
    s.text(14, y0 + 2 * 34 + 90, "panel", 14, GREY, "600")
    s.text(10, 370, "Each signal starts on the first day its own inputs exist; gl.check() prints this table with the manifest status of every file.", 15, GREY)
    s.save("step_data.svg")


# ---------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------
def gauge(s, x, y, w, lo, hi, val, marker_fill, labels, fmt):
    """A horizontal scale from lo to hi with a marker at val and labels under its ends and middle."""
    s.rect(x, y, w, 14, "#FFFFFF", N_EDGE, rx=7, sw=1.2)
    f = (val - lo) / (hi - lo)
    s.rect(x, y, w * f, 14, marker_fill, None, rx=7)
    s.circle(x + w * f, y + 7, 9, "#FFFFFF", P_DK, 2.4)
    anchor = "end" if f > 0.85 else ("start" if f < 0.15 else "middle")
    s.text(x + w * f + (9 if anchor == "end" else 0), y - 12, fmt(val), 15, P_DK, "700", anchor)
    for frac, lab in labels:
        s.text(x + w * frac, y + 34, lab, 13, SUB, anchor="middle")


def signal():
    s = Svg(1000, 400, "A signal, worked through for the moving average vote")
    # 1 information at the close
    s.rect(10, 20, 330, 300, NOTE_FILL, N_EDGE, rx=12)
    s.pill(24, 34, "1  close of day t", G_LT, G_DK, G_DK, size=15)
    n, cut = 70, 52
    p = series(n, 1.1, drift=0.16, vol=0.9)
    f10, f30 = sma(p, 6), sma(p, 20)
    yy = scale(p + f10 + f30, 82, 236)
    py, fy, sy = yy[:n], yy[n:2 * n], yy[2 * n:]
    px = [26 + i * 4.4 for i in range(n)]
    tx = px[cut]
    s.rect(tx, 74, px[-1] - tx + 4, 170, "#E6E6E6", None, rx=4, opacity=0.6)
    s.text(tx + 8, 92, "not yet known", 12, GREY, italic=True)
    s.path(list(zip(px[:cut + 1], sy[:cut + 1])), G_DK, 2)
    s.path(list(zip(px[:cut + 1], fy[:cut + 1])), P_DK, 2)
    s.path(list(zip(px[:cut + 1], py[:cut + 1])), INK, 1.4)
    s.line(tx, 74, tx, 244, ARROW, 1.5, "4 3")
    s.text(tx, 260, "t", 14, GREY, "600", "middle")
    for k, (col, lab) in enumerate(((INK, "price"), (P_DK, "short average"), (G_DK, "long average"))):
        s.line(26, 280 + k * 16, 46, 280 + k * 16, col, 2.4)
        s.text(54, 285 + k * 16, lab, 13, SUB)
    s.text(176, 285, "765 rules, each a", 13, SUB)
    s.text(176, 301, "pair of averages:", 13, SUB)
    s.text(176, 317, "up if short > long", 13, SUB)
    s.arrow(346, 170, 372, 170)
    # 2 score
    s.rect(378, 20, 300, 300, NOTE_FILL, N_EDGE, rx=12)
    s.pill(392, 34, "2  score", P_LT, P_DK, P_DK, size=15)
    s.text(394, 96, "520 of 765 rules say up", 16, INK)
    s.text(394, 122, "share up = 0.68", 16, INK)
    s.text(394, 148, "score = 2 × 0.68 − 1 = +0.36", 16, INK, "700")
    gauge(s, 402, 200, 252, -1, 1, 0.36, P_MID, [(0, "−1 down"), (0.5, "0 no view"), (1, "+1 up")],
          lambda v: f"{v:+.2f}")
    s.text(394, 270, "how strongly the method", 14, SUB, italic=True)
    s.text(394, 288, "leans up or down", 14, SUB, italic=True)
    s.arrow(684, 170, 710, 170)
    # 3 weight
    s.rect(716, 20, 274, 300, NOTE_FILL, N_EDGE, rx=12)
    s.pill(730, 34, "3  weight", G_LT, G_DK, G_DK, size=15)
    s.text(732, 96, "more than half say up:", 16, INK)
    s.text(732, 122, "hold GLD", 16, INK, "700")
    gauge(s, 740, 200, 226, 0, 1, 1.0, G_MID, [(0, "0 cash"), (1, "1 all GLD")], lambda v: f"{v:.0%} GLD")
    s.text(732, 270, "bought at the next open,", 14, SUB, italic=True)
    s.text(732, 288, "held until the open after", 14, SUB, italic=True)
    # uses
    s.line(528, 320, 528, 344, ARROW, 1.5)
    s.text(528, 364, "the score is what portfolios combine across methods", 15, P_DK, "600", "middle")
    s.line(853, 320, 853, 344, ARROW, 1.5)
    s.text(853, 364, "the weight is tested alone", 15, G_DK, "600", "middle")
    s.text(10, 394, "Invented prices. Every method returns these two numbers from information available at the close of day t.", 15, GREY)
    s.save("step_signal.svg")


# ---------------------------------------------------------------------------------------------
CW2, CH2 = 485, 250


def method_card(s, x, y, title, owner, reads, rule, example):
    """A method card: title and owner, a sketch on the left (drawn by the caller in x+14..x+214),
    and what it reads, its rule and a worked example on the right."""
    s.rect(x, y, CW2, CH2, NOTE_FILL, N_EDGE, rx=12)
    s.text(x + 16, y + 30, title, 19, INK, "700")
    s.text(x + CW2 - 16, y + 30, owner, 14, P_DK, anchor="end", italic=True)
    tx, ty = x + 236, y + 66
    for lab, lines, col in (("reads", reads, SUB), ("rule", rule, INK), ("example", example, G_DK)):
        s.text(tx, ty, lab, 12, GREY, "700")
        ty += 18
        for ln in lines:
            s.text(tx, ty, ln, 14, col)
            ty += 18
        ty += 8


def theme_header(s, num, name, question):
    s.rect(10, 10, 980, 52, P_LT, P_DK, rx=12)
    s.text(28, 43, f"{num}. {name}", 20, INK, "700")
    s.text(972, 43, question, 15, SUB, anchor="end", italic=True)


def theme_price():
    s = Svg(1000, 640, "Methods that read only the GLD price")
    theme_header(s, "I", "Direction from the price", "Does the path of the GLD price say where it goes next?")
    pos = [(10, 76), (505, 76), (10, 340)]
    # moving averages
    x, y = pos[0]
    method_card(s, x, y, "Moving averages", "Vanessa Zhong",
                ["daily GLD closes"],
                ["up when a short average is above", "a long one; 765 pairs and filters", "vote, hold when most say up"],
                ["520 of 765 up: hold GLD"])
    n = 60
    p = series(n, 2.1, drift=0.08)
    a, b = sma(p, 5), sma(p, 18)
    yy = scale(p + a + b, y + 56, y + 200)
    px = [x + 18 + i * 3.3 for i in range(n)]
    for i in range(1, n):
        if (a[i] > b[i]) != (a[i - 1] > b[i - 1]) and i > 18:
            up = a[i] > b[i]
            s.circle(px[i], yy[n + i], 6, G_MID if up else P_MID, G_DK if up else P_DK, 1.5)
    s.path(list(zip(px, yy[2 * n:])), G_DK, 2)
    s.path(list(zip(px, yy[n:2 * n])), P_DK, 2)
    s.path(list(zip(px, yy[:n])), "#9A9A9A", 1.2)
    s.text(x + 18, y + 226, "dots: crossings (green: turns up)", 12, SUB)
    # ARIMA
    x, y = pos[1]
    method_card(s, x, y, "ARIMA forecasts", "Fei Xue",
                ["the last days of GLD returns"],
                ["r̂ = μ + φ rₜ₋₁ + θ εₜ₋₁", "refit monthly; hold when the", "forecast return is above zero"],
                ["r̂ = +0.03%: hold GLD"])
    base = y + 140
    s.line(x + 14, base, x + 214, base, N_EDGE, 1)
    rets = [0.5, -0.3, 0.2, 0.7, -0.6, 0.3, -0.2, 0.4, 0.6]
    for k, r in enumerate(rets):
        h = abs(r) * 60
        s.rect(x + 20 + k * 18, base - h if r > 0 else base, 12, h, G_MID if r > 0 else P_MID, None, rx=2)
    fx = x + 20 + 9 * 18 + 18
    s.line(fx - 10, y + 60, fx - 10, y + 200, N_EDGE, 1, "3 3")
    s.line(fx, base - 34, fx, base + 6, G_DK, 1.5)
    s.circle(fx, base - 14, 6, "#FFFFFF", G_DK, 2.2)
    s.text(fx - 14, y + 222, "past returns | forecast", 12, SUB, anchor="middle")
    # top detection
    x, y = pos[2]
    method_card(s, x, y, "Top detection", "Kevin Chen",
                ["weekly GLD prices and volume"],
                ["sell 25% a week when the 21 week", "average runs 12% above the 50 week,", "or a model flags a top; buy back", "on a new 4 week high"],
                ["spread 14%: 100% → 75%"])
    pr = [0, 2, 3, 5, 8, 12, 15, 19, 22, 23, 21, 16, 12, 10, 9, 10, 12, 15]
    px = [x + 18 + i * 11.2 for i in range(len(pr))]
    s.path([(px[i], y + 140 - v * 3.4) for i, v in enumerate(pr)], INK, 1.8)
    s.circle(px[9], y + 140 - 23 * 3.4, 5, P_MID, P_DK, 1.5)
    s.text(px[9], y + 140 - 23 * 3.4 - 12, "top", 12, P_DK, "600", "middle")
    expo = [1, 1, 1, 1, 1, 1, .75, .5, .5, .25, .25, .25, .3, .35, .4, .45, 1, 1]
    pts = [(px[0], y + 206 - expo[0] * 40)]
    for i in range(1, len(expo)):
        pts += [(px[i], y + 206 - expo[i - 1] * 40), (px[i], y + 206 - expo[i] * 40)]
    s.path(pts + [(px[-1], y + 206), (px[0], y + 206)], G_DK, 1.2, fill=G_MID, close=True)
    s.text(x + 18, y + 226, "line: price; green: share in GLD", 12, SUB)
    # what this group asks
    x, y = 505, 340
    s.rect(x, y, CW2, CH2, "none", N_EDGE, rx=12, dash="6 5")
    for k, ln in enumerate(["All three use nothing but the GLD price.",
                            "Trends ask whether recent direction persists,",
                            "ARIMA whether day to day moves are",
                            "autocorrelated, and top detection whether",
                            "stretched rallies tend to reverse.",
                            "",
                            "Cross asset and macro information",
                            "enters only in group II."]):
        s.text(x + 22, y + 44 + k * 24, ln, 15, GREY)
    s.text(10, 628, "Invented prices and values. Names show whose study each method comes from.", 15, GREY)
    s.save("step_theme_price.svg")


def theme_outside():
    s = Svg(1000, 640, "Methods that read information outside the GLD price")
    theme_header(s, "II", "Direction from outside the price", "Do rates, the dollar, silver or the news say where it goes next?")
    pos = [(10, 76), (505, 76), (10, 340), (505, 340)]
    # macro rules
    x, y = pos[0]
    method_card(s, x, y, "Macro rules", "Siyuan Yang",
                ["real yields, the dollar (UUP),", "breakeven inflation, VIX"],
                ["half weight for a falling real", "yield, half for a falling dollar,", "both over 20 days; weekly"],
                ["yield down, dollar up: hold 50%"])
    for k, (lab, arrow, on) in enumerate((("real yield", "↓", True), ("dollar", "↑", False))):
        yy = y + 70 + k * 46
        s.rect(x + 16, yy, 196, 36, G_LT if on else "#EEEEEE", G_DK if on else N_EDGE, rx=8, sw=1.2)
        s.text(x + 28, yy + 24, f"{lab}  {arrow}", 15, INK)
        s.text(x + 200, yy + 24, "+½" if on else "0", 15, G_DK if on else SUB, "700", "end")
    s.line(x + 16, y + 168, x + 212, y + 168, N_EDGE, 1)
    s.text(x + 28, y + 196, "weight", 15, INK, "700")
    s.pill(x + 140, y + 178, "50%", G_MID, G_DK, G_DK, size=15, w=72)
    # boosted trees
    x, y = pos[1]
    method_card(s, x, y, "Boosted trees", "Siyuan Yang",
                ["12 price features and 13 macro", "features (yields, dollar, VIX)"],
                ["100 small trees estimate the", "chance GLD rises over 5 days;", "hold when it is at least 0.5"],
                ["P(up) = 0.56: hold GLD"])
    s.rect(x + 66, y + 62, 100, 28, P_LT, P_DK, rx=6, sw=1.2)
    s.text(x + 116, y + 81, "VIX high?", 14, INK, anchor="middle")
    for dx, lab, val in ((-54, "yield ↓", "+0.04"), (54, "ret 20d < 0", "−0.02")):
        cx = x + 116 + dx
        s.line(x + 116, y + 90, cx, y + 110, ARROW, 1.4)
        s.rect(cx - 48, y + 110, 96, 28, "#FFFFFF", N_EDGE, rx=6, sw=1.2)
        s.text(cx, y + 129, lab, 13, INK, anchor="middle")
        s.line(cx, y + 138, cx, y + 152, ARROW, 1.4)
        s.text(cx, y + 168, val, 14, G_DK if val.startswith("+") else P_DK, "600", "middle")
    s.text(x + 18, y + 200, "each tree nudges the chance", 12, SUB)
    s.text(x + 18, y + 216, "up or down; the nudges add up", 12, SUB)
    # cross asset
    x, y = pos[2]
    method_card(s, x, y, "Cross asset models", "Yutong Li",
                ["GLD, silver (SLV) and dollar", "(UUP) returns, momentum, volatility"],
                ["ARIMA with silver and dollar", "returns from two days earlier;", "XGBoost on all three assets"],
                ["SLV +1.2% at t\u22122: hold"])
    tx2, tx = x + 150, x + 190
    for k, (lab, seed, col) in enumerate((("SLV", 1.6, P_DK), ("UUP", 2.7, G_DK), ("GLD", 0.9, INK))):
        v = series(36, seed, drift=0.05 if k != 1 else -0.03, vol=0.6)
        yv = scale(v, y + 62 + k * 46, y + 94 + k * 46)
        pts = [(x + 58 + i * 3.6, yv[i]) for i in range(36)]
        s.path([pt for pt in pts if pt[0] <= tx], col, 1.6)
        s.text(x + 18, y + 84 + k * 46, lab, 14, col, "600")
        if k < 2:
            yk = min(pts, key=lambda q: abs(q[0] - tx2))[1]
            s.circle(tx2, yk, 4.5, "#FFFFFF", col, 2)
    s.line(tx2, y + 58, tx2, y + 200, N_EDGE, 1, "3 3")
    s.line(tx, y + 58, tx, y + 200, N_EDGE, 1, "3 3")
    s.text(tx2, y + 216, "t\u22122", 12, SUB, "600", "middle")
    s.text(tx, y + 216, "t", 12, SUB, "600", "middle")
    s.arrow(tx2 + 4, y + 110, tx - 2, y + 158)
    s.text(x + 18, y + 236, "inputs known two days before", 12, SUB)
    # news
    x, y = pos[3]
    method_card(s, x, y, "News events and tone", "Vanessa Zhong, Kevin Chen",
                ["gold headlines: share by topic", "and FinBERT tone"],
                ["a topic's share jumps past its", "95th percentile: act for 20 days;", "tone above normal: hold"],
                ["geopolitics 19% vs 8%: hold"])
    share = [5, 6, 5, 7, 6, 5, 6, 8, 19, 15, 7, 6]
    for k, v in enumerate(share):
        s.rect(x + 18 + k * 16, y + 170 - v * 4.6, 11, v * 4.6, P_MID if v > 12 else "#DDDDDD", None, rx=2)
    s.line(x + 14, y + 170 - 12 * 4.6, x + 214, y + 170 - 12 * 4.6, P_DK, 1.4, "5 4")
    s.text(x + 16, y + 170 - 12 * 4.6 - 6, "95th percentile", 12, P_DK)
    s.text(x + 18, y + 192, "share of gold headlines", 12, SUB)
    s.text(x + 18, y + 208, "about one topic, by week", 12, SUB)
    s.text(10, 628, "Invented values. Names show whose study each method comes from.", 15, GREY)
    s.save("step_theme_outside.svg")


def theme_risk():
    s = Svg(1000, 380, "Methods that manage risk rather than forecast direction")
    theme_header(s, "III", "Risk instead of direction", "If direction cannot be forecast, can holding less in turbulence help?")
    # volatility timing
    x, y = 10, 76
    method_card(s, x, y, "Volatility timing", "Vanessa Zhong",
                ["GLD returns: EWMA or GARCH", "forecast of volatility"],
                ["filter: cash when the forecast is", "above its median; target: hold", "w = min(1, σ* / σ̂)"],
                ["16% target, 24% forecast: 67%"])
    vol = [12, 13, 12, 14, 18, 24, 26, 22, 17, 14, 13, 12]
    for k, v in enumerate(vol):
        w = min(1, 16 / v)
        s.rect(x + 20 + k * 16, y + 200 - w * 110, 11, w * 110, G_MID, G_DK, rx=2, sw=1)
    s.path([(x + 25 + k * 16, y + 200 - v * 4.2) for k, v in enumerate(vol)], P_DK, 2.2)
    s.text(x + 18, y + 226, "purple: forecast; green: weight", 12, SUB)
    # sizing and limits for any signal
    x, y = 505, 76
    method_card(s, x, y, "Sizing and risk limits", "any signal or ensemble",
                ["a signal's weight and the", "portfolio's own value"],
                ["scale any long position by", "σ* / σ̂; after a 10% fall from", "the peak, hold cash for 20 days"],
                ["drawdown 11%: cash"])
    eq = [100, 103, 106, 104, 108, 111, 109, 104, 99, 98, 98, 98, 98, 99, 101, 104]
    px = [x + 18 + i * 12.5 for i in range(len(eq))]
    yv = [y + 200 - (v - 94) * 7 for v in eq]
    s.rect(px[8], y + 62, px[12] - px[8], 142, P_LT, None, rx=3, opacity=0.8)
    s.text((px[8] + px[12]) / 2, y + 78, "cash", 12, P_DK, "600", "middle")
    peak = y + 200 - (111 - 94) * 7
    s.line(px[0], peak, px[-1], peak, N_EDGE, 1, "3 3")
    s.line(px[0], peak + 111 * 0.10 * 7, px[-1], peak + 111 * 0.10 * 7, P_DK, 1.2, "5 4")
    s.text(px[0], peak + 111 * 0.10 * 7 + 16, "peak \u221210%", 12, P_DK)
    s.path(list(zip(px, yv)), INK, 1.8)
    s.text(x + 18, y + 226, "line: portfolio value", 12, SUB)
    s.text(10, 368, "Invented values. Volatility targeting is both a signal of its own and a sizing step any portfolio can use.", 15, GREY)
    s.save("step_theme_risk.svg")


# ---------------------------------------------------------------------------------------------
def timing():
    s = Svg(1000, 250, "Execution: decide at the close, fill at the next open, pay for every change")
    x = [60, 330, 600, 870]
    s.line(40, 110, 900, 110, N_EDGE, 2)
    labels = [("close of t", "decide wₜ"), ("open of t+1", "buy or sell to wₜ"), ("open of t+2", "next fill"), ("", "")]
    for i, (a, b) in enumerate(labels[:3]):
        s.circle(x[i], 110, 9, P_LT if i == 0 else G_LT, P_DK if i == 0 else G_DK, 2)
        s.text(x[i], 82, a, 17, GREY, "600", "middle")
        s.text(x[i], 146, b, 16, GREY, anchor="middle")
    s.rect(330, 162, 270, 40, G_LT, G_DK, rx=8, sw=1.2)
    s.text(465, 188, "earns wₜ × (Oₜ₊₂ / Oₜ₊₁ − 1)", 16, INK, "600", "middle")
    s.rect(660, 20, 330, 72, NOTE_FILL, N_EDGE, rx=12)
    s.text(676, 48, "cost: 5 bp × |wₜ − wₜ₋₁|", 16, INK, "600")
    s.text(676, 74, "cash to fully invested costs 0.05%", 15, SUB)
    s.text(10, 240, "The same rule applies to every strategy and to buy and hold, which is computed on exactly the same days.", 15, GREY)
    s.save("step_timing.svg")


# ---------------------------------------------------------------------------------------------
def portfolio():
    s = Svg(1000, 360, "Portfolio: combine member scores, size the result, apply risk limits")
    s.rect(10, 20, 240, 200, NOTE_FILL, N_EDGE, rx=12)
    s.text(26, 48, "member scores", 15, GREY, "600")
    mid = 150
    s.line(mid, 60, mid, 206, N_EDGE, 1)
    for k, (lab, v) in enumerate((("trend", 1.0), ("macro", -0.5), ("ARIMA", 0.2))):
        yy = 72 + k * 44
        w = abs(v) * 56
        s.rect(mid if v > 0 else mid - w, yy, w, 26, G_MID if v > 0 else P_MID, None, rx=4)
        s.text(26, yy + 19, lab, 15, INK)
        s.text(mid + (w + 6 if v > 0 else 6), yy + 19, f"{v:+.1f}", 14, SUB)
    s.arrow(256, 120, 282, 120)
    s.rect(288, 20, 270, 200, NOTE_FILL, N_EDGE, rx=12)
    s.text(304, 48, "combine", 15, GREY, "600")
    combos = [("equal", "(1 − 0.5 + 0.2) / 3 = 0.23", True), ("inverse_vol", "calmer members count more", False),
              ("factor", "weights from a ridge fit", False), ("regime", "factor, by volatility state", False)]
    for k, (n, d, on) in enumerate(combos):
        yy = 60 + k * 38
        if on:
            s.rect(296, yy, 254, 34, P_LT, P_DK, rx=6, sw=1.2)
        s.text(306, yy + 15, n, 14, INK, "600")
        s.text(306, yy + 30, d, 13, SUB)
    s.arrow(564, 120, 590, 120)
    s.rect(596, 20, 190, 200, NOTE_FILL, N_EDGE, rx=12)
    s.text(612, 48, "size", 15, GREY, "600")
    s.text(612, 84, "long or cash: 1", 15, INK)
    s.text(612, 118, "vol target:", 15, INK)
    s.text(612, 140, "16% / 24% = 0.67", 15, INK, "600")
    s.text(612, 176, "linear: (s + 1) / 2", 15, INK)
    s.arrow(792, 120, 818, 120)
    s.rect(824, 20, 166, 200, NOTE_FILL, N_EDGE, rx=12)
    s.text(840, 48, "risk", 15, GREY, "600")
    s.text(840, 84, "weight in [0, 1]", 15, INK)
    s.text(840, 118, "drawdown limit:", 15, INK)
    s.text(840, 140, "cash for 20 days", 15, INK)
    s.pill(840, 168, "w = 0.67", G_LT, G_DK, G_DK, size=15)
    # stacking
    s.text(10, 262, "stacking, inside each training fold", 15, GREY, "600")
    s.rect(10, 274, 560, 34, G_LT, G_DK, rx=6, sw=1.2)
    s.text(290, 296, "first 70%: members refit", 15, INK, "600", "middle")
    s.rect(574, 274, 240, 34, P_LT, P_DK, rx=6, sw=1.2)
    s.text(694, 296, "last 30%: weights learned", 15, INK, "600", "middle")
    s.rect(818, 274, 172, 34, "#EEEEEE", N_EDGE, rx=6, sw=1.2)
    s.text(904, 296, "test year", 15, SUB, "600", "middle")
    s.text(10, 344, "Invented scores. Weights learned on scores the members never trained on cannot reward a member for overfitting.", 15, GREY)
    s.save("step_portfolio.svg")


# ---------------------------------------------------------------------------------------------
def protocols():
    s = Svg(1000, 450, "Protocols: single split, walk forward and leave one year out on the recent window")
    years = list(range(2016, 2027))
    x0, cw = 230, 68
    for k, yr in enumerate(years):
        s.text(x0 + k * cw + cw / 2 - 2, 30, str(yr), 14, GREY, anchor="middle")

    def row(y, label, kinds, sub=None):
        s.text(x0 - 14, y + 21, label, 15, GREY, "600" if sub is None else None, "end")
        for k, kind in enumerate(kinds):
            xx = x0 + k * cw
            if kind == "train":
                s.rect(xx + 2, y + 4, cw - 4, 24, G_LT, G_DK, rx=4, sw=1)
            elif kind == "test":
                s.rect(xx + 2, y + 4, cw - 4, 24, P_MID, P_DK, rx=4, sw=1)
            elif kind == "purge":
                s.rect(xx + 2, y + 4, cw - 4, 24, "#EEEEEE", N_EDGE, rx=4, sw=1, dash="3 3")

    n = len(years)
    row(44, "single split", ["train"] * 6 + ["test"] * 5)
    s.text(x0 - 14, 104, "walk forward", 15, GREY, "600", "end")
    for j, t in enumerate([2019, 2020, 2021, 2022]):
        i = years.index(t)
        row(112 + j * 32, "", ["train"] * i + ["test"] + [None] * (n - i - 1))
        s.text(x0 - 14, 112 + j * 32 + 21, f"test {t}", 14, GREY, anchor="end")
    s.text(x0 - 14, 262, "\u2026 to 2026", 14, GREY, anchor="end")
    s.text(x0 - 14, 300, "leave one year out", 15, GREY, "600", "end")
    for j, t in enumerate([2018, 2022]):
        i = years.index(t)
        kinds = ["train"] * n
        kinds[i] = "test"
        for d in (-1, 1):
            if 0 <= i + d < n:
                kinds[i + d] = "purge"
        row(308 + j * 32, "", kinds)
        s.text(x0 - 14, 308 + j * 32 + 21, f"test {t}", 14, GREY, anchor="end")
    for k, (fill, edge, lab, dash) in enumerate(((G_LT, G_DK, "train", None), (P_MID, P_DK, "test", None),
                                                 ("#EEEEEE", N_EDGE, "left out (purge)", "3 3"))):
        s.rect(x0 + k * 190, 392, 26, 20, fill, edge, rx=4, sw=1, dash=dash)
        s.text(x0 + k * 190 + 36, 408, lab, 15, GREY)
    s.text(10, 440, "Walk forward is the headline: each year is traded with a model that never saw it. Leave one year out uses future years and is not tradable.", 15, GREY)
    s.save("step_protocols.svg")


# ---------------------------------------------------------------------------------------------
def inference():
    s = Svg(1000, 300, "Inference: is the best strategy better than luck, and what does each run record")
    s.rect(10, 20, 520, 236, NOTE_FILL, N_EDGE, rx=12)
    s.text(26, 48, "best Sharpe of 30 strategies with no skill (invented)", 15, GREY, "600")
    heights = [3, 8, 16, 28, 42, 52, 54, 46, 34, 22, 13, 7, 3, 1]
    for k, h in enumerate(heights):
        s.rect(40 + k * 32, 210 - h * 2.6, 26, h * 2.6, P_LT, P_DK, rx=2, sw=1)
    s.line(36, 210, 500, 210, N_EDGE, 1.2)
    ox = 40 + 7.6 * 32
    s.line(ox, 64, ox, 214, G_DK, 2.4)
    s.pill(ox + 8, 66, "observed best", G_LT, G_DK, G_DK, size=14)
    s.text(40, 236, "0", 13, GREY); s.text(486, 236, "+1", 13, GREY, anchor="end")
    s.text(263, 236, "Sharpe minus buy and hold", 13, GREY, anchor="middle")
    s.arrow(536, 138, 562, 138)
    s.rect(568, 20, 422, 236, NOTE_FILL, N_EDGE, rx=12)
    s.text(584, 48, "every run records", 15, GREY, "600")
    items = [("summary", "CAGR, Sharpe, drawdown vs buy and hold"), ("yearly", "return of every test year"),
             ("SPA", "p value: best strategy vs luck"), ("quality", "rank correlation, hit rate"),
             ("attribution", "alpha and beta to GLD"), ("run.json", "code, data hashes, versions")]
    for k, (a, b) in enumerate(items):
        yy = 78 + k * 30
        s.text(584, yy, a, 15, P_DK, "700")
        s.text(680, yy, b, 15, INK)
    s.text(10, 290, "Hansen's SPA test asks whether the best of many strategies beats buy and hold by more than the search alone would produce.", 15, GREY)
    s.save("step_inference.svg")


if __name__ == "__main__":
    for f in (schema, data, signal, theme_price, theme_outside, theme_risk, timing, portfolio, protocols, inference):
        f()
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))
