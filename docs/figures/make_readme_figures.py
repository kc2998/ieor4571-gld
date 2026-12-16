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
def schema():
    s = Svg(1270, 640, "GLEAMS pipeline: data, signals, portfolio and evaluation")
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
    s.arrow(1136, 164, 1136, 196)
    # signals
    s.rect(22, 200, 1236, 150, P_DK, "#9970AB", rx=16, opacity=0.10)
    s.pill(40, 212, "signals: score in [−1, 1] and weight in [0, 1], gleams.signals", P_LT, P_DK, P_DK, size=17)
    row2 = [("trend, volatility", "Vanessa"), ("macro", "Siyuan"), ("ARIMA", "Fei"),
            ("cross asset", "Yutong"), ("news, tops", "Vanessa, Kevin")]
    for x, (n, sub) in zip(xs, row2):
        s.step(x, 254, 208, 80, n, sub, fill=P_LT, stroke=P_DK)
    s.arrow(144, 350, 144, 392)
    # portfolio and evaluation
    row3 = [("combine", "equal, factor, regime"), ("size", "long or cash, vol"), ("risk", "bounds, drawdown"),
            ("protocols", "walk forward, splits"), ("inference", "SPA, quality")]
    for x, (n, sub) in zip(xs, row3):
        s.step(x, 398, 208, 84, n, sub)
    for x in xs[:-1]:
        s.arrow(x + 212, 440, x + 242, 440)
    s.arrow(1136, 482, 1136, 526)
    s.step(1032, 532, 208, 84, "results", "tables, tearsheets")
    s.arrow(640, 482, 640, 526, dash="6 5")
    s.step(536, 532, 208, 84, "execute", "deferred", dash="6 5")
    s.rect(40, 548, 26, 22, G_LT, G_DK, rx=5)
    s.text(80, 565, "data stage", 18, GREY)
    s.rect(40, 584, 26, 22, P_LT, P_DK, rx=5)
    s.text(80, 601, "a team member's method", 18, GREY)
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
def signal():
    s = Svg(1000, 300, "A signal: a score and a standalone weight, decided at the close")
    n = 90
    p = series(n, 1.3, drift=0.12, vol=1.0)
    s.rect(10, 20, 470, 240, NOTE_FILL, N_EDGE, rx=12)
    s.text(26, 48, "GLD price and a slow average (invented)", 15, GREY, "600")
    px = [36 + i * 4.8 for i in range(n)]
    py = scale(p, 70, 230)
    m = sma(p, 15)
    my = scale(m + [min(p), max(p)], 70, 230)[:n]
    inside = [p[i] > m[i] for i in range(n)]
    i = 0
    while i < n:
        if inside[i]:
            j = i
            while j < n and inside[j]:
                j += 1
            s.rect(px[i], 66, px[min(j, n - 1)] - px[i], 168, G_LT, None, rx=2)
            i = j
        else:
            i += 1
    s.path(list(zip(px, my)), P_DK, 2.2)
    s.path(list(zip(px, py)), INK, 1.6)
    s.text(36, 252, "shaded: price above its average", 13, G_DK)
    s.arrow(486, 140, 516, 140)
    s.rect(522, 20, 468, 112, NOTE_FILL, N_EDGE, rx=12)
    s.text(538, 46, "score  sₜ ∈ [−1, 1]", 15, GREY, "600")
    sx = [538 + i * 4.8 for i in range(n)]
    sc = [max(-1, min(1, (p[i] - m[i]) / 2.5)) for i in range(n)]
    s.line(538, 92, 970, 92, N_EDGE, 1, "3 3")
    s.path([(sx[i], 92 - 30 * sc[i]) for i in range(n)], P_DK, 2)
    s.text(978, 96, "0", 12, GREY, anchor="end")
    s.rect(522, 148, 468, 112, NOTE_FILL, N_EDGE, rx=12)
    s.text(538, 174, "weight  wₜ ∈ [0, 1]", 15, GREY, "600")
    pts = [(538, 240)]
    for i in range(n):
        y = 190 if inside[i] else 240
        pts += [(sx[i], pts[-1][1]), (sx[i], y)]
    pts += [(sx[-1] + 4.8, pts[-1][1]), (sx[-1] + 4.8, 240)]
    s.path(pts, G_DK, 1.5, fill=G_MID, close=True)
    s.text(10, 290, "Invented prices. Every method returns both numbers from information available at the close of day t.", 15, GREY)
    s.save("step_signal.svg")


# ---------------------------------------------------------------------------------------------
def methods():
    s = Svg(1000, 520, "The team's methods, one card each")
    W, H = 236, 236
    pos = [(10 + c * 248, 10 + r * 250) for r in range(2) for c in range(4)]

    # 1 moving averages
    x, y = pos[0]
    s.card(x, y, W, H, "Moving averages", "Vanessa Zhong")
    p = series(60, 0.4, drift=0.1)
    px = [x + 18 + i * 3.4 for i in range(60)]
    m = sma(p, 12)
    allv = p + m
    yy = scale(allv, y + 70, y + 170)
    s.path(list(zip(px, yy[60:])), P_DK, 2)
    s.path(list(zip(px, yy[:60])), INK, 1.4)
    s.text(x + 14, y + 200, "765 rules vote; hold GLD", 14, SUB)
    s.text(x + 14, y + 220, "when most say up", 14, SUB)

    # 2 volatility
    x, y = pos[1]
    s.card(x, y, W, H, "Volatility timing", "Vanessa Zhong")
    vol = [12, 13, 12, 14, 18, 24, 26, 22, 17, 14, 13, 12]
    for k, v in enumerate(vol):
        w = min(1, 16 / v)
        s.rect(x + 20 + k * 17, y + 170 - w * 90, 12, w * 90, G_MID, G_DK, rx=2, sw=1)
    s.path([(x + 26 + k * 17, y + 170 - v * 3.6) for k, v in enumerate(vol)], P_DK, 2.2)
    s.text(x + 14, y + 200, "w = min(1, σ* / σ̂)", 14, SUB)
    s.text(x + 14, y + 220, "purple: forecast volatility", 14, SUB)

    # 3 news
    x, y = pos[2]
    s.card(x, y, W, H, "News events, tone", "Vanessa Zhong, Kevin Chen")
    share = [5, 6, 5, 7, 6, 5, 6, 8, 19, 15, 7, 6, 5]
    for k, v in enumerate(share):
        s.rect(x + 18 + k * 16, y + 170 - v * 4.4, 11, v * 4.4, P_MID if v > 12 else "#DDDDDD", None, rx=2)
    s.line(x + 14, y + 170 - 12 * 4.4, x + W - 14, y + 170 - 12 * 4.4, P_DK, 1.4, "5 4")
    s.text(x + W - 16, y + 170 - 12 * 4.4 - 6, "95th pct", 12, P_DK, anchor="end")
    s.text(x + 14, y + 200, "a topic's headline share", 14, SUB)
    s.text(x + 14, y + 220, "jumps: hold for 20 days", 14, SUB)

    # 4 macro rules
    x, y = pos[3]
    s.card(x, y, W, H, "Macro rules", "Siyuan Yang")
    s.text(x + 16, y + 92, "real yield, 20 day", 15, INK)
    s.pill(x + 160, y + 74, "↓  +½", G_LT, G_DK, G_DK, size=14, w=62)
    s.text(x + 16, y + 132, "dollar, 20 day", 15, INK)
    s.pill(x + 160, y + 114, "↓  +½", G_LT, G_DK, G_DK, size=14, w=62)
    s.line(x + 16, y + 150, x + W - 16, y + 150, N_EDGE, 1)
    s.text(x + 16, y + 176, "weight", 15, INK, "600")
    s.pill(x + 160, y + 158, "100%", G_MID, G_DK, G_DK, size=14, w=62)
    s.text(x + 14, y + 220, "gold costs less to hold", 14, SUB)

    # 5 boosted trees
    x, y = pos[4]
    s.card(x, y, W, H, "Boosted trees", "Siyuan Yang")
    s.rect(x + 68, y + 62, 100, 28, P_LT, P_DK, rx=6, sw=1.2)
    s.text(x + 118, y + 81, "VIX high?", 14, INK, anchor="middle")
    for dx, lab, val in ((-58, "yield ↓", "+0.04"), (58, "ret 20d < 0", "−0.02")):
        cx = x + 118 + dx
        s.line(x + 118, y + 90, cx, y + 110, ARROW, 1.4)
        s.rect(cx - 50, y + 110, 100, 28, "#FFFFFF", N_EDGE, rx=6, sw=1.2)
        s.text(cx, y + 129, lab, 13, INK, anchor="middle")
        s.line(cx, y + 138, cx, y + 152, ARROW, 1.4)
        s.text(cx, y + 168, val, 14, G_DK if val.startswith("+") else P_DK, "600", "middle")
    s.text(x + 14, y + 200, "100 small trees add up:", 14, SUB)
    s.text(x + 14, y + 220, "P(up, 5 days) = 0.56: hold", 14, SUB)

    # 6 ARIMA
    x, y = pos[5]
    s.card(x, y, W, H, "ARIMA", "Fei Xue")
    rets = [0.6, -0.4, 0.3, 0.8, -0.7, 0.2, -0.3, 0.5, 0.4, -0.2]
    base = y + 128
    s.line(x + 14, base, x + W - 14, base, N_EDGE, 1)
    for k, r in enumerate(rets):
        h = abs(r) * 50
        s.rect(x + 18 + k * 17, base - h if r > 0 else base, 12, h, G_MID if r > 0 else P_MID, None, rx=2)
    fx = x + 18 + 11 * 17 + 6
    s.line(fx - 8, y + 66, fx - 8, y + 168, N_EDGE, 1, "3 3")
    s.circle(fx + 6, base - 14, 6, "#FFFFFF", G_DK, 2.2)
    s.text(fx + 6, base - 26, "r̂", 14, G_DK, "600", "middle")
    s.text(x + 14, y + 200, "forecast tomorrow's return", 14, SUB)
    s.text(x + 14, y + 220, "from recent ones; > 0: hold", 14, SUB)

    # 7 cross asset
    x, y = pos[6]
    s.card(x, y, W, H, "Cross asset", "Yutong Li")
    for k, (lab, seed, col) in enumerate((("GLD", 0.9, INK), ("SLV", 1.6, P_DK), ("UUP", 2.7, G_DK))):
        v = series(40, seed, drift=0.05 if k < 2 else -0.03, vol=0.6)
        yy = scale(v, y + 66 + k * 36, y + 94 + k * 36)
        s.path([(x + 54 + i * 4.2, yy[i]) for i in range(40)], col, 1.6)
        s.text(x + 16, y + 86 + k * 36, lab, 14, col, "600")
    s.text(x + 14, y + 200, "lagged silver and dollar", 14, SUB)
    s.text(x + 14, y + 220, "returns: ARIMAX, XGBoost", 14, SUB)

    # 8 top detection
    x, y = pos[7]
    s.card(x, y, W, H, "Top detection", "Kevin Chen")
    pr = [0, 2, 3, 5, 8, 12, 15, 19, 22, 23, 21, 16, 12, 10, 9, 10, 12]
    px = [x + 18 + i * 12.5 for i in range(len(pr))]
    s.path([(px[i], y + 130 - v * 3.2) for i, v in enumerate(pr)], INK, 1.8)
    s.circle(px[9], y + 130 - 23 * 3.2, 5, P_MID, P_DK, 1.5)
    expo = [1, 1, 1, 1, 1, 1, .75, .5, .5, .25, .25, .25, .3, .35, .4, 1, 1]
    pts = [(px[0], y + 178 - expo[0] * 34)]
    for i in range(1, len(expo)):
        pts += [(px[i], y + 178 - expo[i - 1] * 34), (px[i], y + 178 - expo[i] * 34)]
    s.path(pts + [(px[-1], y + 178), (px[0], y + 178)], G_DK, 1.2, fill=G_MID, close=True)
    s.text(x + 14, y + 200, "stretched rally or top call:", 14, SUB)
    s.text(x + 14, y + 220, "sell 25% a week, rebuy on highs", 14, SUB)
    s.save("step_methods.svg")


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
    for f in (schema, data, signal, methods, timing, portfolio, protocols, inference):
        f()
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))
