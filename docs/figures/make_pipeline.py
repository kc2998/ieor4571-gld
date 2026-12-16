"""Draw docs/figures/gleams_pipeline.svg in the GLEAMS purple and green scheme
(colours as in src/gleams/plot/style.py).

    uv run python docs/figures/make_pipeline.py
"""
import sys
from pathlib import Path
from html import escape

PD, P, PL, PP = "#3D2A6B", "#6B4FA0", "#B8A6DA", "#EEE9F7"
GD, G, GL, GP = "#1F6B4C", "#2F9B6A", "#9FD8BD", "#E8F5EE"
INK, GREY = "#222222", "#6E6E6E"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"

W, H = 1160, 676
M, CW, GAP = 24, 162, 30          # margin, column width, gap
TOP = 118                          # top of the boxes
cols = [M + i * (CW + GAP) for i in range(6)]
out = []
add = out.append


def text(x, y, s, size=11, color=INK, weight="normal", anchor="start", style=""):
    add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
        f'text-anchor="{anchor}"{(" font-style=" + chr(34) + style + chr(34)) if style else ""}>{escape(s)}</text>')


def box(x, y, w, h, title, lines=(), fill=PP, stroke=P, tcolor=PD, rx=8, dash=False):
    d = ' stroke-dasharray="5 4"' if dash else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.3"{d}/>')
    text(x + 10, y + 19, title, 12, tcolor, "bold")
    for i, line in enumerate(lines):
        text(x + 10, y + 36 + 14 * i, line, 10.5, INK)


def header(i, name, sub, color):
    x = cols[i]
    add(f'<rect x="{x}" y="66" width="{CW}" height="38" rx="6" fill="{color}"/>')
    text(x + CW / 2, 82, name, 13, "white", "bold", "middle")
    text(x + CW / 2, 97, sub, 10, "white", anchor="middle")


def arrow(x1, x2, y):
    add(f'<line x1="{x1}" y1="{y}" x2="{x2 - 3}" y2="{y}" stroke="{GREY}" stroke-width="1.6" marker-end="url(#arr)"/>')


def stack(i, items, fill, stroke, tcolor, h=None, gap=10, y0=TOP):
    y = y0
    for title, lines in items:
        hh = h or (28 + 14 * len(lines) + 6)
        box(cols[i], y, CW, hh, title, lines, fill, stroke, tcolor)
        y += hh + gap
    return y


add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">')
add(f'<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
    f'<path d="M0,0 L10,5 L0,10 z" fill="{GREY}"/></marker></defs>')
add(f'<rect width="{W}" height="{H}" fill="white"/>')
text(M, 34, "GLEAMS pipeline", 20, PD, "bold")
text(M, 54, "From raw sources to out of sample evaluation of every team method against holding GLD", 12, GREY)

header(0, "Sources", "data/raw/", GD)
header(1, "Build", "gleams fetch, gleams build", G)
header(2, "Inputs", "gleams.data", G)
header(3, "Signals", "gleams.signals", P)
header(4, "Portfolio and risk", "gleams.portfolio, gleams.risk", P)
header(5, "Evaluation", "gleams.evaluate", PD)

stack(0, [("GLD daily prices", ["Yahoo Finance, 2004 onward"]),
          ("SLV and UUP prices", ["Yahoo Finance, 2015 onward"]),
          ("Macro series", ["FRED first release vintages,", "VIX, SPY"]),
          ("News articles", ["All the News 2.0, Reuters,", "CNBC, Kitco, Wayback", "Machine (2006 to 2015)"]),
          ("Labeled headlines", ["Sinha and Khandait,", "analysis only"])], GP, GD, GD)

stack(1, [("Macro panel", ["40 technical and macro", "features, 2006 onward"]),
          ("News factors", ["13 daily headline factors:", "topics, gold direction"]),
          ("FinBERT tone", ["positive minus negative", "probability per headline"]),
          ("Manifest", ["size and SHA-256 of", "every input file"])], GP, G, GD)

# inputs: one tall box
x, y, h = cols[2], TOP, 268
add(f'<rect x="{x}" y="{y}" width="{CW}" height="{h}" rx="8" fill="{GP}" stroke="{G}" stroke-width="1.3"/>')
text(x + 10, y + 20, "MarketData", 13, GD, "bold")
text(x + 10, y + 36, "gl.load()", 10.5, GREY, style="italic")
for k, (a, b) in enumerate([("prices", "GLD OHLCV"), ("assets", "SLV, UUP"), ("macro", "feature panel"),
                            ("news", "headline factors"), ("tone", "FinBERT tone")]):
    yy = y + 58 + 40 * k
    add(f'<rect x="{x + 10}" y="{yy}" width="{CW - 20}" height="32" rx="5" fill="white" stroke="{GL}"/>')
    text(x + 20, yy + 14, a, 11, GD, "bold")
    text(x + 20, yy + 27, b, 10, INK)
box(cols[2], TOP + h + 12, CW, 62, "gl.check()", ["coverage by input,", "signals that are skipped"], GP, G, GD)

sig = [("Trend, volatility", "Vanessa Zhong", "moving averages, EWMA"),
       ("News events", "Vanessa Zhong", "headline factor rules"),
       ("Macro rules, GBDT", "Siyuan Yang", "real yields, dollar, trees"),
       ("ARIMA", "Fei Xue", "daily return forecasts"),
       ("ARIMAX, XGBoost", "Yutong Li", "silver and dollar inputs"),
       ("Top detection, tone", "Kevin Chen", "spread rule, FinBERT tone")]
y = TOP
for title, owner, detail in sig:
    add(f'<rect x="{cols[3]}" y="{y}" width="{CW}" height="62" rx="8" fill="{PP}" stroke="{P}" stroke-width="1.3"/>')
    text(cols[3] + 10, y + 19, title, 12, PD, "bold")
    text(cols[3] + 10, y + 35, owner, 10.5, P, style="italic")
    text(cols[3] + 10, y + 50, detail, 10.5, INK)
    y += 70
end = y - 8
text(cols[3] + 2, end + 16, "each: score in [\u22121, 1],", 10.5, GREY)
text(cols[3] + 2, end + 30, "standalone weight in [0, 1]", 10.5, GREY)

stack(4, [("Combine", ["equal, inverse volatility,", "factor, regime (stacked)"]),
          ("Size", ["long or cash, linear,", "volatility target"]),
          ("Risk", ["weight bounds,", "drawdown limit"])], PP, P, PD)
box(cols[4], TOP + 3 * 70 + 30, CW, 62, "Execution (deferred)", ["gl.today(): target weight", "after the latest close"],
    "white", P, PD, dash=True)

stack(5, [("Protocols", ["single split, walk forward,", "leave one year out"]),
          ("Benchmark", ["buy and hold on", "identical days"]),
          ("Inference", ["Hansen SPA test, signal", "quality, attribution"]),
          ("Outputs", ["results/, tables, figures,", "run record (run.json)"])], PP, PD, PD)

mid = TOP + 150
for i in range(5):
    arrow(cols[i] + CW + 4, cols[i + 1] - 2, mid)

# footer: what sits beside the pipeline
fy = 604
add(f'<line x1="{M}" y1="{fy - 18}" x2="{W - M}" y2="{fy - 18}" stroke="{PP}" stroke-width="2"/>')
items = [("studies/", "each member's original research", GD),
         ("experiments/", "YAML run specifications", P),
         ("vignettes/", "guided walkthroughs", P),
         ("docs/parameters.md", "every setting and default", PD)]
xx = M
for a, b, c in items:
    text(xx, fy, a, 11.5, c, "bold")
    text(xx, fy + 16, b, 10.5, GREY)
    xx += 280
text(M, fy + 50, "Every stage reads only what earlier stages produce; a missing input skips the signals that need it rather than stopping the run.", 10.5, GREY, style="italic")
add("</svg>")
target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("gleams_pipeline.svg")
target.write_text("\n".join(out))
