"""The GLEAMS colour scheme: ColorBrewer PRGn purple and green, shared by the plots, the
vignettes (vignettes/gleams.css) and the README figures (docs/figures/make_readme_figures.py).

Roles:
    strategy under study        PURPLE
    buy and hold (benchmark)    GREY
    gains, positive excess      GREEN
    losses, negative excess     PURPLE_DARK
    protocols                   single split PURPLE_LIGHT, walk forward PURPLE, leave one year out GREEN

To change the scheme, edit the hex codes below and the matching variables at the top of
vignettes/gleams.css.
"""

from __future__ import annotations

import matplotlib as mpl
from cycler import cycler

# ColorBrewer PRGn, dark to light on each side
PURPLE_DARK = "#40004B"
PURPLE = "#762A83"
PURPLE_MID = "#9970AB"
PURPLE_LIGHT = "#C2A5CF"
PURPLE_PALE = "#E7D4E8"
GREEN_DARK = "#00441B"
GREEN = "#1B7837"
GREEN_MID = "#5AAE61"
GREEN_LIGHT = "#A6DBA0"
GREEN_PALE = "#D9F0D3"
INK = "#222222"
GREY = "#808080"
GRID = "#E6E6E6"

# order of colours for several series on one plot: alternate hue, step lightness; the
# second four are dashed so that up to eight series stay distinct
SERIES = [PURPLE, GREEN, PURPLE_MID, GREEN_MID, PURPLE_DARK, GREEN_DARK, PURPLE_LIGHT, GREEN_LIGHT]
LINESTYLES = ["-", "-", "-", "-", "--", "--", "--", "--"]

PROTOCOL_COLORS = {"single_split": PURPLE_LIGHT, "walk_forward": PURPLE, "leave_one_year_out": GREEN}


def apply() -> None:
    """Set matplotlib defaults to the GLEAMS scheme (called when gleams.plot is imported)."""
    mpl.rcParams.update({
        "axes.prop_cycle": cycler(color=SERIES) + cycler(linestyle=LINESTYLES),
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "image.cmap": "PRGn",
        "font.family": "sans-serif",
        "font.sans-serif": ["Calibri", "Carlito", "Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
    })
