"""The GLEAMS colour scheme: purple and green, shared by the plots, the vignettes
(vignettes/gleams.css) and the pipeline diagram (docs/figures/gleams_pipeline.svg).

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

PURPLE_DARK = "#3D2A6B"
PURPLE = "#6B4FA0"
PURPLE_LIGHT = "#B8A6DA"
PURPLE_PALE = "#EEE9F7"
GREEN_DARK = "#1F6B4C"
GREEN = "#2F9B6A"
GREEN_LIGHT = "#9FD8BD"
GREEN_PALE = "#E8F5EE"
INK = "#222222"
GREY = "#7A7A7A"
GRID = "#E6E3EC"

# order of colours for several series on one plot: alternate hue, step lightness; the
# second four are dashed so that up to eight series stay distinct
SERIES = [PURPLE, GREEN, PURPLE_DARK, GREEN_DARK, "#8E7CC3", "#5DBB8F", PURPLE_LIGHT, GREEN_LIGHT]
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
    })
