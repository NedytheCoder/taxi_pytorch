"""Shared plot styling, so the eda and results notebooks look like one document.

The four categorical hues are the first four slots of a palette validated for
colour vision deficiency: the worst adjacent pair separates by dE 9.1 under
protanopia and 22.9 under normal vision, against targets of 8 and 15. Two of
them sit under 3:1 contrast against the surface, so every chart that uses them
also labels the series directly or facets them into named panels. Identity is
never carried by colour alone.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt

from taxi_demand.aggregate import MODELLED_BOROUGHS

SURFACE = "#fcfcfb"
INK = "#1a1a19"
MUTED = "#6b6a63"
GRID = "#e4e3dd"

# Fixed hue order. A borough keeps its colour in every chart, so filtering a
# panel out never repaints the ones that remain.
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
BOROUGH_COLOURS = dict(zip(MODELLED_BOROUGHS, CATEGORICAL))

# Magnitude, not identity: one hue, light to dark.
SEQUENTIAL = "Blues"

# Raw against cleaned is a two-way comparison, not a ranking.
SOURCE_COLOURS = {"raw": "#2a78d6", "cleaned": "#eb6834"}

# Baselines are the reference the eye should read past, so they take neutral
# greys; the two models under comparison take the first two categorical hues.
# That keeps subject and reference distinguishable by role, not only by hue.
MODEL_COLOURS = {
    "persistence": "#b4b2a8",
    "seasonal_naive": MUTED,
    "ridge_lags": "#3f3e3a",
    "lstm": CATEGORICAL[0],
    "transformer": CATEGORICAL[1],
}

MODEL_LABELS = {
    "persistence": "Persistence",
    "seasonal_naive": "Seasonal naive",
    "ridge_lags": "Ridge on lags",
    "lstm": "LSTM",
    "transformer": "Transformer",
}


def use_house_style():
    """Recessive axes and grid, so the data is the darkest thing on the page."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 1.2,
            "figure.dpi": 110,
            "savefig.bbox": "tight",
        }
    )


def thousands(ax, axis="y"):
    """Comma separators; hourly pickup counts run into five figures."""
    fmt = mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)
