"""The colours and house style of every figure."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import cycle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib import colors as mcolors
from matplotlib import font_manager

from rona_outlets.outlets import RELIABLE, UNRELIABLE

FONTS = Path(__file__).parent / "fonts"

GREEN, YELLOW, PINK, PURPLE, BLUE, RED = "#458B73", "#FFEF5F", "#FF8FB7", "#AE75DA", "#465C88", "#B03052"
TEAL, MINT, ORANGE, CORAL, HOT_PINK, DEEP_PURPLE, BRIGHT_BLUE, RASPBERRY = (
    "#00AFA0",
    "#78CDB5",
    "#FF9B42",
    "#FF6F61",
    "#F04F9B",
    "#8050C8",
    "#528BDB",
    "#D83F76",
)
CORE = (GREEN, YELLOW, PINK, PURPLE, BLUE, RED)
EXTENDED = (TEAL, MINT, ORANGE, CORAL, HOT_PINK, DEEP_PURPLE, BRIGHT_BLUE, RASPBERRY)
RETRO = CORE + EXTENDED
NAMES = dict(
    zip(
        RETRO,
        (
            "green",
            "yellow",
            "pink",
            "purple",
            "blue",
            "red",
            "bright teal",
            "mint",
            "bright orange",
            "coral",
            "hot pink",
            "deep purple",
            "bright blue",
            "raspberry",
        ),
    )
)
DISTINCT = (BLUE, PINK, GREEN, RED, PURPLE, YELLOW) + EXTENDED
PRIMARY = GREEN
SEQUENTIAL = "viridis"

INK, MUTED, FAINT, GRID = "#2D3142", "#6B7080", "#C9CCD5", "#ECEDF1"


def tint(color: str, amount: float) -> str:
    rgb = np.asarray(mcolors.to_rgb(color))
    return mcolors.to_hex(rgb + (1 - rgb) * amount)


def shade(color: str, amount: float) -> str:
    return mcolors.to_hex(np.asarray(mcolors.to_rgb(color)) * (1 - amount))


GROUP_COLOR = {RELIABLE: BLUE, UNRELIABLE: PINK}
GROUP_DARK = {RELIABLE: shade(BLUE, 0.25), UNRELIABLE: RASPBERRY}
GROUP_MARKER = {RELIABLE: "o", UNRELIABLE: "s"}
GROUP_LABEL = {RELIABLE: "established newsroom", UNRELIABLE: "listed outlet"}
ESTIMAND_COLOR = {"typical": GREEN, "pooled": PURPLE}
BAND = "#E3E5EB"
NO_EFFECT_FILL, NO_EFFECT_EDGE = tint(BRIGHT_BLUE, 0.72), BRIGHT_BLUE


def category_colors(categories: Iterable, palette: tuple[str, ...] = DISTINCT) -> dict:
    return dict(zip(dict.fromkeys(categories), cycle(palette)))


def diverging(name: str = "retro_diverging") -> mcolors.Colormap:
    return mcolors.LinearSegmentedColormap.from_list(name, [shade(BLUE, 0.1), BLUE, "#F7F7F9", RED, shade(RED, 0.2)])


def text_on(cmap, norm, value: float) -> str:
    if value is None or not np.isfinite(value):
        return INK
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in plt.get_cmap(cmap)(norm(value))[:3])
    return INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.2 else "white"


def apply_style() -> None:
    for f in FONTS.glob("*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update(
        {
            "font.family": "Nunito",
            "font.size": 8.5,
            "axes.titlesize": 8.5,
            "axes.titlelocation": "left",
            "axes.titlecolor": INK,
            "axes.labelsize": 8,
            "axes.edgecolor": FAINT,
            "axes.labelcolor": MUTED,
            "axes.prop_cycle": cycler(color=list(DISTINCT)),
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linestyle": ":",
            "legend.frameon": False,
            "image.cmap": SEQUENTIAL,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def group_handles(groups: Iterable[str] = (RELIABLE, UNRELIABLE), marker: bool = True) -> list:
    """Legend entries of the two groups (marker and colour, or a colour patch for bars)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    if not marker:
        return [Patch(color=GROUP_COLOR[g], label=GROUP_LABEL[g]) for g in groups]
    return [
        Line2D(
            [],
            [],
            marker=GROUP_MARKER[g],
            color=GROUP_COLOR[g],
            markeredgecolor=GROUP_DARK[g],
            lw=0,
            ms=5,
            label=GROUP_LABEL[g],
        )
        for g in groups
    ]
