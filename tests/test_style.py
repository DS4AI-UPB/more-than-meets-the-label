"""The colour system of the figures (reporting/style.py): exact palette, no earthy tones, fixed meanings, one source."""

import colorsys
import re
from pathlib import Path

import pytest
from matplotlib import colors as mcolors

from rona_outlets.outlets import RELIABLE, UNRELIABLE
from rona_outlets.reporting import style as S

REPORTING = Path(S.__file__).parent


def hsv(c):
    return colorsys.rgb_to_hsv(*mcolors.to_rgb(c))


def earthy(c) -> bool:
    """Brown, tan, beige, sand, khaki, muddy: a warm hue (red-orange to olive-yellow) that is dimmed or greyish."""
    h, s, v = hsv(c)
    return 10 / 360 <= h <= 60 / 360 and (v < 0.85 or s < 0.6)


def test_the_palette_is_exactly_the_brief():
    assert S.CORE == ("#458B73", "#FFEF5F", "#FF8FB7", "#AE75DA", "#465C88", "#B03052")
    assert S.EXTENDED == ("#00AFA0", "#78CDB5", "#FF9B42", "#FF6F61", "#F04F9B", "#8050C8", "#528BDB", "#D83F76")
    assert S.RETRO[:6] == S.CORE and len(set(S.RETRO)) == 14
    assert sorted(S.DISTINCT[:6]) == sorted(S.CORE) and S.DISTINCT[6:] == S.EXTENDED  # core first, then extended
    assert S.PRIMARY == "#458B73" and S.SEQUENTIAL == "viridis"


@pytest.mark.parametrize("c", ["#8B5A2B", "#A0522D", "#D2B48C", "#F5DEB3", "#C9733F", "#F5B48C", "#BDB76B"])
def test_the_earthy_check_catches_brown_tan_beige_and_the_old_apricot(c):
    assert earthy(c)


def test_no_earthy_colour_in_any_palette_or_fixed_meaning():
    used = [*S.RETRO, *S.GROUP_COLOR.values(), *S.GROUP_DARK.values(), *S.ESTIMAND_COLOR.values(), S.BAND,
            S.NO_EFFECT_FILL, S.NO_EFFECT_EDGE]  # fmt: skip
    assert not [c for c in used if earthy(c)]
    for c in (S.INK, S.MUTED, S.FAINT, S.GRID):  # neutrals: cool and nearly grey, never cream or sand
        h, s, _ = hsv(c)
        assert s < 0.35 and not 10 / 360 <= h <= 60 / 360
    cmap = S.diverging()
    assert not [x for x in range(256) if earthy(mcolors.to_hex(cmap(x)))]
    assert min(mcolors.to_rgb(mcolors.to_hex(cmap(0.5)))) > 0.9  # zero is (nearly) white


def test_fixed_meanings_and_redundant_markers():
    assert S.GROUP_COLOR == {RELIABLE: S.BLUE, UNRELIABLE: S.PINK}
    assert S.GROUP_MARKER[RELIABLE] != S.GROUP_MARKER[UNRELIABLE]  # colour is never the only cue
    assert set(S.ESTIMAND_COLOR.values()).isdisjoint(S.GROUP_COLOR.values())  # estimands are not groups


def test_category_colors_are_deterministic_core_first():
    a = S.category_colors(["x", "y", "z"])
    assert a == S.category_colors(["x", "y", "z"]) and list(a.values()) == list(S.DISTINCT[:3])
    many = S.category_colors(range(20))
    assert list(many.values())[:14] == list(S.DISTINCT) and many[14] == many[0]
    assert S.category_colors(["b", "a", "b"]) == {"b": S.DISTINCT[0], "a": S.DISTINCT[1]}


def test_text_on_cells_is_readable():
    norm = mcolors.Normalize(0, 1)
    assert S.text_on("viridis", norm, 0.0) == "white" and S.text_on("viridis", norm, 1.0) == S.INK
    assert S.text_on("viridis", norm, float("nan")) == S.INK


def test_figure_modules_take_every_colour_from_the_style():
    for f in ("figures.py",):
        src = (REPORTING / f).read_text(encoding="utf-8")
        assert not re.findall(r"#[0-9A-Fa-f]{6}\b", src), f
        assert not re.findall(r"cmap=\"(?!viridis)", src), f  # colour maps: SEQUENTIAL or diverging()
