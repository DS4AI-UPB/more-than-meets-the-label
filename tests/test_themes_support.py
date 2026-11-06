"""Every theme is tested when there is something to test: enough articles, in enough outlets of each group."""

import pandas as pd

from rona_outlets.analyses.themes import support, why_untested
from rona_outlets.config import ThemeSettings


def _rows():
    rows = []
    for o in range(5):  # theme 1: 50 articles in 5 reliable and 5 unreliable outlets
        rows += [{"unit": 1, "outlet": f"r{o}", "group": "reliable"}] * 5
        rows += [{"unit": 1, "outlet": f"u{o}", "group": "unreliable"}] * 5
    rows += [{"unit": 2, "outlet": "u0", "group": "unreliable"}] * 40  # theme 2: one outlet
    rows += [{"unit": 3, "outlet": f"r{o}", "group": "reliable"} for o in range(4)]  # theme 3: a handful
    rows += [{"unit": 3, "outlet": f"u{o}", "group": "unreliable"} for o in range(4)]
    return pd.DataFrame(rows)


def test_support_counts_rows_and_outlets_per_group():
    s = support(_rows(), [1, 2, 3, 4])
    assert s.loc[1].tolist() == [50, 5, 5] and s.loc[2].tolist() == [40, 0, 1] and s.loc[4].tolist() == [0, 0, 0]


def test_only_themes_with_enough_articles_and_outlets_are_tested():
    s, t = support(_rows(), [1, 2, 3, 4]), ThemeSettings()
    assert why_untested(s.loc[1], 0.4, t) == ""
    assert "outlets" in why_untested(s.loc[2], 0.3, t)  # 40 articles, all from one outlet
    assert "fewer than 30" in why_untested(s.loc[3], 0.06, t)
    assert why_untested(s.loc[4], 0.0, t) == "no article or mention"
    assert "share" in why_untested(s.loc[1], 0.4, ThemeSettings(min_share=0.5))
