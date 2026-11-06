"""The robustness checks adjust within the families of the main tables (Table 4: every macro-category; Table 5:
the substantive ones)."""

import numpy as np
import pandas as pd

from rona_outlets.analyses.robustness import holm_by_measure


def test_tone_family_leaves_out_the_residual_unit():
    t = pd.DataFrame(
        {
            "unit": ["A", "B", "OTHER"] * 2,
            "measure": ["article share"] * 3 + ["negative share"] * 3,
            "p": [0.01, 0.02, 0.03, 0.01, 0.02, 0.03],
        }
    )
    holm_by_measure(t, "p", "p_holm", frozenset({"OTHER"}))
    topics = t[t["measure"] == "article share"]["p_holm"].to_numpy()
    tone = t[t["measure"] == "negative share"]["p_holm"].to_numpy()
    assert np.allclose(topics, [0.03, 0.04, 0.04])  # three units in the family
    assert np.allclose(tone[:2], [0.02, 0.02])  # two: the residual unit is not tested for tone
    assert np.isnan(tone[2])


def test_without_residual_every_unit_is_in_the_family():
    t = pd.DataFrame({"unit": ["A", "B"], "measure": ["negative share"] * 2, "p": [0.01, 0.04]})
    holm_by_measure(t, "p", "p_holm")
    assert np.allclose(t["p_holm"], [0.02, 0.04])
