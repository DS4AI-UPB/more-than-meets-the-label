"""Rounding never moves a p across .05 in the tables."""

from rona_outlets.reporting.format import p_value


def test_p_near_threshold_keeps_a_fourth_decimal():
    assert p_value(0.0496) == "0.0496"
    assert p_value(0.0504) == "0.0504"
    assert p_value(0.048, "two") == "0.048"
    assert p_value(0.05) == "0.050"


def test_other_p_values_unchanged():
    assert p_value(0.048) == "0.048"
    assert p_value(0.2) == "0.20"
    assert p_value(0.0004) == "$<0.001$"
