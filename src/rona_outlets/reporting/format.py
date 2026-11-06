"""Number formatting for LaTeX tables."""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal


def is_missing(x) -> bool:
    try:
        return x is None or (isinstance(x, float) and math.isnan(x)) or (isinstance(x, str) and not x.strip())
    except TypeError:
        return False


def rnd(x: float, digits: int) -> str:
    q = Decimal(1).scaleb(-digits)
    return str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def num(x, digits: int = 2, lead_zero: bool = True, thousands: bool = False, missing: str = "--") -> str:
    if is_missing(x):
        return missing
    if isinstance(x, float) and math.isinf(x):
        return "$>$max" if x > 0 else "$<$min"
    s = rnd(abs(float(x)), digits)
    if thousands:
        whole, _, frac = s.partition(".")
        s = f"{int(whole):,}" + (f".{frac}" if frac else "")
    # lead_zero is kept for compatibility; every number now keeps its leading zero (0.05, not .05)
    negative = float(x) < 0 and float(s.replace(",", "")) != 0
    return f"$-{s}$" if negative else s


def integer(x, missing: str = "--") -> str:
    return missing if is_missing(x) else f"{int(rnd(float(x), 0).split('.')[0]):,}"


def pct(x, digits: int = 1, missing: str = "--") -> str:
    return missing if is_missing(x) else num(100 * float(x), digits)


def p_value(p, style: str = "adaptive", missing: str = "--") -> str:
    """p with a leading zero: '$<0.001$'; 'adaptive' gives three decimals below 0.10 and two above; 'two' always two."""
    if is_missing(p):
        return missing
    p = float(p)
    if p < 0.001 and style == "adaptive":
        return "$<0.001$"
    if p < 0.005 and style == "two":
        return "$<0.01$"
    digits = 3 if (style == "adaptive" and p < 0.10) else 2
    s = rnd(p, digits)
    while float(s) == 0.05 and abs(p - 0.05) >= 5e-5 and digits < 4:
        digits += 1
        s = rnd(p, digits)
    if s.startswith("1"):
        return "1.00"
    return s


def tex_escape(s) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
    )


def row(cells) -> str:
    return " & ".join(cells) + r" \\"
