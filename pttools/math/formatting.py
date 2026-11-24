"""Format numbers compactly, and floats as scientific notation in LaTeX and Unicode."""

from fractions import Fraction
import functools
import math
import typing as tp

import numpy as np
import uncertainties

from pttools.type_hints import FloatU, UFloat

__all__ = [
    "UNICODE_MINUS",
    "UNICODE_SUPERSCRIPT",
    "as_latex",
    "as_unicode",
    "compact",
    "decompose_float",
    "decompose_ufloat",
    "trim_zeros",
]

UNICODE_MINUS: str = "\u2212"
UNICODE_SUPERSCRIPT: dict[int, int] = str.maketrans(
    "-+0123456789",
    "\u207b\u207a\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
)


def trim_zeros(s: str, strip_zeros: bool) -> str:
    """Trim zeros from the end of a number."""
    if strip_zeros and "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def compact(value: tp.Any, precision: int = 6) -> str:
    """Format a value compactly, e.g. for printing summaries.

    Floats are formatted with the given number of significant digits,
    strings are quoted, as they may contain e.g. commas, and other values are converted with :py:class:`str`.

    :param value: the value
    :param precision: number of significant digits of floats
    :return: the formatted value
    """
    if isinstance(value, (float, np.floating)):
        return f"{value:.{precision}g}"
    if isinstance(value, (str, np.str_)):
        return repr(str(value))
    return str(value)


def decompose_float(
        x: float,
        precision: int,
        fixed_range: tuple[float, float],
        strip_zeros: bool) -> tuple[str | None, int | None]:
    """Split x into (mantissa_str, exponent).

    exponent is None when the value should be printed as a plain decimal.
    Returns (None, None) for non-finite input.
    """
    if not math.isfinite(x):
        return None, None
    if x == 0.0:  # also normalizes -0.0
        return "0", None

    mant_s, exp_s = f"{x:.{precision}e}".split("e")
    exp = int(exp_s)

    lo, hi = fixed_range
    if lo <= exp <= hi:
        # Same number of significant digits, but written positionally
        return trim_zeros(f"{x:.{max(precision - exp, 0)}f}", strip_zeros), None

    return trim_zeros(mant_s, strip_zeros), exp


def decompose_ufloat(
        x: UFloat,
        fixed_range: tuple[int, int],
        uncertainty_digits: int) -> tuple[str, str, int | None] | None:
    """Split a float with an uncertainty into (nominal_str, std_dev_str, exponent) with a common exponent.

    The number of decimals is chosen so that the uncertainty has ``uncertainty_digits`` significant digits.
    exponent is None when the value should be printed as plain decimals.
    Returns None when the nominal value or the uncertainty is non-finite, or the uncertainty is zero.
    """
    nom, std = x.nominal_value, x.std_dev
    if not (math.isfinite(nom) and math.isfinite(std)) or std == 0:
        return None

    exp10 = math.floor(math.log10(max(abs(nom), std)))
    lo, hi = fixed_range
    exp = None if lo <= exp10 <= hi else exp10
    scale = 10.0 ** (exp or 0)
    decimals = max(uncertainty_digits - 1 - math.floor(math.log10(std / scale)), 0)
    return f"{nom / scale:.{decimals}f}", f"{std / scale:.{decimals}f}", exp


def _latex_float(
        x: float,
        precision: int,
        fixed_range: tuple[int, int],
        mul: str,
        omit_unit_mantissa: bool,
        strip_zeros: bool) -> str:
    """Render a float as LaTeX without the math mode delimiters, see :py:func:`as_latex`."""
    mant, exp = decompose_float(x, precision, fixed_range, strip_zeros)
    if mant is None:
        return r"\mathrm{NaN}" if math.isnan(x) else (r"\infty" if x > 0 else r"-\infty")
    if exp is None:
        return mant
    if omit_unit_mantissa and mant in ("1", "-1"):
        return f"{mant[:-1]}10^{{{exp}}}"
    return f"{mant} {mul} 10^{{{exp}}}"


def as_latex(
        x: FloatU | Fraction | None,
        precision: int = 3,
        fixed_range: tuple[int, int] = (-3, 3),
        mul: str = r"\cdot",
        math_mode: bool = False,
        omit_unit_mantissa: bool = True,
        strip_zeros: bool = True,
        uncertainty_digits: int = 2) -> str:
    r"""Render x as LaTeX, e.g. 1.6e-12 -> r'1.6 \cdot 10^{-12}'.

    A float with an uncertainty is rendered with a common exponent, e.g. r'(1.602 \pm 0.013) \cdot 10^{-12}'.

    :param x: Input value
    :param precision: Significant digits after the leading one
    :param fixed_range: Exponent range printed positionally
    :param mul: Multiplication symbol
    :param math_mode: Wrap the result in $...$
    :param omit_unit_mantissa: Drop a mantissa of exactly 1
    :param strip_zeros: Drop zeros from the end of the mantissa
    :param uncertainty_digits: Significant digits of the uncertainty of a float with an uncertainty,
        which also determines the digits of its nominal value
    """
    fmt = functools.partial(
        _latex_float,
        precision=precision,
        fixed_range=fixed_range,
        mul=mul,
        omit_unit_mantissa=omit_unit_mantissa,
        strip_zeros=strip_zeros,
    )
    if x is None:
        body = r"\mathrm{None}"
    elif isinstance(x, Fraction):
        body = str(x)
    elif isinstance(x, uncertainties.UFloat):
        parts = decompose_ufloat(x, fixed_range, uncertainty_digits)
        if parts is None:
            body = fmt(x.nominal_value)
            if x.std_dev != 0:
                body += rf" \pm {fmt(x.std_dev)}"
        else:
            nom, std, exp = parts
            body = rf"{nom} \pm {std}" if exp is None else rf"({nom} \pm {std}) {mul} 10^{{{exp}}}"
    else:
        body = fmt(x)
    return f"${body}$" if math_mode else body


def _unicode_float(
        x: float,
        precision: int,
        fixed_range: tuple[int, int],
        minus: str,
        mul: str,
        omit_unit_mantissa: bool,
        strip_zeros: bool) -> str:
    """Render a float as a Unicode string, see :py:func:`as_unicode`."""
    mant, exp = decompose_float(x, precision, fixed_range, strip_zeros)
    if mant is None:
        return "NaN" if math.isnan(x) else ("\u221e" if x > 0 else f"{minus}\u221e")

    mant = mant.replace("-", minus)
    if exp is None:
        return mant

    sup = str(exp).translate(UNICODE_SUPERSCRIPT)
    if omit_unit_mantissa and mant in ("1", f"{minus}1"):
        return f"{mant[:-1]}10{sup}"
    return f"{mant} {mul} 10{sup}"


def as_unicode(
        x: FloatU | Fraction | None,
        precision: int = 3,
        fixed_range: tuple[int, int] = (-3, 3),
        minus: str = UNICODE_MINUS,
        mul: str = "\u00d7",
        omit_unit_mantissa: bool = True,
        strip_zeros: bool = True,
        uncertainty_digits: int = 2) -> str:
    """Render x as a Unicode string, e.g. 1.6e-12 -> '1.6 \u00d7 10\u207b\u00b9\u00b2'.

    A float with an uncertainty is rendered with a common exponent,
    e.g. '(1.602 \u00b1 0.013) \u00d7 10\u207b\u00b9\u00b2'.

    :param x: Input value
    :param precision: Significant digits after the leading one
    :param fixed_range: Exponent range printed positionally
    :param minus: Sign used for the mantissa: '\u2212' (U+2212) is typographically correct and the default.
        Replace with the ASCII '-' if it doesn't render properly.
        The exponent always uses U+207B, since that is the only superscript minus available.
    :param mul: Multiplication symbol
    :param omit_unit_mantissa: Drop a mantissa of exactly 1
    :param strip_zeros: Drop zeros from the end of the mantissa
    :param uncertainty_digits: Significant digits of the uncertainty of a float with an uncertainty,
        which also determines the digits of its nominal value
    """
    fmt = functools.partial(
        _unicode_float,
        precision=precision,
        fixed_range=fixed_range,
        minus=minus,
        mul=mul,
        omit_unit_mantissa=omit_unit_mantissa,
        strip_zeros=strip_zeros,
    )
    if x is None:
        return "None"
    if isinstance(x, Fraction):
        return str(x)
    if isinstance(x, uncertainties.UFloat):
        parts = decompose_ufloat(x, fixed_range, uncertainty_digits)
        if parts is None:
            nom = fmt(x.nominal_value)
            return nom if x.std_dev == 0 else f"{nom} \u00b1 {fmt(x.std_dev)}"
        nom, std, exp = parts
        body = f"{nom.replace('-', minus)} \u00b1 {std}"
        return body if exp is None else f"({body}) {mul} 10{str(exp).translate(UNICODE_SUPERSCRIPT)}"
    return fmt(x)


if __name__ == "__main__":
    vals = [1.602176634e-19, -3.14159e12, 6.674e-11, 1e-12, -1e-12,
            0.0, -0.0, 42.0, 0.00123, 9.999e-13, 1.5, float("nan"),
            float("inf"), float("-inf"),
            uncertainties.ufloat(6.67430e-11, 1.5e-15), uncertainties.ufloat(-1.5, 0.0123),
            uncertainties.ufloat(2.0, 0.0), uncertainties.ufloat(2.0, float("nan"))]
    for v in vals:
        print(f"{v!r:>24}   {as_latex(v):<36} {as_unicode(v)}")
