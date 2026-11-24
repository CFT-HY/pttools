"""Tests for the LaTeX and Unicode formatting of floats and floats with uncertainties."""

from fractions import Fraction
import unittest
import warnings

from uncertainties import ufloat

from pttools.math.formatting import as_latex, as_unicode


class FormattingTest(unittest.TestCase):
    """Tests for :py:func:`pttools.math.formatting.as_latex` and :py:func:`pttools.math.formatting.as_unicode`."""

    @staticmethod
    def test_float() -> None:
        """Floats are written positionally within the fixed range and in scientific notation otherwise."""
        assert as_latex(1.6e-12) == r"1.6 \cdot 10^{-12}"
        assert as_unicode(1.6e-12) == "1.6 \u00d7 10\u207b\u00b9\u00b2"
        assert as_latex(-1e-12) == "-10^{-12}"
        assert as_latex(0.00123) == "0.00123"
        assert as_latex(1.5, math_mode=True) == "$1.5$"
        assert as_latex(float("-inf")) == r"-\infty"
        assert as_unicode(-1.5) == "\u22121.5"

    @staticmethod
    def test_none_and_fraction() -> None:
        """None and fractions are also wrapped in the math mode."""
        assert as_latex(None, math_mode=True) == r"$\mathrm{None}$"
        assert as_latex(Fraction(1, 3), math_mode=True) == "$1/3$"
        assert as_unicode(None) == "None"

    @staticmethod
    def test_ufloat() -> None:
        """The digits of a float with an uncertainty are determined by the uncertainty."""
        x = ufloat(6.67430e-11, 1.5e-15)
        assert as_latex(x) == r"(6.67430 \pm 0.00015) \cdot 10^{-11}"
        assert as_unicode(x) == "(6.67430 \u00b1 0.00015) \u00d7 10\u207b\u00b9\u00b9"
        assert as_latex(ufloat(-1.5, 0.0123)) == r"-1.500 \pm 0.012"
        assert as_unicode(ufloat(-1.5, 0.0123)) == "\u22121.500 \u00b1 0.012"
        assert as_latex(ufloat(-1.5, 0.0123), uncertainty_digits=1) == r"-1.50 \pm 0.01"
        assert as_latex(ufloat(1234.0, 56.0)) == r"1234 \pm 56"
        assert as_latex(ufloat(12345.0, 56.0), math_mode=True) == r"$(1.2345 \pm 0.0056) \cdot 10^{4}$"

    @staticmethod
    def test_ufloat_special() -> None:
        """A zero uncertainty is omitted, and non-finite values are formatted separately."""
        with warnings.catch_warnings(action="ignore", category=UserWarning):
            assert as_latex(ufloat(2.0, 0.0)) == "2"
        assert as_latex(ufloat(2.0, float("nan"))) == r"2 \pm \mathrm{NaN}"
        assert as_unicode(ufloat(2.0, float("nan"))) == "2 \u00b1 NaN"


if __name__ == "__main__":
    unittest.main()
