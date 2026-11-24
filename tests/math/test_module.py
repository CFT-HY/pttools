"""Tests for the tables of the public contents of modules."""

import sys
import types
import unittest

from uncertainties import ufloat

from pttools.math.module import (
    public_contents_latex,
    public_contents_latex_table,
    public_contents_unicode,
    public_contents_unicode_table,
)
from pttools.utils.module import caller_module, public_contents, public_contents_table


def create_module() -> types.ModuleType:
    """Create a module with public and private contents."""
    module = types.ModuleType("test_module_contents")
    module.__dict__.update({
        "__all__": ["A", "LONG_NAME", "FLAG", "NAME"],
        "A": 1.6e-12,
        "LONG_NAME": ufloat(-1.5, 0.0123),
        "FLAG": True,
        "NAME": "text",
        "_PRIVATE": 1.0,
    })
    return module


class ModuleTest(unittest.TestCase):
    """Tests for :py:mod:`pttools.utils.module` and :py:mod:`pttools.math.module`."""

    def setUp(self) -> None:
        """Create the test module."""
        self.module: types.ModuleType = create_module()

    @staticmethod
    def test_caller_module() -> None:
        """The module of the caller is found from the call stack."""
        assert caller_module(depth=0) is sys.modules[__name__]
        assert public_contents() == {"ModuleTest": ModuleTest}

    def test_public_contents_table(self) -> None:
        """All the public contents are included in the table."""
        assert list(public_contents(self.module)) == ["A", "LONG_NAME", "FLAG", "NAME"]
        assert public_contents_table(self.module).splitlines() == [
            "| Name        | Value          |",
            "|-------------|----------------|",
            "| `A`         | 1.6e-12        |",
            "| `LONG_NAME` | -1.500+/-0.012 |",
            "| `FLAG`      | True           |",
            "| `NAME`      | text           |",
        ]

    def test_public_contents_latex_table(self) -> None:
        """The numerical values are formatted as a Markdown table with the values in LaTeX."""
        assert public_contents_latex(self.module) == {"A": r"1.6 \cdot 10^{-12}", "LONG_NAME": r"-1.500 \pm 0.012"}
        assert public_contents_latex_table(self.module).splitlines() == [
            "| Name        | Value                |",
            "|-------------|----------------------|",
            r"| `A`         | $1.6 \cdot 10^{-12}$ |",
            r"| `LONG_NAME` | $-1.500 \pm 0.012$   |",
        ]

    def test_public_contents_latex_kwargs(self) -> None:
        """The arguments are passed to as_latex."""
        assert public_contents_latex(self.module, mul=r"\times")["A"] == r"1.6 \times 10^{-12}"

    def test_public_contents_unicode_table(self) -> None:
        """The numerical values are formatted as a Markdown table with the values in Unicode."""
        assert public_contents_unicode(self.module) == {
            "A": "1.6 \u00d7 10\u207b\u00b9\u00b2",
            "LONG_NAME": "\u22121.500 \u00b1 0.012",
        }
        assert public_contents_unicode_table(self.module, minus="-").splitlines() == [
            "| Name        | Value          |",
            "|-------------|----------------|",
            "| `A`         | 1.6 \u00d7 10\u207b\u00b9\u00b2    |",
            "| `LONG_NAME` | -1.500 \u00b1 0.012 |",
        ]


__all__ = ["ModuleTest"]

if __name__ == "__main__":
    unittest.main()
