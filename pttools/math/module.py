"""Formatting the numerical contents of modules, e.g. the values of constants, as LaTeX or Unicode."""

from collections.abc import Callable
import numbers
from types import ModuleType
import typing as tp

import uncertainties

from pttools.math.formatting import as_latex, as_unicode
from pttools.utils.module import caller_module, contents_table, public_contents

__all__ = [
    "public_contents_latex",
    "public_contents_latex_table",
    "public_contents_unicode",
    "public_contents_unicode_table",
]


def _formatted(module: ModuleType, fmt: Callable[..., str], **kwargs: tp.Any) -> dict[str, str]:
    """Format the public numerical contents of a module.

    Only real numbers and floats with uncertainties are included, and other values such as booleans are omitted.
    """
    return {
        name: fmt(value, **kwargs)
        for name, value in public_contents(module).items()
        if isinstance(value, (numbers.Real, uncertainties.UFloat)) and not isinstance(value, bool)
    }


def public_contents_latex(module: ModuleType | None = None, **kwargs: tp.Any) -> dict[str, str]:
    """Get the public numerical contents of a module, with the values formatted as LaTeX.

    Only real numbers and floats with uncertainties are included, and other values such as booleans are omitted.

    :param module: the module, by default the module of the caller
    :param kwargs: arguments for :py:func:`pttools.math.formatting.as_latex`
    :return: the public names and their values as LaTeX without the math mode delimiters
    """
    return _formatted(caller_module() if module is None else module, as_latex, **kwargs)


def public_contents_latex_table(module: ModuleType | None = None, **kwargs: tp.Any) -> str:
    """Create a Markdown table of the public numerical contents of a module, with the values in LaTeX.

    :param module: the module, by default the module of the caller
    :param kwargs: arguments for :py:func:`pttools.math.formatting.as_latex`
    :return: the table, see :py:func:`public_contents_latex` for the contents
    """
    return contents_table(public_contents_latex(caller_module() if module is None else module, **kwargs), "${}$")


def public_contents_unicode(module: ModuleType | None = None, **kwargs: tp.Any) -> dict[str, str]:
    """Get the public numerical contents of a module, with the values formatted as Unicode strings.

    Only real numbers and floats with uncertainties are included, and other values such as booleans are omitted.

    :param module: the module, by default the module of the caller
    :param kwargs: arguments for :py:func:`pttools.math.formatting.as_unicode`
    :return: the public names and their values as Unicode strings
    """
    return _formatted(caller_module() if module is None else module, as_unicode, **kwargs)


def public_contents_unicode_table(module: ModuleType | None = None, **kwargs: tp.Any) -> str:
    """Create a Markdown table of the public numerical contents of a module, with the values as Unicode strings.

    :param module: the module, by default the module of the caller
    :param kwargs: arguments for :py:func:`pttools.math.formatting.as_unicode`
    :return: the table, see :py:func:`public_contents_unicode` for the contents
    """
    return contents_table(public_contents_unicode(caller_module() if module is None else module, **kwargs))
