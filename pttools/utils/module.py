"""Utilities for working with the contents of modules."""

from inspect import currentframe
from sys import modules
from types import ModuleType
from typing import Any

from tabulate import tabulate

__all__ = ["caller_module", "contents_table", "public_contents", "public_contents_table"]


def caller_module(depth: int = 1) -> ModuleType:
    """Get the module of a function in the call stack.

    :param depth: 1 for the module of the caller of the function that calls this, 2 for the caller of that etc.
    :return: the module
    :raises RuntimeError: if the call stack is not deep enough or the frames are not available
    """
    frame = currentframe()
    for _ in range(depth + 1):
        if frame is None:
            break
        frame = frame.f_back
    if frame is None:
        raise RuntimeError("Could not determine the module of the caller.")
    return modules[frame.f_globals["__name__"]]


def contents_table(contents: dict[str, Any], value_fmt: str = "{}") -> str:
    """Create a Markdown table of names and values.

    :param contents: the names and their values
    :param value_fmt: format string for the values, e.g. ``"${}$"`` for LaTeX
    :return: the table
    """
    return tabulate(
        [(f"`{name}`", value_fmt.format(value)) for name, value in contents.items()],
        headers=("Name", "Value"),
        tablefmt="github",
        disable_numparse=True,
    )


def public_contents(module: ModuleType | None = None) -> dict[str, Any]:
    """Get the public contents of a module, as listed in its ``__all__``.

    :param module: the module, by default the module of the caller
    :return: the public names and their values
    """
    if module is None:
        module = caller_module()
    return {name: getattr(module, name) for name in module.__all__}


def public_contents_table(module: ModuleType | None = None) -> str:
    """Create a Markdown table of the public contents of a module.

    :param module: the module, by default the module of the caller
    :return: the table, see :py:func:`public_contents` for the contents
    """
    return contents_table(public_contents(caller_module() if module is None else module))
