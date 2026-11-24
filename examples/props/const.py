"""
Constants
=========

Save the constants of :py:mod:`pttools.bubble.const`, :py:mod:`pttools.ssm.const` and :py:mod:`pttools.omgw0.const`
as Markdown tables with the values in LaTeX.
"""

from types import ModuleType

from examples.utils import save_markdown
from pttools.bubble import const as bubble_const
from pttools.math.module import public_contents_latex_table
from pttools.omgw0 import const as omgw0_const
from pttools.ssm import const as ssm_const

#: The modules of the constants and the names of their tables
MODULES: dict[str, ModuleType] = {
    "bubble": bubble_const,
    "ssm": ssm_const,
    "omgw0": omgw0_const,
}


def main() -> dict[str, str]:
    """Save the tables of the constants as ``FIG_DIR/md/const_NAME.md``.

    :return: the tables
    """
    tables = {name: public_contents_latex_table(module) for name, module in MODULES.items()}
    for name, table in tables.items():
        save_markdown(table, f"const_{name}")
    return tables


if __name__ == "__main__":
    main()
