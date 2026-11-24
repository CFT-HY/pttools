"""
Configuration file for the Sphinx documentation builder.

For the full list of built-in configuration values, see the documentation:
https://www.sphinx-doc.org/en/master/usage/configuration.html
"""

# The imports have to be after the sys.path manipulation below.
# ruff: noqa: E402

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use Path.resolve to make it absolute, like shown here.

from datetime import date
import logging
from pathlib import Path
import re
import sys
import typing as tp

from matplotlib.animation import FFMpegWriter

# import plotly.io as pio
from sphinx_gallery.sorting import ExplicitOrder

DOCS_DIR: Path = Path(__file__).resolve().parent
REPO_DIR: Path = DOCS_DIR.parent
EXAMPLES_DIR: Path = REPO_DIR / "examples"
TESTS_DIR: Path = REPO_DIR / "tests"
sys.path.insert(0, str(REPO_DIR))

from pttools.docs.intersphinx import INTERSPHINX_MAPPING, IntersphinxMapping
from pttools.docs.links import EXTLINKS, LINKCHECK_ALLOWED_REDIRECTS, ExtLinks
from pttools.docs.setup import (
    BUILD_TIMEOUT_READ_THE_DOCS,
    pre_setup,
    setup_sphinx,
    setup_sphinx_logging,
    start_watchdog,
)
from pttools.logging import setup_logging
from pttools.speedup.options import MAX_WORKERS_DEFAULT
from pttools.utils.system import IS_GITHUB_ACTIONS, IS_READ_THE_DOCS, PTTOOLS_DIR, pttools_version

setup_logging()
logger: logging.Logger = logging.getLogger(__name__)
# The Sphinx output is saved to logs/sphinx_TIMESTAMP.log. See also pttools/docs/lint.py.
setup_sphinx_logging()
if IS_READ_THE_DOCS:
    # Read the Docs discards the output of a build step that exceeds the time limit of the build.
    # The watchdog stops a hanging build step before that, so that its output and stack traces are shown in the log.
    start_watchdog(BUILD_TIMEOUT_READ_THE_DOCS)

#: The packages of this repository, which are documented in this documentation.
#: Sphinx-Gallery creates hyperlinks from the examples and mini-galleries for the objects of these packages.
DOC_MODULES: tuple[str, ...] = ("docs", "examples", "pttools", "tests")
pre_setup(doc_modules=DOC_MODULES)

# Create a directory for static files to avoid a warning when building.
(DOCS_DIR / "_static").mkdir(parents=True, exist_ok=True)

# -- Project information -----------------------------------------------------

project = "PTtools"
file: tp.IO[tp.Any]
with (REPO_DIR / "AUTHORS").open() as file:
    _authors = file.read().splitlines()
author = f"{', '.join(_authors[:-1])} & {_authors[-1]}"
copyright = f"2015-{date.today().year}, {author}"
version: str = pttools_version()
release = version


# -- General configuration ---------------------------------------------------

setup = setup_sphinx

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "matplotlib.sphinxext.plot_directive",
    # Automatic documentation for Python code
    "sphinx.ext.apidoc",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    # "sphinx_autodoc_typehints",
    # Automatic labeling for documentation sections
    "sphinx.ext.autosectionlabel",
    # External links
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",
    # Mathematics rendering
    "sphinx.ext.mathjax",
    "sphinx_gallery.gen_gallery",
    "sphinx_math_dollar",
    # Markdown support can be enabled by uncommenting the line below.
    # https://docs.readthedocs.io/en/stable/intro/getting-started-with-sphinx.html#using-markdown-with-sphinx
    # "myst_parser"
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = [
    '_build', 'Thumbs.db', '.DS_Store',
    # Apidoc generates a table of contents file for each package,
    # but the packages are included in the main toctree directly.
    'gen_modules/*/modules.rst',
]

suppress_warnings = [
    # Automatic section labeling produces duplicated labels. This silences the warnings from those.
    # https://github.com/sphinx-doc/sphinx/issues/7728
    # https://github.com/sphinx-doc/sphinx/issues/7697
    "autosectionlabel.*",
]

# Warn about all the references whose target is not found, which would otherwise be rendered without a link.
# As the documentation is built with --fail-on-warning, these warnings fail the build.
# This can be disabled with "-D nitpicky=0", e.g. with ./lint.sh --no-nitpicky.
nitpicky = True
# References whose target is not found, which are ignored in the nitpicky mode.
nitpick_ignore_regex = [
    # yappi has no Sphinx documentation, see pttools.docs.intersphinx.
    ("py:.*", r"yappi\..*"),
    # The type parameters of generic functions and classes, e.g. T2 of def f[T2: float](x: T2) -> T2,
    # are not documented as objects. A ParamSpec P is referred to as typing.P.
    ("py:.*", r"(typing\.)?[A-Z]\d?"),
    # These are not documented in the intersphinx inventories of these projects, or they have no inventory.
    ("py:.*", r"(dash|docutils)(\..*)?"),
    ("py:.*", r"numba\.extending\.overload"),
    ("py:.*", r"numba\.core\.(registry\.CPUDispatcher|types\.misc\.CPointer|typing\.templates\.Signature)"),
    ("py:.*", r"platform\.uname_result"),
    ("py:.*", r"uncertainties\.core\.AffineScalarFunc"),
    ("py:.*", r"sphinx\.ext\.autodoc\..*Options"),
    ("py:mod", r"uncertainties\.(umath|unumpy)"),
]


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
# html_theme = 'alabaster'
html_theme = "sphinx_rtd_theme"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']


# -- LaTeX -------------------------------------------------------------------

# For Unicode support
latex_engine = "xelatex"


# -- Math --------------------------------------------------------------------

# This may not work unless changed to "mathjax_config", but that gives warnings with MathJax 3
mathjax3_config = {
    'tex2jax': {
        'inlineMath': [["\\(", "\\)"]],
        'displayMath': [["\\[", "\\]"]],
    },
}


# -- Apidoc  -----------------------------------------------------------------
#: Line that marks the main part of an example, which is not run when the example is imported
MAIN_GUARD: re.Pattern[str] = re.compile(r"^if __name__ == [\"']__main__[\"']", re.MULTILINE)
#: The examples that have a main guard but are not documented as modules,
#: since they do their computations outside the main guard
UNDOCUMENTED_EXAMPLES: frozenset[Path] = frozenset({
    # This consists of notebook-style sections, which are run at the module level.
    EXAMPLES_DIR / "standard_model" / "standard_model.py",
})
#: The examples that are documented also as modules, so that their objects can be referred to.
#: Only the examples that have a main guard are included, since autodoc imports the modules,
#: and the code outside the main guard is therefore run.
DOCUMENTED_EXAMPLES: tuple[Path, ...] = tuple(
    path for path in sorted(EXAMPLES_DIR.glob("*/*.py"))
    if path.name != "__init__.py" and path not in UNDOCUMENTED_EXAMPLES
    and MAIN_GUARD.search(path.read_text(encoding="utf-8"))
)
#: The Python files of the example directories that are excluded from the module documentation,
#: i.e. everything except the documented examples and the __init__.py files of the packages,
#: which contain only docstrings.
#: Apidoc documents only the Python files, and the other files, such as the __pycache__ directories
#: and the outputs of the examples, are not listed, since they are created by the build.
#: Otherwise, the list and therefore apidoc_modules would change after the first build,
#: and Sphinx would read all the sources again in the next build, e.g. for another output format.
EXCLUDED_EXAMPLES: list[str] = [
    str(path) for path in sorted(EXAMPLES_DIR.glob("*/*.py"))
    if path not in DOCUMENTED_EXAMPLES and path.name != "__init__.py"
]

apidoc_modules = [
    {
        "path": str(PTTOOLS_DIR),
        "destination": "gen_modules/pttools"
    },
    {
        # Only the utilities and DOCUMENTED_EXAMPLES are documented,
        # since importing the examples without a main guard for autodoc would run them a second time.
        "path": str(EXAMPLES_DIR),
        "destination": "gen_modules/examples",
        "exclude_patterns": EXCLUDED_EXAMPLES
    },
    {
        "path": str(TESTS_DIR),
        "destination": "gen_modules/tests"
    },
    # {
    #     # This file is excluded, since importing it for autodoc would run it a second time.
    #     # The figure scripts are excluded, as they are already included with the plot directive.
    #     "path": str(DOCS_DIR),
    #     "destination": "gen_modules/docs",
    #     "exclude_patterns": [str(DOCS_DIR / "conf.py"), str(DOCS_DIR / "fig")]
    # }
]
# apidoc_max_depth = 6
apidoc_module_first = True
apidoc_separate_modules = True

# -- Autodoc -----------------------------------------------------------------

autodoc_default_options = {
    # This would result in duplicate class descriptions when using a template.
    # "members": True,
    # The packages re-export the members of their submodules with __all__.
    # Document them only in the submodules to avoid duplicate cross-reference targets.
    "ignore-module-all": True,
    "show-inheritance": True,
    "undoc-members": True,
}
autoclass_content = "both"
autodoc_preserve_defaults = True
autodoc_typehints = "description"
#: The packages whose names imported only for type checking are defined for evaluating the type hints,
#: see :py:func:`pttools.docs.typehints.define_type_checking_imports`.
#: The tests are not in the default, as they are not installed with PTtools.
type_checking_packages = ("pttools", "tests")


# def skip(app, what, name, obj, would_skip, options):
#     """Enabling the documentation of __init__ functions
#     https://stackoverflow.com/a/5599712/
#     """
#     if name == "__init__":
#         return False
#     return would_skip
#
#
# def setup(app):
#     app.connect("autodoc-skip-member", skip)


# -- Type hints -----------------------------------------------------------------

# always_document_param_types = True
# always_use_bars_union = True  # This is the default on Python 3.14 ->
# typehints_defaults = "braces"


# -- Other -------------------------------------------------------------------

# Sphinx requires base URLs and caption strings to contain exactly one "%s",
# and all other "%" need to be escaped as "%%".
extlinks: ExtLinks = EXTLINKS
extlinks_detect_hardcoded_links: bool = True
intersphinx_mapping: IntersphinxMapping = INTERSPHINX_MAPPING
# Without a timeout, a server that stops responding would make the build hang
# until the time limit of the CI or Read the Docs.
intersphinx_timeout: float = 30
linkcheck_allowed_redirects: dict[str, str] = LINKCHECK_ALLOWED_REDIRECTS
# The authentication info could be set up to work on the CI build
# https://docs.github.com/en/actions/reference/authentication-in-a-workflow
# linkcheck_auth = []
linkcheck_ignore: list[str] = [
    # These websites don't allow crawlers
    # r"https://academic\.oup\.com/book/",
    r"https://link\.aps\.org/",
    r"https://www\.aka\.fi/",
    r"https://www\.intel\.com/",
    # The private Bitbucket repos will also return 404 without authentication
    r"https://bitbucket\.org/cgowling/pttools_omgw0_addons/",
    r"https://bitbucket\.org/hindmars/sound-shell-model/",
    # These links redirect to sites that do not allow crawlers
    r"https://doi\.org/10\.1086/344402",
    r"https://doi\.org/10\.1093/acprof:oso/9780198528906\.001\.0001",
    # The anchors are valid but not detected by Sphinx.
    r"https://github\.com/scipy/scipy/blob/v1\.8\.0/scipy/interpolate/fitpack/",
    r"https://[^/]+\.stackexchange\.com/",
    r"https://stackoverflow\.com/",
]
if IS_GITHUB_ACTIONS:
    linkcheck_ignore += [
        r"https://akareport\.aka\.fi/ibi_apps/WFServlet",
        r"https://gtr\.ukri\.org/",
        r"https://stfc\.ukri\.org/",
    ]

linkcheck_retries = 5
# Timeout had to be increased from 5 to prevent errors with slow ArXiv links
linkcheck_timeout = 20
linkcheck_workers = 10

# pio.renderers.default = "sphinx_gallery"
# pio.renderers.default = "sphinx_gallery_png"

# show_memory = IS_GITHUB_ACTIONS
#: Whether Sphinx-Gallery measures the peak memory usage of the examples.
#: This prevents running the examples in parallel. On Read the Docs, the build has only 2 cores and a time limit,
#: and the examples use only one of the cores most of the time. Therefore, the examples are run in parallel there,
#: without measuring the memory usage. The fluid reference data is loaded or generated before the examples
#: by :func:`pttools.docs.setup.load_fluid_reference`, so that the parallel examples don't generate it simultaneously.
show_memory = not IS_READ_THE_DOCS

sphinx_gallery_conf = {
    "backreferences_dir": "gen_modules/backreferences",
    "compress_images": ("images", "thumbnails"),
    "doc_module": DOC_MODULES,
    "examples_dirs": str(EXAMPLES_DIR),
    "filename_pattern": ".*",
    "gallery_dirs": "auto_examples",
    "ignore_pattern": r"(__init__\.py|utils\.py|p_s_scan_dev\.py|droplet|standard_model|entropy|reverse)",
    # "image_scrapers": ("matplotlib", "plotly.io._sg_scraper.plotly_sg_scraper"),
    "image_srcset": ["2x"],
    # "line_numbers": True,
    "matplotlib_animations": (True, "mp4"),
    # Parallelism cannot be enabled simultaneously with "show_memory".
    # It may also produce errors with some IDEs:
    # https://stackoverflow.com/questions/31080829/python-error-io-unsupportedoperation-fileno
    # The examples are run with all the available cores, although the number of parallel Sphinx processes
    # is limited in the Makefile, which Sphinx-Gallery would otherwise use.
    # Sphinx-Gallery parallelizes only within each gallery subdirectory, and waits for all the examples
    # of a subdirectory to finish before starting the next one. Therefore, the build of each subdirectory
    # takes at least as long as its slowest example.
    "parallel": False if show_memory else MAX_WORKERS_DEFAULT,
    # This has to be set in order to avoid a warning when disabling it with a command line option.
    # https://sphinx-gallery.github.io/stable/configuration.html#building-without-executing-examples
    "plot_gallery": "True",
    # By default, Sphinx-Gallery refers to the objects by the shortest name with which they are accessible,
    # e.g. "pttools.models.BagModel", but Sphinx documents them by the module in which they are defined,
    # e.g. "pttools.models.bag.BagModel". Without this, the hyperlinks from the examples to the API documentation
    # cannot be resolved, and the backreferences, that the mini-galleries are based on, are stored under names
    # that don't correspond to the documented objects.
    "prefer_full_module": {rf"^{module}\." for module in DOC_MODULES},
    # The None values mean that the objects are documented in this documentation instead of an external one.
    "reference_url": dict.fromkeys(DOC_MODULES),
    # Ensure that logging is configured for all examples, so that their log messages have the same format.
    # The functions are given as strings, since the configuration has to be picklable.
    # On Read the Docs, the watchdog stops an example that hangs, and prints its stack traces.
    "reset_modules": (
        "matplotlib",
        "seaborn",
        "pttools.docs.setup.setup_example_logging",
        "pttools.docs.setup.example_watchdog",
    ),
    # The watchdog has to be started before and cancelled after each example.
    "reset_modules_order": "both",
    # "run_stale_examples": True
    "show_api_usage": True,
    "show_memory": show_memory,
    "subsection_order": ExplicitOrder([
        "../examples/basic",
        "../examples/const_cs",
        "../examples/dataset",
        # "../examples/standard_model",
        "../examples/props",
        # "../examples/entropy",
        "../examples/solvers",
        "../examples/low_k",
        "../examples/lattice",
        "../examples/gksvdv",
        # "../examples/reverse",
        # "*"
        "../examples/docs",
    ])
}
autosummary_generate = True

if not FFMpegWriter.isAvailable():
    logger.error("FFmpeg is not available. Animations will not be rendered in the documentation.")

# numpydoc_show_class_members = False
