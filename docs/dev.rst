For developers
==============

Setting up the development environment
--------------------------------------
Install the dependencies with ``uv sync --all-extras``,
and enable the Git hooks with ``uv run prek install``.
The hooks are managed with `prek <https://github.com/j178/prek>`_ and configured in ``prek.toml``.
The pre-commit hooks run the same checks as the fast lint ``./lint.sh --fast``
(``pyrefly check``, ``pyrefly coverage check`` and ``ruff check``) in parallel on the staged changes,
and block the commit if any of them fails.
They also fix trailing whitespace, missing newlines at the end of files and mixed line endings,
check the syntax of JSON, TOML and YAML files,
and check for large files and for the consistency of shebangs and executable bits.
If ``CITATION.cff`` is changed, they also validate it with ``cffconvert --validate``.

Developing a new feature
------------------------
Create a new feature branch in the repo.
If you don't have permissions to create a branch in the repo,
you can either request the permissions or create a fork.
Feature branches and forks can be merged without squashing.


Developing a hotfix
-------------------
Small bugfixes and improvements can be done in a separate hotfix branch.
This branch should be merged to main without squashing.


Creating a new release
----------------------
- Update the PTtools version number in
    - CITATION.cff (update also the release date)
    - codemeta.json (update also the release date in the dateModified field)
    - pyproject.toml
- Ensure that the unit tests pass and that the documentation is generated successfully
- Check these for warnings, errors and unnecessary log output and fix them if necessary
    - Unit test logs
    - Documentation logs
    - Ruff logs
    - Pyrefly logs
- Create a release on GitHub with a new version tag of the form ``vX.Y.Z``.
  The push of the tag runs the CI workflow, which publishes the package to PyPI,
  the Docker image to Docker Hub and the GitHub Container registry,
  and the repository to the Software Heritage archive, once all the other CI jobs have passed.


Updating Python version requirements
------------------------------------
When updating the Python version requirements,
update the version numbers in:

- .github/workflows/\*.yml
- .python-version
- .readthedocs.yaml
- Dockerfile
- environment.yml
- pyproject.toml

Then regenerate the lock file with ``uv lock`` and commit the updated ``uv.lock``.


Updating dependencies
---------------------
The dependencies are declared in ``pyproject.toml``,
and the exact versions used for development, testing and the documentation builds are pinned in ``uv.lock``.

- Add a dependency with ``uv add PACKAGE``,
  or ``uv add --group dev PACKAGE`` / ``uv add --group docs PACKAGE`` for the development and documentation tools.
- Upgrade all dependencies to the newest versions allowed by ``pyproject.toml`` with ``uv lock --upgrade``,
  or a single package with ``uv lock --upgrade-package PACKAGE``.
- Run the unit tests after upgrading, and commit the updated ``uv.lock``.
- When updating the versions in ``pyproject.toml``, also update ``environment.yml``.


Numba caching
-------------
Numba-jitted functions are cached on disk when ``NUMBA_ENABLE_CACHE`` is enabled.
The cache key of a compiled function consists of the Numba types of its arguments.
Anything in those types that differs between processes results in a different cache key on every run,
which prevents the cache from ever hitting and makes the cache files grow without bound.
Integers and floats are safe, but the following are not.

- Jitted functions should not be given other jitted functions as arguments,
  since the Numba type of such an argument is tied to the identity of the dispatcher object,
  which is created anew in every process.
  Give them the address of a cfunc instead, as is done with
  ``cs2_ptr`` (see ``pttools.bubble.cs2``) and ``df_dtau_ptr``.
- Pointers should not be used as default values of jitted functions,
  since Numba treats an omitted argument as a compile-time constant,
  and includes its value in the type of that argument.
- Pointers should not be read from module-level variables within jitted functions either.
  Their values are not a part of the cache key,
  and therefore the cached machine code would contain an address from a previous process.
- Cached functions that call ``parallel=True`` functions need the Numba threading layer to be launched
  before their machine code can be loaded from the cache.
  Numba tracks this with ``reload_init``, but loses it for callees that were themselves loaded from the cache.
  PTtools works around this in ``pttools.speedup.numba_fixes``.
  Without the workaround, a function compiled in a process that loaded a parallel callee from the cache
  crashes the next process that loads it from the cache: with a segmentation fault on Linux,
  and with ``Fatal Python error: Aborted`` from LLVM on macOS.

The $c_s^2$ functions of the models and the differential equations of the fluid profiles based on them
are created dynamically, and therefore they cannot be cached on disk:
their cache keys would include the Numba dispatcher objects they capture,
and those are identified by a random UUID that differs between processes.
Instead, they are compiled once per process and per model,
and ``ConstCSModel`` shares them between all models with the same sound speeds
(see ``pttools.models.const_cs.const_cs_funcs``).
Each worker process of a process pool therefore compiles them once for each distinct set of sound speeds,
and models that are pickled to the workers reuse the functions compiled there.


Nightly runs
------------
The ``uv run python -m pttools.docs.nightly --run`` command runs the nightly run for multiple repositories in sequence,
so that they don't compete for resources.
By default, these are PTtools, PTPlot, phd-research and ptplot-pttools-paper, in this order,
the latter three if they exist in ``../PTPlot``, ``../phd-research`` and ``../ptplot-pttools-paper``
relative to the PTtools repository.
Other repositories can be selected by giving their paths with ``--repo``, which can be given multiple times.
The nightly run is run for each repository even if it fails for the previous ones,
and the outputs of each repository are saved in that repository.
The script :mod:`pttools.docs.nightly` is run with ``uv run`` in the virtualenv of PTtools,
so that it can use the utilities of PTtools, such as :mod:`pttools.utils.cron` and :mod:`pttools.utils.process`.
In other directories than that of PTtools, it's run with ``uv run --project /REPO_PATH python -m pttools.docs.nightly``,
where ``REPO_PATH`` is the path to the PTtools repository.
The steps of each repository are run with ``uv run --frozen --project`` in the virtualenv of that repository.
The virtualenv of PTtools is removed from their environment, i.e. ``$VIRTUAL_ENV`` and its ``bin`` directory in ``$PATH``,
so that e.g. the steps of PTPlot see only the virtualenv of PTPlot, see :func:`pttools.utils.uv.env_without_venv`.

For each repository, the nightly run runs the unit tests, builds the documentation
(which also runs the examples) and the wheel,
and archives the results to ``./docs/nightly/name_nightly_YYYY-MM-DD.tar.xz``,
where ``name`` is the name of the repository directory in lower case,
e.g. ``pttools_nightly_YYYY-MM-DD.tar.xz``, ``ptplot_nightly_YYYY-MM-DD.tar.xz`` or ``phd-research_nightly_YYYY-MM-DD.tar.xz``.
The archive is compressed with the ``xz`` command using all CPU cores.
Before archiving, the PNG files of the documentation build and of the figure directory are optimized losslessly
with `OptiPNG <https://optipng.sourceforge.net/>`_ at its highest optimization level ``-o7``, if ``optipng`` is installed.
OptiPNG uses only one CPU core, so one ``optipng`` process is run per physical CPU core
(counted from ``/sys``, or with psutil if that is not available, and otherwise per logical CPU),
and identical files, such as the copies of a figure in the HTML and EPUB builds, are optimized only once.
The time spent and the total sizes of the PNG files and of the directories before and after the optimization are logged.
The documentation is built to ``./docs/nightly/_build`` instead of the default ``./docs/_build``,
and the wheel to ``./docs/nightly/dist``. These directories are cleaned at the start of the run.
The examples save their figures to ``./docs/nightly/fig/fig_YYYY-MM-DD`` instead of the default ``./examples/fig``.
The figure directory is set with the ``NAME_FIG_DIR`` environment variable,
where ``NAME`` is the name of the repository directory in upper case, with other characters than letters, digits and underscores replaced by underscores,
i.e. ``PTTOOLS_FIG_DIR`` for PTtools, ``PTPLOT_FIG_DIR`` for PTPlot and ``PHD_RESEARCH_FIG_DIR`` for phd-research.
In phd-research, the calculations save their outputs to the subdirectory of the figure directory
that corresponds to their directory in ``./calculations``, instead of the default ``output`` directory next to them.
It can also be used to change the figure directory when running the examples or building the documentation manually.
The archive contains the build directory as ``_build``, the figure directory as ``fig``,
the wheel directory as ``dist`` and a copy of the log of the run.
The completion of the run is logged before archiving, so that the archived log includes it,
and the creation of the archive is logged afterwards only to the log file.
The HDF5 files ``*.h5`` are left out of the archive to save space, but their checksum files ``*.h5.sha256`` are included.
If an archive of the same day already exists, a suffix ``_2``, ``_3`` etc. is added to the filename.

A LaTeX repository, which has a ``Makefile`` and ``main.tex`` in its root, such as ptplot-pttools-paper,
has no unit tests, documentation or wheel. For it, the nightly run instead builds the document with ``make all``
and copies the resulting ``main.pdf`` to ``./nightly/name_YYYY-MM-DD.pdf`` of the repository,
where ``name`` is the name of the repository directory in lower case, e.g. ``ptplot-pttools-paper_YYYY-MM-DD.pdf``,
with a suffix ``_2``, ``_3`` etc. if a PDF of the same day already exists.

The run of each repository logs to ``./logs/nightly_YYYY-MM-DD.log`` of that repository.
If that log already exists, e.g. when the run is started manually after the nightly run of the same day,
a suffix ``_2``, ``_3`` etc. is added to the filename, so that each run has its own log.
The message of a run that was not started, as another run was in progress, is appended to the latest log of the day.
The run of a repository is skipped if its HEAD commit is older than 24 hours,
so that unchanged code is not rebuilt every night.
The maximum age of the commit can be adjusted with the ``MAX_COMMIT_AGE``
environment variable, which is given in seconds.
A new sequence of runs is not started if the previous one is still going on.
This is ensured with a lock on ``./nightly_sequence.lock`` of PTtools.
Each repository also has a lock on its ``./nightly.lock``,
to which the script writes the process ID, the start time and the HEAD commit of the run.

``uv run python -m pttools.docs.nightly --status``, or the same command without arguments,
prints the crontab entry of the nightly run, its schedule and the next run time, the current time,
and for each repository, whether a nightly run is currently in progress and its processes,
and the last lines of the latest log.
A nightly run in progress can be stopped with ``uv run python -m pttools.docs.nightly --stop``.
It sends SIGTERM to the nightly run and all its child processes,
and SIGKILL to those that are still running after 10 seconds,
which can be changed with the ``--timeout`` argument.
The runs of the remaining repositories are then not started.
The next nightly run of each repository can be skipped with ``uv run python -m pttools.docs.nightly --skip``,
which creates the file ``./nightly.skip`` in each repository.
The next ``--run`` of the repository, whether it is started by cron or manually,
then deletes the file and skips the repository.
The skip can be cancelled by deleting the file.

To run the script every night at 2 AM, open the crontab of your user

.. code-block:: bash

  crontab -e

and add the following lines, where ``REPO_PATH`` is the path to the PTtools repository,
and ``UV_PATH`` is the path to uv, which you can find with ``which uv``, e.g. ``/home/USER/.local/bin/uv``.
Cron runs commands with a minimal environment, which does not include the installation directory of uv in ``PATH``,
so the paths are given explicitly.
``--quiet`` hides the messages of uv when it updates the virtualenv, so that cron does not send emails of them.
The ``MAILTO`` sends an email if a run fails, if a mail transfer agent is configured.
Remove the ``MAILTO`` line if you don't want these emails.

.. code-block:: text

  PATH=/usr/local/bin:/usr/bin:/bin
  MAILTO=your.email@example.com

  0 2 * * * /UV_PATH run --frozen --quiet --project /REPO_PATH python -m pttools.docs.nightly --run

The exact command for your system is printed by ``uv run python -m pttools.docs.nightly --status``.

The cron daemon uses the local time zone of the system, which can be checked with ``timedatectl``.
The scheduled jobs can be listed with ``crontab -l``.
