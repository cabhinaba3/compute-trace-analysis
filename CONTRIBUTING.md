# Contributing

Issues and pull requests are welcome.

## Set up

```bash
git clone https://github.com/cabhinaba3/compute-trace-analysis.git
cd compute-trace-analysis
pip install -e ".[dev]"
```

You need Linux or macOS, Python 3.12 or newer, and a C compiler. The `.pyx` files are compiled by the install, so run it again after changing one. `CTA_BUILD_JOBS` and `CTA_BUILD_DIR` change how they are built, see `hatch_build.py`.

## Before you push

```bash
./ci-local.sh                  # everything CI runs: lint, format, types and tests
./ci-local.sh --fast           # without the tests
./ci-local.sh --core           # also the install without extras
./ci-local.sh --linux          # the tests in an Ubuntu container, needs Docker
./ci-local.sh --install-hook   # run the checks before every git push
```

A change in behaviour needs a test and a line under "Unreleased" in `CHANGELOG.md`.

## Real traces

Some tests read real profiler recordings. They are too large for git, so they are in a [Hugging Face dataset](https://huggingface.co/datasets/cabhinaba/compute-trace-analysis-traces) (about 300 MB):

```bash
python scripts/fetch_real_traces.py
```

`ci-local.sh` runs this for you. Without the files, those tests are skipped.

**Check before you fetch on someone else's branch.** Some of these files are opened by code that trusts its input: Python's `marshal` for the cProfile ones and an NVIDIA library for the `.ncu-rep` ones. A manipulated file could run code on your machine. The script checks every file against `tests/real_traces.json`, so on `main` you get the files we chose. A branch that changes `tests/real_traces.json` can point to other files. Read that change first, or use a container without credentials.

## Where things are

```
src/cta/
  api.py, engine.py    analyze, compare, and the engine behind them
  models.py            runs, groups, options and reports
  plugins.py           how formats and comparisons are registered
  table_schemas.py     tables shared by several formats
  gating.py, cost.py   regression gates and their cost
  diagnosis.py         what limits a run
  log.py               event loggers and log sessions
  ingest/              finding traces, manifests and the Parquet cache
  profiling/           cta profile
  adapters/            one package per trace format
  analysis/            kernel names, intervals, steps, graphs and statistics
  aspects/             the comparisons
  export/              Markdown, JSON, CSV, figures and the terminal view
  viz/                 the plots
  cli/                 the commands
tests/
  _fixtures/           builders for small traces
  unit/                laid out like src/cta
  integration/         whole commands and the examples
examples/              small comparisons to start from
```

## Release a version

1. In a pull request to `main`, set the version in `src/cta/__init__.py`, `CITATION.cff` and `codemeta.json`, and put a heading with the version and date below "Unreleased" in `CHANGELOG.md`. Under the heading, before the entries, sum the release up in one or two sentences.
2. Open a pull request from `main` to `release` and merge it once the checks pass.

`.github/workflows/release.yml` then builds and tests the packages, uploads them to PyPI, tags the commit and creates the GitHub release with that summary and a link to the changelog. If a job fails, use "Re-run failed jobs". A version that already has a tag is not published again.

Only the maintainer can merge into `release`, through a pull request whose checks pass. Pull requests to it from anyone else are closed automatically, so open yours against `main`.

## Contributors

- [Abhinaba Chakraborty](https://github.com/cabhinaba3), author and maintainer
- [Claude](https://github.com/claude), Anthropic's AI model
