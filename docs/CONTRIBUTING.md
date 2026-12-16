# Contributing

## Branches and pull requests

Work happens on a branch named `<area>/<description>`, for example `signal/arimax_gold_silver`
or `docs/vignette_ensembles`, created from an up to date `main`:

```shell
git switch main && git pull
git switch -c signal/arimax_gold_silver
```

Commit, push and open a pull request into `main`, and ask a teammate to review it. Before
opening it, run `uv run pytest` and `uv run ruff check .`.

## Where new code belongs

| What | Where |
|---|---|
| A new method | `src/gleams/signals/<name>.py`, registered in `src/gleams/signals/__init__.py` |
| The research behind it | `studies/<name>/`, with a README stating the question, files and how to reproduce |
| A new input | a loader in `src/gleams/data/`, a download script in `src/gleams/data/sources/`, a build step in `src/gleams/data/build.py`, a row in `data/README.md` |
| A comparison worth keeping | a YAML file in `experiments/` |
| A figure for the report | a function in `src/gleams/plot/`, in the colours of `src/gleams/plot/style.py` |
| Stale material | `archive/` (kept locally, not in git) |

A method module defines `make_<kind>(name=None, **params)`, which returns a `Signal`, and two
dictionaries: `KINDS`, mapping the kind to its factory and defaults, and `PRESETS`, mapping
preset names to a kind and settings. Any existing module, such as
`src/gleams/signals/macro_rules.py`, shows the pattern. Every new setting gets a row in
`docs/parameters.md`; the test suite fails until it has one.

## Dependencies

Add packages with `uv add <name>` and commit `pyproject.toml` and `uv.lock` together.

## Data

The repository is public. Data files, article text, model outputs and `.env` stay out of git;
`.gitignore` blocks the usual data formats. Inputs are shared through the team drive and
documented in `data/README.md`.

## Figures and colours

Plots made with `gleams.plot`, the vignette theme (`vignettes/gleams.css`) and the README
figures (`docs/figures/make_readme_figures.py`) share one ColorBrewer PRGn palette, defined in
`src/gleams/plot/style.py`: purple for the strategy under study, grey for buy and hold, green for
gains and for data. README figures are SVG with a transparent background; after changing
`make_readme_figures.py`, run `python docs/figures/make_readme_figures.py` and commit the SVGs.

## Commit authorship

Commits are authored by the person who made them. No AI tool may appear as an author or
committer, or in a `Co-Authored-By`, "Generated with" or session link line. Three mechanisms
enforce this:

- `.githooks/`, enabled once per clone with `git config core.hooksPath .githooks`, rejects such
  commits before they are made and before they are pushed;
- `.github/workflows/no-ai-attribution.yml` repeats the check on every push and pull request;
- `.claude/settings.json` turns off commit and pull request attribution in Claude Code.
