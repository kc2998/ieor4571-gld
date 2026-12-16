# GLEAMS

**Systematic timing strategies for gold, evaluated out of sample against holding GLD.**

IEOR 4571 Finance for Data Science · Columbia University · Fall 2026

![Python 3.11](https://img.shields.io/badge/python-3.11-6B4FA0)
![uv](https://img.shields.io/badge/environment-uv-2F9B6A)
![Quarto](https://img.shields.io/badge/vignettes-Quarto-3D2A6B)
![Tests](https://img.shields.io/badge/tests-pytest-1F6B4C)

---

## Overview

GLEAMS gathers the trading methods of six team members into one Python package and tests
every one of them the same way: the same GLD prices, the same next open execution, the
same 5 basis point cost, the same train and test protocols, and the same benchmark of
simply holding GLD. The methods range from moving average and volatility rules to
macroeconomic classifiers, ARIMA forecasts, cross asset models, news signals and a
supervised top detector. Signals can be run alone, sized by volatility, or combined into
ensembles, and every comparison is tested for luck with Hansen's SPA test.

The name takes one letter from each member's method:

| | Member | Method |
|---|---|---|
| **G** | Siyuan Yang | gradient boosting on macroeconomic factors |
| **L** | Jiayao Sun | literature review |
| **E** | Vanessa Zhong | EWMA volatility timing, moving average and news event rules |
| **A** | Fei Xue | ARIMA forecasting |
| **M** | Kevin Chen | media: news sentiment and top detection |
| **S** | Yutong Li | silver ARIMAX and weighted XGBoost |

## Pipeline

![GLEAMS pipeline](docs/figures/gleams_pipeline.svg)

Each stage is a module of the package. Inputs that are missing never stop a run: the
signals that need them are skipped and listed, so the price based methods always run from
the files tracked in the repository.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and, for the vignettes,
[Quarto](https://quarto.org/).

```shell
git clone https://github.com/kc2998/ieor4571-gld.git
cd ieor4571-gld
uv sync                                    # install gleams and its dependencies
git config core.hooksPath .githooks        # enable the authorship checks (once)

uv run gleams check                        # inputs present, coverage, skipped signals
uv run gleams benchmark --group fast       # every fast signal against buy and hold
```

The same in Python:

```python
import gleams as gl

data = gl.load()
vote = gl.signal("ma_vote")                                  # one preset
res = gl.run(vote, data, protocol="walk_forward")
res.table()

ens = gl.portfolio(["ma_vote", "v2_ewma", "top_detection"], combine="equal")
bench = gl.benchmark([vote, ens], data)                       # all protocols, SPA test
gl.tearsheet(bench, "MA vote")
```

News, FinBERT and macro inputs are shared through the team drive and placed in
`data/processed/`; `data/README.md` lists the source of every file and the command that
rebuilds it.

## Vignettes

Guided walkthroughs in `vignettes/`, rendered from the repository root with
`uv run quarto render vignettes/<name>.qmd`.

| | Vignette | Covers | Time |
|---|---|---|---|
| 1 | [Getting started](vignettes/01_getting_started.qmd) | loading data, each member's main strategy, out of sample evaluation, changing a setting, today's target weight | 1 min (a few on first run) |
| 2 | [Signals and portfolios](vignettes/02_signals_and_portfolios.qmd) | the full suite, macro coverage, signal quality, the SPA test, volatility sizing, risk limits, tearsheets | 2 min |
| 3 | [Ensembles](vignettes/03_ensembles.qmd) | combination rules, stacked weights, weight stability, experiment files | 3 min |

## Repository structure

```text
ieor4571-gld/
├── src/gleams/       the package: data, features, signals, portfolio, risk, evaluate, plot, cli
├── data/             raw/, processed/, interim/; README with the provenance of every file
├── studies/          each member's original research, one folder per study
├── experiments/      YAML run definitions (gleams run experiments/<name>.yaml)
├── vignettes/        guided walkthroughs and their theme
├── report/           literature review, results by method, figures
├── docs/             design, parameter reference, pipeline figure, research notes
├── tests/            uv run pytest
└── gleams.yaml       project settings: windows, protocols, cost, execution
```

Full tree and the former location of every file: [`docs/gleams_plan.md`](docs/gleams_plan.md).
Every setting and its default: [`docs/parameters.md`](docs/parameters.md).

## Commands

| Task | Command |
|---|---|
| Inputs and coverage | `uv run gleams check` |
| List presets | `uv run gleams list` |
| Settings of a signal kind | `uv run gleams params trend` |
| Benchmark a group | `uv run gleams benchmark --window recent --group all` |
| Run an experiment | `uv run gleams run experiments/ensembles_recent.yaml` |
| Today's target weight | `uv run gleams today ma_vote` |
| Rebuild an input | `uv run gleams build news_factors` (also `macro_panel`, `finbert`, `manifest`) |
| Download raw data | `uv run gleams fetch gld` |
| Tests, lint | `uv run pytest`, `uv run ruff check .` |

## Contributing

- **Branches.** Work on `<area>/<description>` (for example `signal/arimax_gold_silver`)
  and merge into `main` by pull request after a teammate's review.
- **New methods.** Add `src/gleams/signals/<name>.py` with `make_<kind>()`, `KINDS` and
  `PRESETS`, register it in `src/gleams/signals/__init__.py`, document its settings in
  `docs/parameters.md`, and place the research behind it in `studies/<name>/`.
- **Dependencies.** `uv add <name>`, then commit `pyproject.toml` and `uv.lock` together.
- **Data.** The repository is public: data files and `.env` (API keys) stay out of git.
- **Authorship.** Commits are authored by the person who made them; no AI tool may appear
  as author, committer or co-author. The hooks in `.githooks/` and the workflow
  `.github/workflows/no-ai-attribution.yml` reject such commits.
