# GLEAMS: trading gold, IEOR 4571

Research and backtesting of systematic trading strategies on GLD, for IEOR 4571 at Columbia
University. Every team member's method lives in one Python package, `gleams`, and is tested
the same way: same data, same costs, same timing, same train and test splits, always against
simply holding GLD.

| | Member | Method |
|---|---|---|
| **G** | Siyuan Yang | gradient boosting on macro factors |
| **L** | Jiayao Sun | literature review |
| **E** | Vanessa Zhong | EWMA volatility timing, moving averages, news event rules |
| **A** | Fei Xue | ARIMA |
| **M** | Kevin Chen | media: news sentiment and top detection |
| **S** | Yutong Li | silver ARIMAX and weighted XGBoost |

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/) and, for the vignettes,
[Quarto](https://quarto.org/). Python 3.11 is pinned; uv installs it if needed.

```shell
git clone https://github.com/kc2998/ieor4571-gld.git
cd ieor4571-gld
uv sync                                  # installs gleams and its dependencies
git config core.hooksPath .githooks      # once: the commit authorship checks
uv run gleams check                      # what data is present, which signals are skipped
uv run gleams benchmark --group fast     # every quick signal, three protocols, vs buy and hold
```

In Python:

```python
import gleams as gl

data = gl.load()
trend = gl.signal("trend", rule="vote")                    # Vanessa's MA vote
res = gl.run(trend, data, protocol="walk_forward")
res.table()

ens = gl.portfolio(["ma_vote", "v1_ewma", "arima", "news_tone"], combine="factor")
bench = gl.benchmark([trend, ens], data)                     # three protocols, SPA test
gl.tearsheet(bench, "MA vote")
```

Start with `vignettes/01_getting_started.qmd`. Every setting is listed in
`docs/parameters.md`; the design is in `docs/gleams_plan.md`.

## Pipeline

```text
fetch (optional) -> build -> features -> signals -> portfolio -> risk -> evaluate
```

- **Signals** turn a method into a daily score in [-1, 1] and a standalone GLD weight.
- **Portfolios** combine scores (`equal`, `inverse_vol`, `factor`, `regime`) and size the
  result (`long_cash`, `linear`, `vol_target`).
- **Evaluation** runs single split, walk forward and leave one year out, with a Hansen SPA test.

Missing inputs never stop a run: signals that need them are listed as skipped.

## Layout

```text
src/gleams/     the package (data, features, signals, portfolio, risk, evaluate, plot, cli)
data/           inputs; README lists every file's source; manifest.csv records hashes
studies/        each member's original research, one folder per study; still reproduces their numbers
experiments/    YAML run definitions: gleams run experiments/<name>.yaml
report/         write-up sections, literature review, figures
vignettes/      guided walkthroughs of the tool
docs/           design notes, parameter reference, findings
tests/          uv run pytest
archive/        stale material, kept locally (not in git; also in the pre-gleams tag)
results/        run outputs (not in git)
```

## Common commands

| Task | Command |
|---|---|
| Data status | `uv run gleams check` |
| List signals | `uv run gleams list` |
| Run an experiment | `uv run gleams run experiments/ensembles_recent.yaml` |
| Benchmark a group | `uv run gleams benchmark --window recent --group all` |
| Build an input | `uv run gleams build news_factors` (or `macro_panel`, `finbert`, `manifest`) |
| Download data | `uv run gleams fetch gld` (see `uv run gleams fetch --help`) |
| Tests | `uv run pytest` |
| Lint | `uv run ruff check .` |
| Render a vignette | `uv run quarto render vignettes/01_getting_started.qmd` |
| Add a package | `uv add <name>` (commit `pyproject.toml` and `uv.lock` together) |

## Data

The repo is public, so data stays out of git except four small price files. The rest is
shared through the team Drive; `data/README.md` says where every file comes from and which
command rebuilds it. API keys (`FRED_API_KEY` and the like) go in `.env`, which git ignores.

## Workflow

1. `git switch main && git pull`
2. `git switch -c <area>/<short_description>` (e.g. `signal/arimax_gold_silver`)
3. Commit, push, open a pull request into `main`, ask a teammate to review.

To add a method: write `src/gleams/signals/<name>.py` with `make_<kind>()`, `KINDS` and
`PRESETS` (see any existing module), list it in `src/gleams/signals/__init__.py`, add its
settings to `docs/parameters.md`, and put the research that led to it in `studies/<name>/`.

## Commit authorship

Commits are authored by the person who made them. No AI tool may appear as an author or
committer, or in a `Co-Authored-By`, "Generated with" or session-link line. Three guards
enforce this:

- `.githooks/`: run `git config core.hooksPath .githooks` once after cloning. The hooks
  reject such commits before they are made and before they are pushed.
- `.github/workflows/no-ai-attribution.yml`: the same check runs on every push and pull
  request on GitHub.
- `.claude/settings.json`: turns off Claude Code's commit and pull request attribution.
