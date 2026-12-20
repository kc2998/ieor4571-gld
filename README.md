# GLEAMS

**G**radient boosting, **L**iterature, **E**WMA, **A**RIMA, **M**edia and **S**ilver: the six methods
behind a toolkit for timing gold.

GLEAMS is a Python toolkit for building trading strategies on GLD, the largest gold exchange
traded fund, and testing them fairly. It loads prices, macroeconomic series and news, turns
each team member's method into a daily signal, combines and sizes signals into portfolios, and
evaluates every strategy out of sample against simply holding GLD, with the same costs, timing
and test years for all. Each step reports what it used and what it skipped. GLEAMS was
developed for IEOR 4571, Finance for Data Science, at Columbia University (Fall 2026).

## Background

Gold pays no income, and its price moves with real interest rates, the dollar, inflation
expectations, fear in other markets and money flowing into gold funds. The team's methods each
address one of three questions about when to hold gold and when to hold cash:

1. **Direction from the price.** Does the path of the GLD price itself say where it goes next?
2. **Direction from outside the price.** Do interest rates, the dollar, silver or the news say
   where it goes next?
3. **Risk instead of direction.** If direction cannot be forecast, does holding less gold when
   it is most volatile still improve the return for the risk taken?

Studied separately, these methods could not be compared. They used different years, different
costs and different ways of separating the data a rule learns from and the data it is judged
on. GLEAMS puts every method behind one interface and runs all of them through one evaluation,
so a difference in results reflects a difference in the method and nothing else. Every strategy
is long or cash: it holds between 0% and 100% of its capital in GLD and the rest in cash.

## Documentation

* [Get started](vignettes/README.md): the guided tutorial and how to run it.
* Guided tutorial, in three parts:
  1. [Data and the team's main strategies](vignettes/01_getting_started.qmd)
  2. [The signal suite, sizing and risk](vignettes/02_signals_and_portfolios.qmd)
  3. [Ensembles](vignettes/03_ensembles.qmd)
* [Essential commands](vignettes/essential_commands.md): the calls used most often.
* [Every setting and function](docs/parameters.md) and the [design and layout](docs/gleams_plan.md).
* [Setup](docs/SETUP.md): installation, data placement and API keys.
* [Data sources](data/README.md): where every input comes from and which command rebuilds it.

Each member's original research is in [studies/](studies/), one folder per study, and their
written results are in [report/](report/).

## Pipeline

![The GLEAMS pipeline](docs/figures/pipeline_schema.svg)

One object, `MarketData`, holds every input, and each later step reads from it. Green steps
prepare the data. Purple groups hold the team's methods, arranged by the question each one
tests; they run side by side and do not depend on one another. Settings come from `gleams.yaml`
and can be changed in any call. The figures below use invented prices and scores unless they say
otherwise.

### Inputs and checks

`gl.load()` reads the GLD price file tracked in the repository and every optional input found in
`data/`: silver and dollar prices, a panel of technical and macroeconomic features, daily news
factors and FinBERT headline tone. `gl.check()` reports what is present, the dates each input
covers and whether each file matches the hashes recorded in `data/manifest.csv`. A missing input
never stops a run; the signals that need it are listed and skipped. The macro panel's columns
start in different years, so each macro signal starts on the first day its own inputs exist.

![Inputs and coverage](docs/figures/step_data.svg)

### Signals

A signal turns a method into two daily numbers, both decided at the close: a score between
−1 and 1, how strongly the method leans toward or away from gold, and a weight between 0 and 1,
the share of capital it would hold in GLD on its own. The figure follows the moving average vote
through one day. Scores are what portfolios combine across methods; weights let each method be
tested alone. Every method is created the same way, `gl.signal("ma_vote")`, and every setting is
an argument.

![A signal](docs/figures/step_signal.svg)

### Direction from the price

The first group reads nothing but the GLD price. Moving average rules ask whether recent
direction persists, ARIMA forecasts ask whether one day's move says anything about the next, and
top detection asks whether rallies that run far above their medium term average tend to reverse.
Each card shows what a method reads, its rule and a worked example.

![Direction from the price](docs/figures/step_theme_price.svg)

### Direction from outside the price

The second group brings in information the price does not contain: real yields and the dollar,
which change the cost of holding gold; silver and the dollar as related markets; and the volume
and tone of gold news. Macro rules and the news events act on simple thresholds, while boosted
trees and the cross asset models learn their rules from the training years.

![Direction from outside the price](docs/figures/step_theme_outside.svg)

### Risk instead of direction

The third group does not try to forecast direction. Volatility is far easier to forecast than
returns, so these methods hold less gold when forecast volatility is high, either by stepping
aside or by scaling the position to a volatility target. The same scaling, and a drawdown limit,
are available as sizing steps for any signal or ensemble.

![Risk instead of direction](docs/figures/step_theme_risk.svg)

### Execution and cost

Every strategy trades the same way. A decision made at the close is filled at the next day's
open and held until the open after that, which leaves time to act on news released after the
close. Every change in weight costs 5 basis points. Buy and hold is computed on exactly the same
days, so every comparison is like for like.

![Execution and cost](docs/figures/step_timing.svg)

### Portfolios and ensembles

`gl.portfolio` combines the scores of several signals, sizes the result and applies risk limits.
Scores can be averaged, weighted by how calm each member has been, or weighted by a regression
of returns on the scores, overall or separately for calm and turbulent markets. Sizing can be all
or nothing, proportional to the score, or scaled to a volatility target. Regression weights are
learned on scores the members never trained on (stacking), so a member that only memorizes its
training data gains no weight.

![Portfolios and ensembles](docs/figures/step_portfolio.svg)

### Evaluation protocols

A strategy is fitted on training days and judged only on days it has not seen. Walk forward is
the main test: each year is traded with a model fitted on the years before it. A single split
matches the members' original studies, and leaving one year out at a time checks whether a rule
holds up across years. Every protocol runs on the full window, from 2005, or the recent window,
from 2016, when every input exists.

Headline event rules are selected only on training dates whose two-session open-to-open outcome
ends inside the training mask, including around leave-one-year-out test gaps.

![Evaluation protocols](docs/figures/step_protocols.svg)

### Inference and outputs

With many strategies tested, one of them will look good by chance. Hansen's test of superior
predictive ability (SPA) asks whether the best strategy beats buy and hold by more than that
search alone would produce. Each run also measures how well each score predicts later returns
before any trading, splits each strategy's return into exposure to gold and the rest, and saves
its tables with a record of the code version, data hashes and package versions used.

The [volatility-timing study](studies/volatility_timing/README.md#shared-walk-forward-significance-extension)
adds paired block-bootstrap intervals for V1/V2 differences from buy and hold in annual mean
return, Sharpe and maximum drawdown on the shared recent walk-forward paths.

![Inference and outputs](docs/figures/step_inference.svg)

## Installation

From the repository root, with [uv](https://docs.astral.sh/uv/):

```shell
uv sync
git config core.hooksPath .githooks       # authorship checks, once per clone
uv run gleams check
```

The GLD price file is in the repository, so every price based signal runs straight away. News,
FinBERT and macro inputs are shared through the team drive; [docs/SETUP.md](docs/SETUP.md)
explains where they go and how to rebuild them. Rendering the vignettes also needs
[Quarto](https://quarto.org/).

## Usage

```python
import gleams as gl

data = gl.load()
gl.check(data)                                       # inputs, coverage, skipped signals

vote = gl.signal("ma_vote")                          # one method, preset settings
res = gl.run(vote, data, protocol="walk_forward")    # out of sample against buy and hold
res.table()

ens = gl.portfolio(["ma_vote", "v2_ewma", "top_detection", "macro_yield_usd"],
                   combine="inverse_vol", sizing="vol_target")
bench = gl.benchmark([vote, ens], data, window="recent")   # all protocols and the SPA test
gl.tearsheet(bench, "MA vote")
gl.today(vote, data)                                 # the weight to hold after the latest close
```

From the shell, `uv run gleams benchmark --group fast` runs every quick signal under every
protocol, and `uv run gleams run experiments/<name>.yaml` runs a saved comparison and records it
in `results/`. To render a vignette, run `uv run quarto render vignettes/01_getting_started.qmd`,
and likewise for the other two.

## Data

Inputs go in `data/` and run outputs in `results/`; git ignores both, apart from four small
price files and the quality control samples. The repository is public, so no other data, no
article text and no API keys are committed. [data/README.md](data/README.md) lists the source and
licence of every file. The labeled headline set (Sinha and Khandait) is licensed for analysis
only and is not redistributed. The README figures are built by
`docs/figures/make_readme_figures.py`.

## Contributing

Branches, pull requests, where new code belongs and the commit authorship rules are described in
[docs/CONTRIBUTING.md](docs/CONTRIBUTING.md).
