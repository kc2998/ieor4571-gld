# Getting started with GLEAMS

These vignettes introduce GLEAMS through guided analyses of GLD from 2004 to 2026. A short
reference of the calls used most often is in [essential commands](essential_commands.md), and
every setting and function is listed in the [parameter reference](../docs/parameters.md).

## Guided tutorial

The tutorial runs the standard GLEAMS workflow in three parts. Each part loads the data again,
so the parts can be read in any order, but they build on one another.

| Part | What it covers |
|---|---|
| [1. Data and the team's main strategies](01_getting_started.qmd) | Loading the data and checking its coverage, what a signal is, out of sample evaluation of one strategy, the main strategy of every team member against buy and hold, changing a setting, and the weight a strategy would hold today. |
| [2. The signal suite, sizing and risk](02_signals_and_portfolios.qmd) | Every preset under three protocols, the coverage of the macro signals, how well each score predicts later returns, the SPA test for luck, volatility targeted sizing, a drawdown limit, tearsheets and return attribution. |
| [3. Ensembles](03_ensembles.qmd) | One signal from each family combined four ways, stacked estimation of the combination weights, how stable those weights are from year to year, and running the same comparison from an experiment file. |

## Running the tutorial

```shell
uv sync
uv run quarto render vignettes/01_getting_started.qmd
uv run quarto render vignettes/02_signals_and_portfolios.qmd
uv run quarto render vignettes/03_ensembles.qmd
```

Run the commands from the repository root. Each vignette renders to an HTML file next to it, in
the GLEAMS theme (`gleams.css`). The first render of part 1 takes a few minutes, because the ARIMA
forecasts and the top detection model are computed once and cached in `data/interim/cache/`;
later renders take about a minute each, and part 3 about three.

Parts 1 and 2 run with the price file in the repository alone; signals whose inputs are missing
are skipped and listed. The macro, news and tone inputs come from the team drive, as described in
[docs/SETUP.md](../docs/SETUP.md).
