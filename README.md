# GLEAMS: systematic timing strategies for gold

GLEAMS is a research toolkit for the design and out of sample evaluation of trading
strategies on GLD, the SPDR Gold Shares exchange traded fund. It was developed for IEOR 4571
(Finance for Data Science) at Columbia University. The toolkit brings the methods of six
team members (moving average and volatility timing rules, macroeconomic rules and gradient
boosted classifiers, ARIMA forecasts, cross asset models, news based signals and a
supervised top detector) into a single package in which every method is evaluated on the
same data, with the same execution convention, transaction cost and train and test
protocols, against the same benchmark of holding GLD.

## Contents

- [Purpose and scope](#purpose-and-scope)
- [Quick start](#quick-start)
- [Pipeline](#pipeline)
- [Repository layout](#repository-layout)
- [Data](#data)
- [Evaluation design](#evaluation-design)
- [Methods](#methods)
- [Usage](#usage)
- [Portfolios and ensembles](#portfolios-and-ensembles)
- [Results](#results)
- [Team](#team)
- [Development practice](#development-practice)
- [References](#references)

## Purpose and scope

Gold has no cash flows, and its price responds to real interest rates, the dollar,
inflation expectations, risk aversion and flows into bullion funds. Each of these channels
suggests a way to time exposure, and each team member studied one. Studied separately,
the methods were not comparable: they used different periods, cost assumptions, fill
conventions and validation schemes. GLEAMS resolves this by expressing every method through
one interface and evaluating all of them under one protocol.

The project asks two questions. The first is whether any method, or any combination of
methods, delivers a better risk adjusted return than holding GLD when evaluated strictly
out of sample. The second is whether any such improvement survives a correction for the
number of strategies tried.

All strategies are **long or cash**: the position is a weight $w_t \in [0, 1]$ in GLD, with
the remainder held in cash earning zero. Order execution through a broker is outside the
current scope; `gl.today()` returns the target weight that an execution step would use.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/) and, to render the vignettes,
[Quarto](https://quarto.org/). Python 3.11 is pinned and installed by uv if necessary.

```shell
git clone https://github.com/kc2998/ieor4571-gld.git
cd ieor4571-gld
uv sync                                   # install gleams and its dependencies
git config core.hooksPath .githooks       # enable the commit authorship checks (once)
uv run gleams check                       # inputs present, their coverage, signals skipped
uv run gleams benchmark --group fast      # every fast signal, three protocols, against buy and hold
```

The GLD price file is tracked in the repository, so every price based signal runs
immediately. Other inputs (news, FinBERT scores, the macro panel) are distributed through
the team drive and placed in `data/processed/`; `data/README.md` documents each file.

### Guided vignettes

Three Quarto vignettes in `vignettes/` introduce the toolkit in order. Each is rendered
from the repository root with `uv run quarto render vignettes/<file>.qmd`.

| Vignette | Content | Run time |
|---|---|---|
| `01_getting_started.qmd` | Data loading, one signal, walk forward evaluation, changing a setting, the current target weight | under 1 minute |
| `02_signals_and_portfolios.qmd` | The full signal suite, macro data coverage, signal quality, multiple testing, volatility targeted sizing, risk limits, tearsheets, attribution | about 1 minute |
| `03_ensembles.qmd` | Combination rules, stacked estimation of combination weights, stability of the weights, experiment files | about 3 minutes |

## Pipeline

```mermaid
flowchart LR
    A[fetch<br/>optional, API keys] --> B[build<br/>macro panel, news factors, FinBERT]
    B --> C[MarketData<br/>prices, assets, macro, news, tone]
    C --> D[Signals<br/>score in -1..1<br/>weight in 0..1]
    D --> E[Portfolio<br/>combine, size]
    E --> F[Risk<br/>weight and drawdown limits]
    F --> G[Evaluate<br/>protocols, SPA, quality, attribution]
    G --> H[results/<br/>tables, figures, run record]
```

Each stage has a single responsibility, following the separation of alpha generation,
portfolio construction, risk management and execution used by QuantConnect LEAN:

- **Data.** `gl.load()` assembles a `MarketData` object from whatever inputs are present.
  A missing input never stops a run; the signals that need it are skipped and listed.
- **Signals.** Each method maps information available at the close of day $t$ to a score
  $s_t \in [-1, 1]$ and a standalone weight $w_t \in [0, 1]$.
- **Portfolio.** One or more scores are combined and converted into a weight. Volatility
  targeting is a sizing rule here, applicable to any signal.
- **Risk.** Weight bounds and a drawdown limit act on the final weight.
- **Evaluation.** Every strategy is fitted on training days and scored on test days only,
  under up to three protocols, with buy and hold computed on identical days.

Runs can be specified in YAML (`experiments/`) and are recorded with their configuration,
git commit, data hashes and package versions, following the practice of Microsoft Qlib.

## Repository layout

```text
ieor4571-gld/
├── README.md  pyproject.toml  uv.lock  gleams.yaml  _quarto.yml
├── src/gleams/            the package
│   ├── data/              MarketData, input checks and manifest, fetch and build steps
│   ├── features/          macro panel, news topics, news loaders, FinBERT scoring
│   ├── signals/           one module per method; registry of kinds and presets
│   ├── portfolio/         combination rules and sizing
│   ├── risk/              weight bounds and drawdown limit
│   ├── backtest/          execution engine and ledger
│   ├── evaluate/          protocols, benchmark, SPA test, attribution
│   ├── plot/              wealth, Sharpe comparison, weights, tearsheet
│   ├── topmodel/          internals of the top detection model
│   ├── execution/         broker interface (deferred)
│   └── cli.py             the `gleams` command
├── data/                  raw/, processed/, interim/; README with the provenance of every file
├── studies/               each member's original research, one directory per study
├── experiments/           YAML run specifications
├── vignettes/             guided walkthroughs
├── report/                written report: literature review, results by method, figures
├── docs/                  design, parameter reference, research notes
├── tests/                 test suite (`uv run pytest`)
├── results/               run outputs (not under version control)
└── archive/               superseded material (local only, not under version control)
```

`docs/gleams_plan.md` gives the full tree and the former location of every relocated
file. `docs/parameters.md` documents every setting.

## Data

| Input | Content | Coverage | Used by |
|---|---|---|---|
| prices | GLD daily OHLCV (Yahoo Finance; tracked) | 2004-11 to present | every signal |
| assets | SLV and UUP daily closes (tracked) | 2015 to present | ARIMAX, weighted XGBoost |
| macro | Technical and macroeconomic feature panel built from FRED first release vintages, SPY, UUP and VIX | 2006 to present, by column (below) | macro rules, gradient boosting |
| news | Daily topic shares of gold headlines from All the News 2.0, Reuters, CNBC and Kitco | 2016 to present | news event rules |
| tone | FinBERT headline tone | 2016 to present | news tone |

**Coverage of the macro panel.** The panel begins in January 2006, but its columns do not
enter together. Real yields and breakeven inflation are complete from January 2006, UUP
returns from March 2007 and VIX from November 2010; the VIX regime flag, which requires 126
days of history, from May 2011. Each macro signal therefore starts on the first day its own
inputs are complete:

| Signals | Inputs | First day |
|---|---|---|
| `macro_ma_50_200`, `gbdt_technical_*` | GLD prices | 2006-01-03 |
| `macro_yield_usd`, `macro_ma_macro` | real yields, UUP | 2007-03-29 |
| `macro_regime_aware`, `gbdt_macro_*`, `gbdt_both_*` | include VIX | 2011-05-25 |

The original design, in which every macro signal waits until all 40 columns are complete,
is available as `feature_rows="all"`. VIX is published from 1990 and a trade weighted dollar
index covers the years before UUP, so both constraints could be relaxed in a future
version of the panel. `data/README.md` gives the coverage of every column.

## Evaluation design

**Execution and cost.** A decision taken at the close of day $t$ is filled at the open of
day $t+1$ and held until the open of day $t+2$. With $O_t$ the opening price and
$c = 5$ basis points per unit change in weight, the strategy return is

$$
r^{\text{strat}}_{t+2} = w_t \left(\frac{O_{t+2}}{O_{t+1}} - 1\right) - c\,\lvert w_t - w_{t-1}\rvert .
$$

**Protocols.** Each protocol is a set of folds, each with a training set and a test set.

| Protocol | Training set | Test set | Interpretation |
|---|---|---|---|
| `single_split` | all days before a cut (2017 or 2022) | all days after it | comparable with the original studies |
| `walk_forward` | all earlier years of the window | one calendar year, for each year in turn | performance that could have been realized in real time |
| `leave_one_year_out` | all other years, excluding the adjacent year on each side | one calendar year | stability of a rule across years; uses future data and is not tradable |

Walk forward is the primary protocol. Its test years are concatenated into one out of
sample return series from which all statistics are computed.

**Windows.** The *full* window starts in March 2005 (walk forward test years from 2009)
and is the longest period for price based signals. The *recent* window starts in January
2016 (walk forward test years from 2019), the first year in which every input exists.

**Statistics.** Each run reports compound annual growth rate (CAGR), annualized Sharpe
ratio $\mathrm{SR} = \sqrt{252}\,\bar r / \hat\sigma_r$ with a zero risk free rate, maximum
drawdown, average weight and the number of test years in which the strategy outperformed
GLD, each next to the same statistic for buy and hold on identical days. It also reports:

- **Signal quality:** the Spearman correlation between $s_t$ and the GLD return over the
  next 1, 5 and 20 sessions, and the corresponding hit rate of its sign.
- **Hansen's SPA test** (Hansen, 2005): the null hypothesis that no strategy in the set has
  a higher expected return than buy and hold, using a stationary bootstrap with mean block
  lengths of 10, 20 and 60 days. The test accounts for the number of strategies and their
  correlation, which a comparison of individual Sharpe ratios does not.
- **Attribution:** the regression $r^{\text{strat}}_t = \alpha + \beta\,r^{\text{GLD}}_t +
  \varepsilon_t$ with Newey and West (1987) standard errors.

## Methods

Each method is a signal kind; presets reproduce the configuration that each member reported.
Every method is described below by its economic intuition, then its definition.

### Moving average rules (`trend`; Vanessa Zhong)

*Intuition.* Gold prices trend over weeks to months. When the price, or a short average of
it, lies above a longer average, the recent direction is up and the position is held; a
crossing below moves the position to cash and avoids part of a decline.

*Definition.* With $\mathrm{SMA}_n(t) = \frac{1}{n}\sum_{i=0}^{n-1} P_{t-i}$, a rule with fast
window $f$ and slow window $s$ holds

$$
w_t = \mathbb{1}\{\mathrm{SMA}_f(t) > \mathrm{SMA}_s(t)\}.
$$

Forty five window pairs from $\{1, 2, 5, 10, 15, 20, 25, 30, 40, 50\}$ form the plain rules.
Each is also combined with one of sixteen filters (a band that requires the gap to exceed a
margin, a delay that requires a crossing to persist, or a minimum holding period), giving
765 rules in all. The **vote** holds GLD when more than half of the rules are long; the
**fraction** holds the share of rules that are long. If 520 of 765 rules are long, the vote
holds 100% and the fraction 68%. Presets: `ma_1_10`, `ma_best_plain`, `ma_best_filtered`,
`ma_vote`, `ma_fraction`.

### Volatility timing (`volatility_filter`, `volatility_target`; Vanessa Zhong)

*Intuition.* Volatility is persistent, but high volatility does not predict proportionately
higher returns. Reducing exposure when forecast volatility is high therefore lowers risk by
more than it lowers return (Moreira and Muir, 2017).

*Definition.* The one day ahead variance forecast is either an exponentially weighted moving
average, $\hat\sigma^2_{t+1} = \lambda\,\hat\sigma^2_t + (1-\lambda)\,r_t^2$ with a 20 day
half life ($\lambda = 2^{-1/20}$), or a GARCH(1,1) model (Bollerslev, 1986),
$\hat\sigma^2_{t+1} = \omega + \alpha r_t^2 + \beta\hat\sigma^2_t$, refitted each year. Two
rules use the forecast:

$$
\text{V1: } w_t = \mathbb{1}\{\hat\sigma_{t+1} \le q_{0.5}\}, \qquad
\text{V2: } w_t = \min\!\left(1, \frac{\sigma^{*}}{\hat\sigma_{t+1}}\right),
$$

where $q_{0.5}$ is the median training forecast and $\sigma^{*}$ the realized training
volatility of GLD. With $\sigma^{*} = 16\%$ and a forecast of 24%, V2 holds 67%. Presets:
`v1_ewma`, `v1_garch`, `v2_ewma`, `v2_garch`.

### News event rules (`news_events`; Vanessa Zhong)

*Intuition.* A sudden concentration of gold headlines on one theme, such as the Federal
Reserve or geopolitics, can mark a shift in what drives the price.

*Definition.* Thirteen headline factors are computed daily: the shares of gold headlines
over the last five sessions that concern each of ten topics (the Federal Reserve, the
dollar, inflation, geopolitics, trade, physical demand, equities, uncertainty, forward
looking and retrospective language), the shares describing gold as rising or falling, and
the disagreement between the two. For a factor with value $S_t$, a rule fires when the
level $S_t$ or the change $S_t - S_{t-5}$ crosses its 90th or 95th training percentile (or
the 10th or 5th). A *buy* rule moves from cash to GLD for $H \in \{5, 20\}$ sessions after
a firing; a *sell* rule moves from GLD to cash. The candidate rules (13 factors, level or
change, upper or lower tail, two percentiles, two holding periods) number 208 for each
action. Thresholds are set on the first 4/7 of the training days with news, and the best
rule is selected on the remainder. Presets: `news_event_buy`, `news_event_sell`.

### Macroeconomic rules (`macro_rules`; Siyuan Yang)

*Intuition.* Gold yields nothing, so a fall in real yields lowers the opportunity cost of
holding it; a weaker dollar makes it cheaper to holders of other currencies (Erb and
Harvey, 2013).

*Definition.* Rebalanced every five sessions:

| Rule | Weight |
|---|---|
| `ma_50_200` | $\mathbb{1}\{\mathrm{SMA}_{50} > \mathrm{SMA}_{200}\}$ |
| `yield_usd` | $\tfrac12\,\mathbb{1}\{\Delta_{20}\,y^{\text{real}} < 0\} + \tfrac12\,\mathbb{1}\{r^{\text{UUP}}_{20} < 0\}$ |
| `ma_macro` | product of the two above |
| `regime_aware` | high VIX: $\mathbb{1}\{\Delta_{20}\,\pi^{\text{breakeven}} < 0\}$; low VIX: $\mathbb{1}\{r^{\text{GLD}}_{20} < 0\}$ |

If real yields fell over 20 sessions while the dollar rose, `yield_usd` holds 50%. Presets:
`macro_ma_50_200`, `macro_yield_usd`, `macro_ma_macro`, `macro_regime_aware`.

### Gradient boosted classifiers (`gbdt`; Siyuan Yang)

*Intuition.* Rather than fixing rules by hand, a model learns nonlinear combinations of the
technical and macroeconomic features that precede rises in GLD.

*Definition.* The label is $y_t = \mathbb{1}\{O_{t+1+h} > O_{t+1}\}$ for $h \in \{1, 5\}$.
The classifier is an additive model of 100 depth two regression trees (Friedman, 2001),
$F(x) = \sum_{m=1}^{100} \eta\,f_m(x)$ with $\eta = 0.03$, and the position is
$w_t = \mathbb{1}\{\sigma(F(x_t)) \ge 0.5\}$. Feature groups: technical (12 GLD features),
macroeconomic (13) or both. Training labels whose horizon extends into the test period are
purged. Presets: `gbdt_{technical,macro,both}_{1d,5d}`.

### ARIMA forecasts (`arima`; Fei Xue)

*Intuition.* Any autocorrelation in daily returns makes past returns informative about the
next one; the position is held when the forecast is positive.

*Definition.* An ARIMA(1,0,1) model of daily log returns (Box and Jenkins, 1970),

$$
r_t = \mu + \phi\,r_{t-1} + \theta\,\varepsilon_{t-1} + \varepsilon_t,
$$

is refitted every 21 sessions on an expanding window. At the close of $t$ it forecasts the
return from close $t+1$ to close $t+2$, which matches next open execution, and
$w_t = \mathbb{1}\{\hat r_{t+2} > 0\}$. Preset: `arima`.

### Cross asset models (`arimax`, `xgboost_weighted`; Yutong Li)

*Intuition.* Silver and the dollar respond to some of the same forces as gold and may lead
it.

*Definition.* ARIMAX adds the log returns of SLV and UUP lagged two sessions as exogenous
regressors to the ARIMA model above. The weighted XGBoost classifier (Chen and Guestrin,
2016) predicts the sign of the next GLD return from lagged returns, momentum and volatility
of GLD, SLV and UUP; the relative emphasis on each asset's features and the probability
threshold are selected on the final 30% of each training period. Presets: `arimax`,
`arimax_silver`, `xgboost_weighted`.

### Top detection and the accumulate and offload rule (`top_detection`; Kevin Chen)

*Intuition.* Rallies that end in sharp declines tend to be stretched: the price runs far
above its medium term average, often on rising volume. Exposure is reduced in steps when
the rally looks stretched or a model flags a likely top, restored when the price makes a
new high, and added to while the trend is down.

*Definition.* Weekly, the spread $d_t = \mathrm{SMA}_{21w}/\mathrm{SMA}_{50w} - 1$ measures
how stretched the rally is. A Bayesian logistic regression on weekly price features,
refitted each year on tops known 13 weeks before the year begins, estimates the probability
$p_t$ that a top followed by a decline of at least 10% occurs within two weeks. Exposure
$e_t$ then follows

| Condition | Change in exposure |
|---|---|
| $d_t > 0.12$ or $p_t \ge$ 90th percentile of its past values | $e_t = \max(0, e_{t-1} - 0.25)$ |
| new 4 week closing high | $e_t = 1$ |
| $\mathrm{SMA}_{21w} < \mathrm{SMA}_{50w}$ | $e_t = \min(1, e_{t-1} + 0.05)$ |
| otherwise | $e_{t-1}$ moves 0.05 toward 1 |

Presets: `top_detection` (spread rule and model), `spread_rule` (spread rule alone).

### Headline tone (`news_tone`; Kevin Chen)

*Intuition.* The tone of gold coverage may lead investor flows into gold funds.

*Definition.* Each gold headline receives the FinBERT score (Araci, 2019)
$P(\text{positive}) - P(\text{negative})$. Daily tone is the mean over the day's headlines,
averaged over the last five sessions with news and standardized by its training mean and
standard deviation, $z_t$. The score is $\tanh(z_t)$ and $w_t = \mathbb{1}\{z_t > 0\}$.
Preset: `news_tone`.

## Usage

```python
import gleams as gl

data = gl.load()                                    # prices and every input present
gl.check(data)                                      # coverage, manifest, skipped signals

# one signal, one protocol
vote = gl.signal("trend", rule="vote")
res = gl.run(vote, data, protocol="walk_forward", window="full")
res.table()

# any setting is a keyword argument
slow = gl.signal("trend", rule="fixed", fast=50, slow=200, name="MA 50-200")
yield_usd = gl.signal("macro_yield_usd", feature_rows="all")   # original macro coverage

# many strategies, all protocols, SPA test
bench = gl.benchmark(gl.suite("fast") + [slow], data, window="recent")
bench.table("walk_forward")
bench.spa
bench.quality
gl.tearsheet(bench, "MA vote", "walk_forward")
bench.save("results/my_run")

# the weight a strategy would hold after the latest close
gl.today(vote, data)
```

The same operations are available from the command line:

| Task | Command |
|---|---|
| Inputs and coverage | `uv run gleams check` |
| List presets | `uv run gleams list` |
| Defaults of a signal kind | `uv run gleams params trend` |
| Benchmark a group | `uv run gleams benchmark --window recent --group all --protocols walk_forward` |
| Run an experiment file | `uv run gleams run experiments/ensembles_recent.yaml` |
| Current target weight | `uv run gleams today ma_vote` |
| Build an input | `uv run gleams build news_factors` (also `macro_panel`, `finbert`, `manifest`) |
| Download raw data | `uv run gleams fetch gld` (see `uv run gleams fetch --help`) |
| Tests and lint | `uv run pytest`, `uv run ruff check .` |
| Render a vignette | `uv run quarto render vignettes/01_getting_started.qmd` |

A new method is added as `src/gleams/signals/<name>.py`, defining `make_<kind>()`, `KINDS`
and `PRESETS` on the pattern of the existing modules; it is registered in
`src/gleams/signals/__init__.py`, its settings are documented in `docs/parameters.md`, and
the research that led to it is placed in `studies/<name>/`.

## Portfolios and ensembles

A portfolio converts the scores of one or more signals into a weight in three steps.

**Combination.** Member scores $s_{i,t}$ are combined into one score with weights
$\omega_i$:

| Combiner | Weights |
|---|---|
| `equal` | $\omega_i = 1/N$ |
| `inverse_vol` | $\omega_i \propto 1/\sigma_i$, with $\sigma_i$ the volatility of member $i$'s standalone returns on training days |
| `factor` | non negative ridge regression of the next return on the member scores; the forecast is scaled to $[-1, 1]$ by $\tanh$ of the forecast over its training standard deviation |
| `regime` | separate `factor` weights for days of high and low EWMA volatility |

The `factor` and `regime` weights are estimated by **stacking** (Wolpert, 1992). Within each
training fold, every member is refitted on the first 70% of the training days, and the
combiner is estimated from the members' scores on the remaining 30%, which the members did
not see. Estimating the weights on in sample scores instead rewards members that fit their
training data closely; without stacking, the XGBoost member received between 50% and 75% of
the weight.

**Sizing.** `long_cash` holds GLD when the combined score is positive; `linear` holds
$(S_t + 1)/2$; `vol_target` multiplies the long or cash position by
$\min(\text{cap}, \sigma^{*}/\hat\sigma_{t+1})$, which turns Vanessa Zhong's V2 rule into a
sizing step for any signal.

**Risk.** Weight bounds, and an optional drawdown limit that holds a reduced weight for a
cooling off period after the portfolio falls a given fraction below its running maximum.

```python
members = ["ma_vote", "v2_ewma", "top_detection", "macro_yield_usd"]
ens = gl.portfolio(members, combine="inverse_vol", name="Ensemble inverse_vol")
sized = gl.portfolio("ma_vote", sizing="vol_target", vol_target=0.15, drawdown_limit=0.10)
res = gl.benchmark([ens, sized], data, protocols=["walk_forward"])
```

Every portfolio is estimated inside each training fold and enters the SPA test as one more
strategy, so the search over combinations is also accounted for.

The team portfolios evaluated below combine the four signals that performed best on their
own across both windows, one from each family: the moving average vote (trend), V2 with
EWMA forecasts (volatility), top detection (price structure) and the real yield and dollar
rule (macroeconomic). A fifth portfolio applies volatility targeting at 15% to the moving
average vote. The members were chosen after their individual results on the same history
were known, so these portfolios share the selection bias discussed under Results.

## Results

Walk forward, 5 basis points per unit change in weight, fills at the next open. Selected
strategies are shown. `uv run gleams run experiments/readme_full.yaml` and
`experiments/readme_recent.yaml` reproduce the complete tables for all 33 strategies.

**Full window, test years 2009 to 2026.**

| Strategy | CAGR | Sharpe | Max drawdown | Average weight |
|---|---|---|---|---|
| Buy and hold | 8.4% | 0.57 | −45.3% | 1.00 |
| Moving average vote | 7.5% | 0.63 | −31.2% | 0.55 |
| V2 (EWMA) | 8.4% | 0.60 | −44.8% | 0.96 |
| Real yield and dollar rule | 7.1% | 0.71 | −23.3% | 0.50 |
| ARIMA(1,0,1) | 8.5% | 0.57 | −44.9% | 0.99 |
| Top detection | 9.4% | 0.70 | −35.8% | 0.86 |
| Moving average vote, volatility targeted | 7.5% | 0.73 | −22.5% | 0.49 |
| Ensemble, equal weights | 9.1% | 0.64 | −44.1% | 0.92 |
| Ensemble, inverse volatility | 9.0% | 0.65 | −40.9% | 0.82 |
| Ensemble, factor (stacked) | 6.2% | 0.47 | −51.6% | 0.77 |

**Recent window, test years 2019 to 2026.**

| Strategy | CAGR | Sharpe | Max drawdown | Average weight |
|---|---|---|---|---|
| Buy and hold | 14.5% | 0.87 | −30.5% | 1.00 |
| Moving average vote | 12.9% | 0.93 | −17.5% | 0.60 |
| V2 (EWMA) | 13.8% | 1.03 | −19.2% | 0.84 |
| Real yield and dollar rule | 11.1% | 1.05 | −13.3% | 0.49 |
| ARIMA(1,0,1) | 14.6% | 0.88 | −32.2% | 0.98 |
| Top detection | 15.4% | 1.14 | −19.6% | 0.85 |
| Moving average vote, volatility targeted | 12.3% | 1.06 | −12.5% | 0.54 |
| Ensemble, equal weights | 14.1% | 0.95 | −26.2% | 0.87 |
| Ensemble, inverse volatility | 13.3% | 0.92 | −23.4% | 0.83 |
| Ensemble, factor (stacked) | 11.8% | 0.75 | −30.5% | 0.85 |

Four findings stand out.

1. **Risk is reduced more reliably than return is increased.** Most timing rules hold GLD
   about half of the time. In a market that rose 8% to 15% a year, they earn less than buy
   and hold but with much smaller drawdowns, and several reach a higher Sharpe ratio. The
   volatility targeted moving average vote halves the maximum drawdown in both windows.
2. **Top detection is the only strategy that exceeds buy and hold on both CAGR and Sharpe
   ratio in both windows.** Its parameters (spread threshold, sell step, percentile) were
   chosen during development with knowledge of the full history, so this result carries a
   selection bias that the walk forward fit of the model itself does not remove.
3. **No improvement is statistically significant.** Hansen's SPA test does not reject the
   null hypothesis that no strategy beats buy and hold (consistent p value 0.89 to 0.93 on
   the full window, 0.98 to 0.99 on the recent window).
4. **Estimated combination weights do not help.** The stacked factor ensemble is the
   weakest ensemble on both windows, and its weights change from year to year (vignette 3).
   Equal and inverse volatility weights, which estimate little or nothing, perform better.

The macroeconomic results depend on data coverage. On the full window, the real yield and
dollar rule starts in 2007 and reaches a Sharpe ratio of 0.71 against 0.57; restricted to
the days on which every panel column exists (`feature_rows="all"`, test years from 2013),
it reaches 0.37 against 0.43. Its advantage comes from 2009 to 2012.

## Team

| | Member | Method |
|---|---|---|
| **G** | Siyuan Yang | gradient boosting on macroeconomic factors |
| **L** | Jiayao Sun | literature review |
| **E** | Vanessa Zhong | EWMA volatility timing, moving average rules, news event rules |
| **A** | Fei Xue | ARIMA forecasting |
| **M** | Kevin Chen | media: news sentiment and top detection |
| **S** | Yutong Li | silver ARIMAX and weighted XGBoost |

Each member's original study is in `studies/`, and their written results are in
`report/sections/`.

## Development practice

- **Branches.** Work is done on a branch named `<area>/<description>` (for example
  `signal/arimax_gold_silver`) and merged into `main` by pull request after review by a
  teammate.
- **Dependencies.** Packages are added with `uv add <name>`; `pyproject.toml` and `uv.lock`
  are committed together.
- **Data.** The repository is public. Apart from four small price files and the quality
  control samples, data are not committed; API keys (`FRED_API_KEY` and others) are kept in
  `.env`, which is ignored by git.
- **Authorship.** Commits are authored by the person who made them. No AI tool may appear
  as an author or committer, or in a `Co-Authored-By`, "Generated with" or session link
  line. Three mechanisms enforce this: the hooks in `.githooks/` (enabled with
  `git config core.hooksPath .githooks`), which reject such commits before they are made
  or pushed; the workflow `.github/workflows/no-ai-attribution.yml`, which repeats the check
  on every push and pull request; and `.claude/settings.json`, which disables commit and
  pull request attribution in Claude Code.

## References

- Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. arXiv:1908.10063.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Box, G. E. P., and Jenkins, G. M. (1970). *Time Series Analysis: Forecasting and Control*. Holden-Day.
- Chen, T., and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD Conference*, 785–794.
- Erb, C. B., and Harvey, C. R. (2013). The golden dilemma. *Financial Analysts Journal*, 69(4), 10–42.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
- Hansen, P. R. (2005). A test for superior predictive ability. *Journal of Business and Economic Statistics*, 23(4), 365–380.
- Moreira, A., and Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*, 72(4), 1611–1644.
- Newey, W. K., and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241–259.

The literature review in `report/literature_review.md` (Jiayao Sun) covers the wider
literature on gold and on the evaluation of trading rules.
