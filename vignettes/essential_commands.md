# Essential commands

A short reference of the calls used most often. The [guided tutorial](README.md) explains each
step and how to read its output; every setting is in the [parameter reference](../docs/parameters.md).

## Standard GLEAMS workflow

```python
import gleams as gl

data = gl.load()                                   # prices and every optional input present
gl.check(data)                                     # coverage, manifest, skipped signals
gl.list_signals()                                  # the 29 presets

vote = gl.signal("ma_vote")                        # a preset
slow = gl.signal("trend", rule="fixed", fast=50, slow=200, name="MA 50-200")   # a kind with settings
res = gl.run(vote, data, protocol="walk_forward", window="full")
res.table()

suite = gl.suite("fast")                           # a group: all, fast, price, macro, news, cross_asset
risk = gl.suite("risk")                            # or a theme: direction_price, direction_outside, risk
port = gl.portfolio(["ma_vote", "v2_ewma"], combine="equal", sizing="vol_target", vol_target=0.15)
bench = gl.benchmark(suite + [port], data, window="recent")   # all protocols, SPA test
bench.save("results/my_comparison")

gl.today(vote, data)                               # the weight after the latest close
```

From the shell, the same workflow is

```shell
uv run gleams check                                    # inputs and coverage
uv run gleams list                                     # presets
uv run gleams params trend                             # defaults of one signal kind
uv run gleams benchmark --window recent --group fast   # a group against buy and hold
uv run gleams benchmark --group direction_outside      # one of the three themes
uv run gleams benchmark --only ma_vote v2_ewma --protocols walk_forward
uv run gleams run experiments/ensembles_recent.yaml    # a saved comparison, with a run record
uv run gleams today ma_vote                            # today's target weight
```

## Data access

```python
data                                    # summary: which inputs are present
data.prices                             # GLD daily open, high, low, close, volume
data.close, data.open                   # the two price series used most
data.assets                             # SLV and UUP closes
data.macro                              # the technical and macro feature panel
data.news                               # daily headline factors
data.tone                               # daily FinBERT tone and headline count
data.has(("macro",))                    # whether an input is present
data.start_of(gl.signal("macro_yield_usd"))   # first day a signal's inputs exist
```

## Results

```python
bench.table("walk_forward")             # CAGR, Sharpe, drawdown, weight, each vs buy and hold
bench.summary                           # the same for every protocol, as a frame
bench.yearly                            # return of every strategy in every test year
bench.spa                               # Hansen SPA p values by block length
bench.quality                           # rank correlation and hit rate of each score
bench.fits                              # fitted settings and weights per fold
bench.skipped                           # strategies whose inputs were missing
bench.returns["walk_forward"]           # daily out of sample returns, one column per strategy
bench.positions["walk_forward"]         # daily weights
gl.attribution(bench, "walk_forward")   # alpha and beta relative to GLD
```

## Figures

```python
gl.plot.wealth(bench, "walk_forward")          # growth of $1, log scale
gl.plot.sharpe_vs_buy_and_hold(bench)          # Sharpe difference by protocol
gl.plot.weights(bench, "walk_forward", "MA vote")
gl.tearsheet(bench, "MA vote", "walk_forward") # wealth, drawdown, weight, yearly excess
```

## Building inputs

```shell
uv run gleams fetch gld                 # download raw data (see gleams fetch --help)
uv run gleams build macro_panel         # rebuild a processed input
uv run gleams build news_factors
uv run gleams build finbert             # headline tone; needs torch
uv run gleams build manifest            # record file hashes in data/manifest.csv
```
