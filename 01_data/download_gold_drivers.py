"""Download macro and positioning data for the top detection model (04_models/top_detection).

Run once on the Mac (needs network):
    uv run python 01_data/download_gold_drivers.py

Writes three files to 01_data/raw/:
    gold_drivers.csv   daily FRED series from 2005, one column each:
        tips10  10 year TIPS real yield, percent (DFII10)
        bei10   10 year breakeven inflation, percent (T10YIE)
        ust2    2 year Treasury yield, percent (DGS2)
        usd     broad trade weighted dollar index (DTWEXBGS, from 2006)
        vix     CBOE VIX (VIXCLS)
        gvz     CBOE gold volatility index (GVZCLS, from 2008)
    cot_gold.csv       weekly CFTC disaggregated futures positions in COMEX gold (code 088691):
        open interest and long/short for managed money, producers and swap dealers.
        The report is as of Tuesday and published Friday, so it is known by the Friday weekly close.
    gld_holdings.csv   daily tonnes of gold held by the GLD trust (SPDR archive), a proxy for fund flows.
Each source is tried on its own; a failure is printed and the other files are still written.
"""

import io

import pandas as pd
import requests

from gold.paths import RAW

START = "2005-01-01"
FRED = {"tips10": "DFII10", "bei10": "T10YIE", "ust2": "DGS2", "usd": "DTWEXBGS", "vix": "VIXCLS", "gvz": "GVZCLS"}
COT_URL = "https://publicreporting.cftc.gov/resource/72hh-3qpy.csv"  # disaggregated, futures only
GLD_URL = "https://www.spdrgoldshares.com/assets/dynamic/GLD/GLD_US_archive_EN.csv"


def fred(series: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={START}"
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), na_values=".")
    return pd.Series(df.iloc[:, 1].values, index=pd.to_datetime(df.iloc[:, 0]), name=series)


def drivers() -> None:
    cols = {}
    for name, sid in FRED.items():
        cols[name] = fred(sid)
        s = cols[name].dropna()
        print(f"{name:7s} {sid:9s} {len(s):5d} days, {s.index.min():%Y-%m-%d} to {s.index.max():%Y-%m-%d}")
    out = pd.DataFrame(cols).sort_index()
    out.index.name = "date"
    out.to_csv(RAW / "gold_drivers.csv")
    print(f"saved {len(out):,} rows -> {RAW / 'gold_drivers.csv'}")


def cot() -> None:
    params = {"$where": "cftc_contract_market_code='088691'", "$limit": 5000, "$order": "report_date_as_yyyy_mm_dd"}
    r = requests.get(COT_URL, params=params, timeout=120)
    r.raise_for_status()
    raw = pd.read_csv(io.StringIO(r.text))

    # pick columns by name pattern so small schema differences do not break the script
    def col(*keys):
        hits = [c for c in raw.columns if all(k in c.lower() for k in keys) and "old" not in c and "other" not in c]
        return raw[sorted(hits, key=len)[0]]

    out = pd.DataFrame({
        "date": pd.to_datetime(col("report_date")),
        "oi": col("open_interest_all"),
        "mm_long": col("m_money_positions_long"), "mm_short": col("m_money_positions_short"),
        "prod_long": col("prod_merc_positions_long"), "prod_short": col("prod_merc_positions_short"),
        "swap_long": col("swap", "positions_long"), "swap_short": col("swap", "positions_short"),
    }).sort_values("date").drop_duplicates("date")
    out.to_csv(RAW / "cot_gold.csv", index=False)
    print(f"cot     {len(out):5d} weeks, {out.date.min():%Y-%m-%d} to {out.date.max():%Y-%m-%d} -> {RAW / 'cot_gold.csv'}")


def gld_holdings() -> None:
    r = requests.get(GLD_URL, timeout=60)
    r.raise_for_status()
    lines = r.text.splitlines()
    head = next(i for i, ln in enumerate(lines) if ln.lower().startswith("date"))
    raw = pd.read_csv(io.StringIO("\n".join(lines[head:])), skipinitialspace=True)
    tcol = next(c for c in raw.columns if "tonnes" in c.lower())
    out = pd.DataFrame({"date": pd.to_datetime(raw.iloc[:, 0], errors="coerce"),
                        "tonnes": pd.to_numeric(raw[tcol], errors="coerce")}).dropna()
    out = out.sort_values("date").drop_duplicates("date")
    out.to_csv(RAW / "gld_holdings.csv", index=False)
    print(f"gld     {len(out):5d} days, {out.date.min():%Y-%m-%d} to {out.date.max():%Y-%m-%d} -> {RAW / 'gld_holdings.csv'}")


def main() -> None:
    for name, fn in [("FRED", drivers), ("CFTC COT", cot), ("GLD holdings", gld_holdings)]:
        try:
            fn()
        except Exception as e:  # keep going so one blocked source does not stop the rest
            print(f"{name} failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
