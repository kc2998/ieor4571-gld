"""Headline topic patterns for Vanessa's news regime and event rule work.

Moved unchanged from studies/news_regimes/news_regimes.py so that the backtest script and the
event rule strategy in gleams.signals.news_events share one definition. The daily factor
shares themselves are still built by studies/news_regimes/news_regimes.py, which writes
data/processed/news_daily_features.parquet.
"""

TOPICS = {
    "fed": r"\b(fed|federal reserve|interest rate|rates|monetary|powell|yellen|bernanke)\b",
    "dollar": r"\b(dollar|greenback|usd|currency|currencies)\b",
    "inflation": r"\b(inflation|inflationary|cpi|consumer prices|deflation)\b",
    "geopolitics": r"\b(war|wars|military|attack|conflict|iran|russia|ukraine|terror|missile)\b",
    "trade": r"\b(tariff|tariffs|trade war|trade deal|trade tension|sanctions)\b",
    "physical": r"\b(jewell?ery|physical|bullion|central banks|demand|imports|mine|mining|supply)\b",
    "equities": r"\b(stocks|equities|equity|wall street|s&p|stock market)\b",
    "uncertainty": r"\b(uncertain|uncertainty|risk|risks|fear|fears|worry|worries|volatile|volatility|crisis)\b",
    "forward": r"\b(expect|expects|expected|forecast|outlook|will|may|could|likely|target|sees|seen)\b",
    "retrospective": r"\b(rose|fell|gained|lost|ended|closed|yesterday|last week|last month)\b",
}
UP = r"\b(up|rise|rises|rising|rose|gain|gains|gained|rally|rallies|rallied|higher|high|surge|surges|jump|jumps|climb|climbs|advance|advances|strengthen|bullish)\b"
DOWN = r"\b(down|fall|falls|falling|fell|drop|drops|dropped|lower|low|slide|slides|slid|slump|slumps|decline|declines|declined|loss|losses|weak|weaker|bearish)\b"
NEWS_FEATURES = [*TOPICS, "gold_up", "gold_down", "disagreement"]
PRICE_FEATURES = ["return_1", "return_5", "return_20", "vol_20", "trend_20", "trend_100"]
