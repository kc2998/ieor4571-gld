"""Gold and driver tagging rules shared by the news collectors.

Same words and thresholds as studies/news_corpus/03_news_2020_2026.qmd (QC5 gold tiers, QC6h driver tags), so articles
from every period mean the same thing:
    gold_core    Reuters daily gold report, a "spot gold" flash, or a story whose text passes the strict body rule
    gold_broad   gold_core, or a gold headline without text, or a story that passes the broad body rule
    drv_*        what the story says moves gold (title + first 600 characters)
"""

from __future__ import annotations

import pandas as pd

GOLD_RE = r"\bgold\b|bullion|precious metal"
PRICE_RE = r"spot gold|gold prices?|per ounce|an ounce|/oz|gold futures|safe[- ]haven|bullion"
FLOWS_RE = (r"demand|premiums?|discounts?|reserves?|imports?|exports?|\betfs?\b|holdings|"
            r"central bank|jewell?ery|coins?")
MINER_RE = r"\bmines?\b|miners?|mining|production|output|exploration|acquisition|shareholders?"
NOISE_WORDS_RE = (
    r"olympic|medal|world cup|championship|winter games|"
    r"swimming|archery|skating|skiing|gymnastic|athletics|boxing|cycling|rowing|sailing|dressage|"
    r"badminton|volleyball|hockey|judo|wrestling|fencing|weightlifting|canoe|tennis|soccer|football|"
    r"rose gold|gold card|live gold|gold standard|gold rush|golden globe"
)
FLASH_RE = r"^\*?spot gold"
GOLD_DRIVERS = {
    "drv_fed":        r"\bfed\b|federal reserve|rate hikes?|rate cuts?|interest rates?|powell|yellen|fomc",
    "drv_dollar":     r"\bdollar\b|greenback",
    "drv_geo":        r"\bwar\b|military|missiles?|geopolitic|tensions?|north korea|\biran\b|syria|strikes? on|attack",
    "drv_trade":      r"tariffs?|trade war|trade deal|trade talks|trade dispute|trade truce",
    "drv_inflation":  r"inflation|consumer prices",
    "drv_disease":    r"virus|outbreak|epidemic|pandemic",
    "drv_safe_haven": r"safe[- ]haven",
    "drv_equities":   r"\bstocks?\b|equities|wall st|s&p",
    "drv_data":       r"payrolls|jobs report|jobs data|\bgdp\b|retail sales|\bdata\b",
    "drv_physical":   r"physical|jewel|imports?|central banks? (?:buy|purchas)|\betfs?\b|holdings|"
                      r"(?:india|indian|china|chinese|asian?) (?:demand|buying|buyers)",
}
WIRE_TAG_RE = r"^((update \d+|refile|corrected|rpt)-)*precious-"


def tag_gold(df: pd.DataFrame, title: str = "title", text: str = "article_clean", publication: str = "publication",
             assume_gold: pd.Series | None = None) -> pd.DataFrame:
    """Adds gold_kept_by, gold_core, gold_broad and the drv_* columns.

    assume_gold: rows known to be about gold even when the title lacks the word (a curated gold headline set).
    """
    out = df.copy()
    tl = out[title].fillna("").str.lower()
    body_txt = out[text].fillna("") if text in out else pd.Series("", index=out.index)
    body = tl + " " + body_txt.str.lower()
    cnt = lambda pat: body.str.count(pat)
    n_gold, n_price, n_flows, n_miner = cnt(r"\bgold\b|bullion"), cnt(PRICE_RE), cnt(FLOWS_RE), cnt(MINER_RE)
    pf = n_price + n_flows
    strict = (n_gold >= 2) & (pf >= 2) & (pf > n_miner)
    broad = strict | (n_gold >= 3) | ((n_gold >= 2) & (n_miner >= 2))
    t_gold = tl.str.contains(GOLD_RE) & ~tl.str.contains(NOISE_WORDS_RE)
    if assume_gold is not None:
        t_gold = t_gold | (assume_gold.reindex(out.index).fillna(False) & ~tl.str.contains(NOISE_WORDS_RE))
    has_text = body_txt.str.len() >= 300
    is_report = ((out[publication] == "Reuters") & tl.str.replace(WIRE_TAG_RE, "", regex=True).str.match(r"(spot )?gold\b")
                 & ~tl.str.contains(MINER_RE))
    is_flash = tl.str.contains(FLASH_RE)
    out["gold_kept_by"] = None
    out.loc[t_gold & has_text, "gold_kept_by"] = "body"
    out.loc[t_gold & ~has_text, "gold_kept_by"] = "headline"
    out.loc[t_gold & is_flash, "gold_kept_by"] = "flash"
    out.loc[t_gold & is_report, "gold_kept_by"] = "report"
    out["gold_core"] = t_gold & (is_report | is_flash | (has_text & strict))
    out["gold_broad"] = out["gold_core"] | (t_gold & (~has_text | broad))
    lead = (tl + " " + body_txt.str[:600].str.lower())
    for k, pat in GOLD_DRIVERS.items():
        out[k] = lead.str.contains(pat)
    return out
