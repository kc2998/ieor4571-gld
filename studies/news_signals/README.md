# News signals

**Owner.** Kevin Chen

**Research question.** What gold news describes, and whether any of its content leads GLD returns.

| File | Purpose |
|---|---|
| `news_conditions.qmd` | News coverage as a measure of economic conditions, with market controls |
| `news_text_models.qmd` | Partial least squares, ridge and neural network models of news text |
| `news_factor_model.qmd` | Weekly news factor model with blocked cross validation |

**Reproduction.** From the repository root: `uv run quarto render studies/news_signals/news_conditions.qmd`.

**Outputs.** `results/` (not under version control). Results are reported in `docs/05_news_conditions_findings.md` to `docs/07_news_factor_model_findings.md`.

**Package equivalent.** preset `news_tone`.
