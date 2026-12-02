# Mirrors and Markets

**Reflexivity evidence of retail traders' influence in meme stocks**

M.Sc dissertation — NEOMA Business School, M.Sc Finance & Big Data.
Supervisor: Gabriel Giménez-Roche. Submitted 31 August 2024.

📄 **[Read the dissertation (PDF)](dissertation/Simons_NEOMA_MSc_dissertation_Mirrors-and-Markets.pdf)** —
original version, unchanged.

📘 **[Revised edition, 2026 — second version, December 2026 (PDF)](revised-edition-2026/Simons_NEOMA_MSc_dissertation_revised-edition-2026.pdf)** —
same question and data sources, complete and de-duplicated Reddit data, corrected
analysis (see below). The first version of the revised edition (25 November 2026)
remains available:
[PDF](https://github.com/Y-Simons/Miror-and-Markets-meme-stock-analysis-/blob/revised-edition-v1/revised-edition-2026/Simons_NEOMA_MSc_dissertation_revised-edition-2026.pdf)
and sources at tag
[`revised-edition-v1`](https://github.com/Y-Simons/Miror-and-Markets-meme-stock-analysis-/tree/revised-edition-v1/revised-edition-2026).

## Research question

Can George Soros's reflexivity theory and sentiment analysis explain the price
movements of meme stocks, and how do retail investors' behaviours amplify
these effects? GameStop (GME), 2020–2021, is the case study.

Hypotheses tested:

1. Reflexivity — feedback loops between perceptions and prices — is a
   significant driver of meme-stock price fluctuations.
2. Social-media sentiment predicts meme-stock price movements.
3. Retail behaviour, seen through trading-volume spikes, amplifies the effect
   of sentiment on prices.

## Data

| Series | Source | Period |
|---|---|---|
| GME daily close and volume | Yahoo Finance (`yfinance`) | Jan 2020 – Dec 2021 |
| VIX | Yahoo Finance (`^VIX`) | Jan 2020 – Dec 2021 |
| Reddit sentiment: daily mean VADER compound score of post titles in r/GME, r/DDintoGME, r/GMEJungle | *GameStop Reddit Dataset*, Han & Iliadis, Temple University (public domain) | Jan – Dec 2021 |

501 daily observations after alignment.
[`data/daily_reddit_sentiment.csv`](data/daily_reddit_sentiment.csv) gives
the daily sentiment used in the analysis, overall and per subreddit, with post
counts. Raw posts (with usernames) are not redistributed.

## Method

Descriptive statistics and time-series plots → correlation matrix → OLS
regression of the GME close on volume, sentiment and VIX → wavelet analysis of
the sentiment / price relationship across time scales.

Script: [`analysis/mirrors_and_markets_analysis.py`](analysis/mirrors_and_markets_analysis.py)
(see the notes at the top of the file).

## Main results (as reported in the dissertation)

- Strong negative correlation between sentiment and price (−0.897), weak
  correlation between price and volume (0.046), −0.462 between price and VIX.
- OLS: R² = 0.820 (F = 752.5). Sentiment (−48.18) and volume are significant
  at the 1% level; VIX is not (p = 0.125).
- Wavelet coherence between sentiment and price ranges from 0 to 0.54 and is
  stronger at longer time scales; the phase pattern suggests sentiment tends
  to lead price during major events.
- The dissertation concludes that the results support the reflexivity and
  sentiment hypotheses, and discusses implications for retail investors,
  market surveillance and financial education.

## Known limitations — revisited in 2026

A re-examination of this work identified several weaknesses: price modelled
in levels (non-stationary), strong multicollinearity in the OLS specification
(condition number 2.7 × 10⁸), sentiment back-filled before the start of the
Reddit data (January 2021), and VADER scores saturating at the ceiling on
WallStreetBets language — which can produce the negative sentiment/price
correlation above.

The follow-up paper addresses these points with FinBERT sentiment, return-based
specifications and GARCH-MIDAS models:
[`paper-2026/paper-2-memestocks.pdf`](paper-2026/paper-2-memestocks.pdf) —
*Mirrors and Markets: Quantifying Reflexivity in Meme Stocks via Sentiment
Cascades and GARCH-MIDAS — GameStop, 2020–2024* (draft, May 2026).

## Revised edition (2026)

[`revised-edition-2026/`](revised-edition-2026/) keeps the research question, the
three hypotheses and the data sources, and redoes the analysis. It is fully
reproducible, and an erratum is included. Every number in the text is generated
from `results.json` by `revised_analysis.py`.

**What both 2026 versions changed compared with the original (2024).** The 2024
regression is replicated exactly (R² = 0.820) and shown to be uninterpretable: the
Reddit data start on 4 January 2021, and the whole of 2020 — half of the sample —
carried the sentiment of the first two posts, copied backwards. The analysis is
re-run on days actually covered, with returns instead of price levels, robust
standard errors, two-way Granger tests and wavelet coherence with significance
testing.

**What the second version (December 2026) adds to the first (November 2026):**

- **Complete data.** The 2022 release of the same Reddit data
  ([Harvard Dataverse, doi:10.7910/DVN/TUMIPC](https://doi.org/10.7910/DVN/TUMIPC),
  CC0) replaces the truncated 2023 file. The sample now covers the whole of 2021 and
  four forums, including r/Superstonk: 780,647 distinct posts.
- **De-duplication.** 806,034 rows (80.6%) of the r/GME file used until now were
  exact duplicates, not only the 603,691 rows dated 16 March 2021. All are removed.
  21 collection-gap days are identified, and the sessions that include one are
  treated as missing.
- **Two tone measures.** VADER, plus FinBERT (`ProsusAI/finbert`) run on all
  755,671 distinct titles, with a reliability measure for each daily series.
- **Better market variables.** Market-adjusted returns, range-based volatility,
  and abnormal volume and attention.
- **Event study of 28 January 2021**, comparing GME with meme peers (AMC, BB, NOK,
  KOSS) and a non-meme retailer (BBY).
- **Robust two-way tests** in a five-variable system, local projections, direct
  tests of the amplification hypothesis (interactions), placebo regressions on
  other stocks, and permutation tests.
- **Corrections to the first version**, listed in the document.

**Main findings (second version):**

- The tone of posts does not predict GameStop's returns. Returns leave at most
  faint, inconsistent traces in tone, and the price collapse after the broker
  restrictions did not make the forums more pessimistic.
- No amplification. The interactions between tone and volume or attention are
  never significantly positive.
- Prices drive attention. High returns and volatility are followed by abnormal
  posting throughout 2021. Abnormal posting was followed by higher volatility and
  a reversal of returns only at the peak of the squeeze.
- Trading volume is the strongest same-day companion of GME returns.
- If there was a reflexive loop, it ran through attention and volatility, not
  through the tone of what retail investors wrote.

Only daily aggregates of the Reddit data are published
([`revised-edition-2026/data/`](revised-edition-2026/data/)). The post-level files
contain user names and are not redistributed. Market data are downloaded from
Yahoo Finance by the script and are not redistributed either.

## Repository

```
dissertation/          final dissertation (PDF, original)
analysis/              analysis script (last saved version, 1 Sep 2024)
data/                  daily Reddit sentiment used as input
revised-edition-2026/  revised edition, second version (PDF), LaTeX source, Python scripts,
                       daily Reddit aggregates (data/), figures, tables, results.json
paper-2026/            2026 follow-up paper (draft)
```

## Data credit

Han, J. & Iliadis, A. *GameStop Reddit Dataset* (2023), Temple University —
public domain.

Han, J. *Reddit Dataset on Meme Stock: GameStop*, version 3 (2022), Harvard
Dataverse, [doi:10.7910/DVN/TUMIPC](https://doi.org/10.7910/DVN/TUMIPC) — CC0
(used in the second version of the revised edition).
