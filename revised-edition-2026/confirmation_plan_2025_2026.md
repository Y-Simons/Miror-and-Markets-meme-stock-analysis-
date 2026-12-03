# Confirmation plan: do price moves draw attention to meme stocks? (2025–2026)

Written on 3 December 2026 and committed on its own, **before** any price or Wikipedia
data for 2025 or 2026 were downloaded or opened. The result is reported in the revised
edition whatever it is.

## Hypothesis

In the pre-registered panel (`analysis_plan_extension.md`, 2020–2024), the robustness
check R4 restricted test B1 to the five meme stocks. It gave β_std = 0.103 (Driscoll–Kraay
standard error 0.030, p < 0.001, 6,280 stock-days): large absolute abnormal returns are
followed the next session by abnormal attention to the stock's Wikipedia page. Because
this was a robustness check, not a primary test, it is now confirmed or rejected on data
that nobody has looked at.

H: in 2025–2026, for meme stocks, β_std > 0.

## Data

- **Stocks.** The five meme stocks of the panel are used for the confirmatory test:
  GME, AMC, BB, NOK and KOSS, with the same Wikipedia pages (GameStop, AMC_Theatres,
  BlackBerry_Limited, Nokia, Koss_Corporation). Their five matched controls (BBY, CNK,
  OTEX, ERIC, SONO) form a secondary test.
- **Period.** The confirmation sample runs from the first session of 2025 (2 January
  2025) to the last session for which both Yahoo prices and Wikipedia views are
  available when the data are downloaded. That should be 1 or 2 December 2026.
  - The 20-session baselines of abnormal attention and abnormal volume use sessions
    from November–December 2024 onward; those sessions are not part of the sample.
- **Sources.**
  - English Wikipedia daily page views (all access methods, user agents only) from the
    Wikimedia REST API. They are under CC0 and will be published in
    `data/wikipedia_pageviews_2025_2026.csv`.
  - Yahoo Finance daily prices, which stay in a local, git-ignored cache and are never
    committed.
- **Exclusion rule, fixed now.** A stock is excluded from the confirmation sample if
  any of the following holds:
  - Yahoo provides no price series covering at least 90% of the sessions of the
    period;
  - its Wikipedia page returns no data, or has zero views on more than 5% of the days;
  - its page title no longer returns a continuous series, which would signal a rename.
  If fewer than three meme stocks remain, the confirmation is reported as not run.

## Model

The specification is exactly the one that produced 0.103: test B1 of
`analysis_plan_extension.md`, as coded in `revised_analysis.py`.

- **Outcome:** abnormal Wikipedia attention of session t+1, WA(t+1).
  - Views of each calendar day are assigned to the next session.
  - WA = log(1 + mean daily views over the session's days), minus its mean over the
    previous 20 sessions (at least 10).
- **Regressor:** the absolute abnormal return of session t, abs(AR(t)).
  - AR is the close-to-close log return minus the prediction of a market model on SPY.
  - That market model is the one already estimated on 2019 for each stock, not
    re-estimated.
- **Controls:** WA(t) and WA(t−1).
- **Standardisation:** every variable (AR, abs(AR), WA) is standardised within each
  stock over the confirmation period, as it was over 2020–2024 in the original panel.
- **Estimator:** pooled OLS with stock fixed effects, and Driscoll–Kraay standard errors
  with a Bartlett kernel and a bandwidth of 5 sessions.

## Decision rule (primary test: the five meme stocks)

1. **Confirmed:** a one-sided test of β_std > 0 rejects at 5% (p_one-sided < 0.05).
   I also report whether the 90% interval lies within ±0.10, which would mean the
   effect is real but economically small.
2. **Conclusive null:** the one-sided test does not reject, and the 90% interval lies
   within ±0.10 (two one-sided tests at 5%, with the bound of the original plan).
3. **Inconclusive:** neither.

The text will say, respectively:
- "confirmed out of sample";
- "not confirmed: the effect, if any, is economically negligible";
- "not confirmed, and the data cannot exclude an effect of the 2020–2024 size".

**Secondary test**, reported but not used for the decision: the same model on the five
controls, with a two-sided test at 5%.

## Expected power, computed before seeing the data

The confirmation period has about 480 sessions, so about 2,400 stock-days for the five
meme stocks. Scaling the 2020–2024 standard error by the square root of the sample
sizes gives an expected standard error of about 0.049:

- a one-sided test at 5% has a power of about 0.68 against a true β_std of 0.103;
- it has a power of about 0.27 against a true β_std of 0.05;
- if the true effect is zero, the 90% interval (half-width about 0.080) falls within
  ±0.10 with a probability of only about 0.32.

An inconclusive outcome is therefore quite possible, and will be reported as such.
