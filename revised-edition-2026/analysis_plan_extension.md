# Pre-specified analysis plan — extension of the second revised edition

Written on 3 December 2026, **before** any of the computations below were run, and
committed on its own. The results, including null results, are reported in Section
"Seeking conclusive answers" of the revised edition and in `results.json`. Any departure
from this plan is reported there as a deviation.

## Why an extension

The second revised edition leaves two answers open. Tone does not predict GameStop's
returns, but the confidence interval is wide. The tone × abnormal volume interaction
(H3) is positive in the main sample (3.47, p = 0.029), but it is fragile. The aim
is to obtain conclusive answers in either direction, through more statistical power
or an equivalence test. Specifications are not to be searched until something becomes
significant.

## Conclusion criterion and equivalence bound (fixed for every test)

Every effect is expressed as a standardised coefficient, β_std: the change in the
outcome, in standard deviations, for a one-standard-deviation change in the regressor.

- **Effect:** the test rejects at 5% after a Holm correction within its family.
- **Conclusive null:** the 90% confidence interval lies inside (−0.10, +0.10). This is
  a two one-sided test (TOST) at 5%.
- **Inconclusive:** otherwise.

Justification of the bound 0.10. A predictor with β_std = 0.10 explains about 1% of the
variance of the outcome (R² ≈ β_std²). The research question asks whether sentiment
and retail activity *explain* price movements. A signal that explains less than 1% of
the day-to-day variance of returns or volatility does not, in any useful sense,
explain them. Effects inside the bound are therefore treated as economically
negligible for this question. The bound is the same for all tests and is not tuned.

## Part A — GameStop, Reddit tone (data and sample of the second revised edition)

**A1. Equivalence test for tone → next-day return.** This is the coefficient of
tone(t−1) in Table 5, column 1: FinBERT tone, main sample, close-to-close abnormal
return, Newey–West standard errors with 5 lags. β_std = coefficient / standard
deviation of the abnormal return in the same sample.

- Criterion: the one above.
- Secondary versions, reported but not used for the conclusion: VADER tone, and the
  open-to-close abnormal return.
- Disclosure: the point estimate and standard error of this coefficient are already
  public in the draft. This test is therefore not blind. Only the bound is chosen in
  advance, by the principle above.

**A2. Out-of-sample confirmation of H3 (tone × abnormal volume).**

- Data available: the public post-level data end on 31 December 2021 for r/GME, on 31
  January 2022 for r/DDintoGME and r/GMEJungle, and on 14 February 2022 for
  r/Superstonk. No other public source covers later dates.
- At most about 30 sessions, from 3 January to 14 February 2022, are outside the
  sample already used.
- Rule: compute the minimum detectable effect of a one-sided 5% test with 80% power,
  MDE = 2.49 × SE_oos, where SE_oos is the in-sample standard error scaled by
  √(n_in / n_oos).
  - If the MDE exceeds the in-sample estimate (3.47), the test is not run and H3's
    tone × volume result is reported as unconfirmable with public data.
  - Otherwise, a one-sided test at 5% is run on 2022 sessions.

## Part B — panel of meme stocks and matched non-meme peers, Wikipedia attention

**Stocks**, fixed before estimation, each meme stock with a matched non-meme company
of the same industry:

| Meme stock | Wikipedia page | Matched control | Wikipedia page |
|---|---|---|---|
| GME | GameStop | BBY | Best_Buy |
| AMC | AMC_Theatres | CNK | Cinemark_Theatres |
| BB | BlackBerry_Limited | OTEX | OpenText |
| NOK | Nokia | ERIC | Ericsson |
| KOSS | Koss_Corporation | SONO | Sonos |

Bed Bath & Beyond was considered and excluded before estimation because Yahoo Finance
no longer provides its price series. All ten pages have a complete daily series from
1 January 2019 to 31 December 2024, with no day at zero, so their titles were stable.

**Data**

- Attention: English Wikipedia daily page views, all access methods, user agents only,
  from the Wikimedia REST API (no account). The data are released under CC0, so the
  raw daily views are published in `data/`.
- Market data: Yahoo Finance, daily open, high, low, close and volume, 2019–2024. They
  are not redistributed.
- Estimation period: 2 January 2020 to 31 December 2024. 2019 is used only for market
  models and for the first baselines.

**Variables**, for stock i and session t:

- Views of calendar days are assigned to the next session, as for Reddit posts.
- WA(i,t), abnormal attention: log(1 + mean daily views over the session's calendar
  days), minus its mean over the previous 20 sessions.
- AR: close-to-close abnormal return. AR_oc: open-to-close abnormal return. Each comes
  from a market model on SPY estimated on 2019, separately for each part of the
  return.
- RV: Parkinson range volatility. AV: log volume minus its mean over the previous 20
  sessions.
- All variables are standardised within each stock over 2020–2024, so coefficients are
  β_std.

**Timing.** The views of session t's calendar days end before the open of session t+1,
whether dates are in UTC or in New York time. The predictive outcomes start at the
open of t+1 (open-to-close return, intraday range) or later (reversal window). For the
reverse direction, the price move of session t precedes the views of session t+1's
days.

**Estimator.** Pooled OLS with stock fixed effects. Driscoll–Kraay standard errors with
a Bartlett kernel: bandwidth 5 sessions, and 10 for B4, whose dependent variable
overlaps across days.

**Tests:**

| | Outcome | Main regressor | Controls | Expected sign |
|---|---|---|---|---|
| B1 prices → attention | WA(t+1) | abs(AR(t)) | WA(t), WA(t−1) | + |
| B2 attention → volatility | RV(t+1) | WA(t) | RV(t), mean RV(t−4..t), abs(AR(t)), AV(t) | + |
| B3 attention → next-day return | AR_oc(t+1) | WA(t) | AR(t), AV(t) | two-sided |
| B4 reversal | sum of AR(t+2..t+10) | WA(t) | AR(t), AV(t) | two-sided (− if attention-driven price pressure reverses) |
| B5 meme amplification (H3, panel form) | as B2 | WA(t) × Meme(i) | as B2, plus WA(t) | + |
| B6 meme difference in returns | as B3 | WA(t) × Meme(i) | as B3, plus WA(t) | two-sided |

**Multiple testing.** B1–B6 form one family, with a Holm correction at 5%. All tests are
two-sided, including those with an expected sign; the sign is used only for
interpretation. A1 is an equivalence test and is reported on its own.

**Robustness**, reported but not used for the conclusions:

- R1: 2022–2024 only, after the 2021 episode.
- R2: without GameStop.
- R3: close-to-close AR(t+1) in B3.
- R4: B1–B4 on meme stocks only and on controls only.

## Not done, and why

- GameStop alone on 2015–2024 with Wikipedia views. The panel contains GameStop, and a
  single stock would add little power.
- Any other source of Reddit text after February 2022: none is public without an
  account.
