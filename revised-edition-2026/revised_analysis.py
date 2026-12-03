"""
Revised analysis, second version (December 2026), for the NEOMA M.Sc dissertation
"Mirrors and Markets: Reflexivity Evidence of Retail Traders' Influence in Meme Stocks"
(Yann Simons, August 2024).

Inputs
- data/reddit_daily_2021.csv: daily aggregates (posts, distinct authors, comments, VADER and
  FinBERT tone) per forum, built by build_reddit_daily.py from the post-level files of
  Han (2022), "Reddit Dataset on Meme Stock: GameStop", Harvard Dataverse,
  doi:10.7910/DVN/TUMIPC (CC0), after removal of duplicate rows.
- data/reddit_daily_2021_audit.json: data-quality counts written by the same script.
- ../data/daily_reddit_sentiment.csv: the daily sentiment file used in 2024 (replication).
- Daily prices, ranges and volumes of GME, AMC, BB, NOK, KOSS, BBY, SPY and the VIX from
  Yahoo Finance (yfinance), downloaded once into market_daily_cache.csv (not redistributed).

Outputs: figures (fig/), LaTeX tables (tab/) and every number quoted in the text (results.json).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycwt
import statsmodels.api as sm
from arch.unitroot import ADF, KPSS
from statsmodels.tsa.api import VAR

HERE = Path(__file__).resolve().parent
REDDIT = HERE / "data" / "reddit_daily_2021.csv"
AUDIT = HERE / "data" / "reddit_daily_2021_audit.json"
ORIG = HERE.parent / "data" / "daily_reddit_sentiment.csv"
CACHE = HERE / "market_daily_cache.csv"
FIG, TAB = HERE / "fig", HERE / "tab"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 200})
np.random.seed(20240831)  # Monte Carlo significance of the wavelet coherence
R = {}
EVENT = pd.Timestamp("2021-01-28")        # purchase restrictions by Robinhood and other brokers
POST = pd.Timestamp("2021-02-08")         # first session after the squeeze window (11 Jan - 5 Feb 2021)
SS_START = pd.Timestamp("2021-04-05")     # r/Superstonk collection complete from this date
END = pd.Timestamp("2021-12-31")
MIN_POSTS = 20                            # sentiment of a session needs at least 20 posts
GAP_SHARE = 0.10                          # a day is incomplete when 10% of it or more is a collection gap
HAC_LAGS = 5
TICK = ["GME", "AMC", "BB", "NOK", "KOSS", "BBY", "SPY"]
MEME = ["AMC", "BB", "NOK", "KOSS"]
FORUMS = {"r_gme": "2021-01-04", "r_superstonk": "2021-04-05", "r_ddintogme": "2021-04-07",
          "r_gmejungle": "2021-07-14"}

# =========================================================================== market data
if not CACHE.exists():
    import yfinance as yf
    tk = TICK + ["^VIX"]
    raw = yf.download(tk, start="2019-01-01", end="2022-02-01", auto_adjust=True, progress=False,
                      group_by="ticker", threads=False)
    frames = []
    for t in tk:
        d = raw[t][["Open", "High", "Low", "Close", "Volume"]].copy()
        d.columns = [f"{t.replace('^', '')}_{c}" for c in d.columns]
        frames.append(d)
    px = pd.concat(frames, axis=1)
    px.index = pd.to_datetime(px.index).tz_localize(None)
    px.index.name = "date"
    px.dropna(subset=["GME_Close", "SPY_Close"]).to_csv(CACHE, float_format="%.6f")
px = pd.read_csv(CACHE, parse_dates=["date"], index_col="date")
ret = pd.DataFrame({t: 100 * np.log(px[f"{t}_Close"]).diff() for t in TICK})
# Parkinson (1980) range-based volatility, in percent per day
rv = pd.DataFrame({t: 100 * np.sqrt(np.log(px[f"{t}_High"] / px[f"{t}_Low"]) ** 2 / (4 * np.log(2)))
                   for t in TICK})
lvol = pd.DataFrame({t: np.log(px[f"{t}_Volume"]) for t in TICK})
abvol = lvol - lvol.shift(1).rolling(20, min_periods=10).mean()   # abnormal log volume
dvix = 100 * np.log(px["VIX_Close"]).diff()

# market model estimated on 2019, before the episode
est = ret.loc["2019-01-03":"2019-12-31"]
ar = pd.DataFrame(index=ret.index)
R["market_model"] = {}
for t in TICK:
    if t == "SPY":
        ar[t] = ret[t]
        continue
    m = sm.OLS(est[t], sm.add_constant(est["SPY"]), missing="drop").fit()
    ar[t] = ret[t] - m.params["const"] - m.params["SPY"] * ret["SPY"]
    R["market_model"][t] = {"alpha": float(m.params["const"]), "beta": float(m.params["SPY"]),
                            "sigma": float(np.sqrt(m.scale)), "n": int(m.nobs)}
# the two parts of GME's daily return: overnight (close t-1 -> open t) and open-to-close (open t ->
# close t), each with its own 2019 market model
ret_on = pd.DataFrame({t: 100 * np.log(px[f"{t}_Open"] / px[f"{t}_Close"].shift(1)) for t in ["GME", "SPY"]})
ret_oc = pd.DataFrame({t: 100 * np.log(px[f"{t}_Close"] / px[f"{t}_Open"]) for t in ["GME", "SPY"]})
for nm_, rr in [("on", ret_on), ("oc", ret_oc)]:
    e_ = rr.loc["2019-01-03":"2019-12-31"]
    m = sm.OLS(e_["GME"], sm.add_constant(e_["SPY"]), missing="drop").fit()
    ar["GME_" + nm_] = rr["GME"] - m.params["const"] - m.params["SPY"] * rr["SPY"]

# =========================================================================== 1. replication of 2024
s0 = pd.read_csv(ORIG, parse_dates=["date"], index_col="date")
rep = pd.DataFrame({"Close": px.loc["2020-01-01":"2021-12-30", "GME_Close"],
                    "Volume": px.loc["2020-01-01":"2021-12-30", "GME_Volume"],
                    "VIX": px.loc["2020-01-01":"2021-12-30", "VIX_Close"]})
rep["Sentiment"] = s0["sentiment_combined"].reindex(rep.index).bfill()
rep = rep.dropna()
Xrep = sm.add_constant(rep[["Volume", "Sentiment", "VIX"]])
m_rep = sm.OLS(rep["Close"], Xrep).fit()
imputed = rep.index < s0.index.min()
R["rep"] = {"n": int(m_rep.nobs), "r2": float(m_rep.rsquared), "F": float(m_rep.fvalue),
            "coef": {k: float(v) for k, v in m_rep.params.items()},
            "p": {k: float(v) for k, v in m_rep.pvalues.items()},
            "cond": float(np.linalg.cond(Xrep.values)),
            "corr_close_sent": float(rep["Close"].corr(rep["Sentiment"])),
            "n_imputed": int(imputed.sum()), "share_imputed": float(imputed.mean()),
            "first_value": float(s0["sentiment_combined"].iloc[0]),
            "first_posts": int(s0["r_gme_posts"].iloc[0]),
            "corr_close_sent_observed": float(rep.loc[~imputed, "Close"].corr(rep.loc[~imputed, "Sentiment"])),
            "sent_mean": float(rep["Sentiment"].mean()), "sent_median": float(rep["Sentiment"].median())}
R["rep"]["adf_p_logclose"] = float(ADF(np.log(rep["Close"]), trend="c", method="aic").pvalue)

fig, ax = plt.subplots(2, 1, figsize=(6.3, 3.6), sharex=True)
ax[0].plot(rep.index, rep["Close"], color="k", lw=0.9)
ax[0].set_ylabel("GME close (US\\$)")
ax[1].plot(rep.index[imputed], rep["Sentiment"][imputed], color="0.6", lw=1.2, label="back-filled (2020)")
ax[1].plot(rep.index[~imputed], rep["Sentiment"][~imputed], color="k", lw=0.7, label="observed (2021)")
ax[1].set_ylabel("Sentiment (2024 file)")
ax[1].legend(frameon=False, loc="center left")
for a in ax:
    a.axvline(EVENT, color="0.4", ls=":", lw=0.8)
fig.align_ylabels()
ax[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.savefig(FIG / "fig1_replication_series.pdf")
plt.close(fig)

# =========================================================================== 2. data audit
audit = json.load(open(AUDIT, encoding="utf-8"))
R["audit"] = audit
rd = pd.read_csv(REDDIT, parse_dates=["date"])
rd = rd[rd["date"] <= END]
# collection gaps, located from the order of Reddit's post ids by build_reddit_daily.py: a calendar
# day is incomplete when at least GAP_SHARE of it falls in a gap; sessions containing such a day
# get no Reddit value
ig = audit["intraday_gaps"]
share_day = pd.Series(ig["missing_share_by_day"], dtype=float)
share_day.index = pd.to_datetime(share_day.index)
gap_days = share_day.index[share_day >= GAP_SHARE].sort_values()
R["gap_days"] = [d.strftime("%Y-%m-%d") for d in gap_days]
R["gap_full_days"] = int((share_day >= 0.9).sum())
R["gap_events"] = len(ig["gaps"])
R["gap_min_length"] = float(min(g_["length_days"] for g_ in ig["gaps"]))
R["gap_partial_days"] = [d.strftime("%Y-%m-%d") for d in share_day.index[(share_day >= GAP_SHARE) & (share_day < 0.9)]]
GAPS = []                                  # consecutive gap days as (first, last) ranges
for d in gap_days:
    if GAPS and (d - GAPS[-1][1]).days == 1:
        GAPS[-1][1] = d
    else:
        GAPS.append([d, d])


def shade(ax_):
    for a0, a1 in GAPS:
        ax_.axvspan(a0 - pd.Timedelta(hours=12), a1 + pd.Timedelta(hours=12), color="0.86", lw=0)


# what the 2024 file (and the first revised edition) counted for r/GME
o_gme = s0["r_gme_posts"].dropna()
d_gme = rd[rd["subreddit"] == "r_gme"].set_index("date")["posts"]
cmp_ = pd.concat([o_gme.rename("file2024"), d_gme.rename("unique")], axis=1).loc[:"2021-08-26"].fillna(0)
R["dup_2024"] = {"rows": int(o_gme.sum()), "unique": int(cmp_["unique"].sum()),
                 "days_inflated": int((cmp_["file2024"] > cmp_["unique"]).sum()),
                 "days_observed": int((cmp_["unique"] > 0).sum()),
                 "max_ratio": float((cmp_["file2024"] / cmp_["unique"].replace(0, np.nan)).max()),
                 "rows_apr_jun": int(cmp_.loc["2021-04-01":"2021-06-30", "file2024"].sum()),
                 "unique_apr_jun": int(cmp_.loc["2021-04-01":"2021-06-30", "unique"].sum()),
                 "corr_daily_vader_2024_vs_unique": float(pd.concat(
                     [s0["r_gme_mean"], rd[rd["subreddit"] == "r_gme"].set_index("date")["vader_mean"]],
                     axis=1).dropna().corr().iloc[0, 1])}

# Figure 2: raw versus de-duplicated daily posts (r/GME) and the other forums
fig, ax = plt.subplots(figsize=(6.3, 2.7))
ax.semilogy(cmp_.index, cmp_["file2024"].replace(0, np.nan), color="0.65", lw=0.9,
            label="r/GME, rows in the 2023 release (used in 2024)")
for f, ls, lab in [("r_gme", "-", "r/GME, unique posts"), ("r_superstonk", "--", "r/Superstonk"),
                   ("r_gmejungle", ":", "r/GMEJungle"), ("r_ddintogme", "-.", "r/DDintoGME")]:
    sr = rd[rd["subreddit"] == f].set_index("date")["posts"]
    ax.semilogy(sr.index, sr, color="k", lw=0.7, ls=ls, label=lab)
shade(ax)
ax.set_ylabel("Posts per day (log scale)")
ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
fig.savefig(FIG / "fig2_data_audit.pdf")
plt.close(fig)

# =========================================================================== 3. Reddit -> trading sessions
tdays = px.index
rd["session"] = tdays[tdays.searchsorted(rd["date"])]   # posts of day d belong to the next session >= d
ndays = pd.Series((tdays[1:] - tdays[:-1]).days, index=tdays[1:])
S21 = tdays[(tdays >= "2021-01-04") & (tdays <= END)]


def tone_series(mean_col, sd_col, n_col):
    """Post-weighted mean tone per session, net of each forum's 2021 mean tone, and its sampling variance."""
    d = rd.dropna(subset=[mean_col]).copy()
    d = d[d[n_col] > 0]
    mu = d.groupby("subreddit").apply(lambda g: np.average(g[mean_col], weights=g[n_col]))
    d["dev"] = d[mean_col] - d["subreddit"].map(mu)
    d["w_dev"] = d["dev"] * d[n_col]
    d["w_raw"] = d[mean_col] * d[n_col]
    d["ss_within"] = (d[n_col] - 1).clip(lower=0) * d[sd_col].fillna(0) ** 2
    g = d.groupby("session")
    N = g[n_col].sum()
    S = g["w_dev"].sum() / N
    raw = g["w_raw"].sum() / N
    d["ss_between"] = d[n_col] * (d["dev"] - d["session"].map(S)) ** 2
    V = (d.groupby("session")["ss_within"].sum() + d.groupby("session")["ss_between"].sum()) / (N - 1)
    out = pd.DataFrame({"S": S, "raw": raw, "N": N, "se2": V / N}).reindex(S21)
    out.loc[out["N"] < MIN_POSTS, ["S", "raw", "se2"]] = np.nan
    return out, {k: float(v) for k, v in mu.items()}


tf, R["forum_mean_finbert"] = tone_series("finbert_tone_mean", "finbert_tone_sd", "finbert_scored")
tv, R["forum_mean_vader"] = tone_series("vader_mean", "vader_sd", "posts")

# attention: posts per calendar day, forum by forum, relative to the forum's previous 20 sessions
pp = rd.pivot_table(index="session", columns="subreddit", values="posts", aggfunc="sum").reindex(S21)
au = rd.pivot_table(index="session", columns="subreddit", values="authors", aggfunc="sum").reindex(S21)
gap = pd.Series(S21.isin(tdays[tdays.searchsorted(gap_days)]), index=S21)   # sessions with a gap day
for f, start in FORUMS.items():
    cov = (S21 >= pd.Timestamp(start)) & ~gap.values
    pp[f] = pp[f].where(cov, np.nan).fillna(0).where(cov)
    au[f] = au[f].where(cov, np.nan).fillna(0).where(cov)
nd = ndays.reindex(S21).values[:, None]
lp_ = np.log1p(pp / nd)
base = lp_.shift(1).rolling(20, min_periods=10).mean()
wgt = pp.shift(1).rolling(20, min_periods=10).sum().where(base.notna())
AA = ((lp_ - base) * wgt).sum(axis=1, min_count=1) / wgt.sum(axis=1, min_count=1)
la_ = np.log1p(au / nd)
base_a = la_.shift(1).rolling(20, min_periods=10).mean()
wgt_a = au.shift(1).rolling(20, min_periods=10).sum().where(base_a.notna())
AU = ((la_ - base_a) * wgt_a).sum(axis=1, min_count=1) / wgt_a.sum(axis=1, min_count=1)
R["gap_sessions"] = [d.strftime("%d %b") for d in S21[gap.values]]
for c in ["S", "raw", "se2"]:
    tf.loc[gap.values, c] = np.nan
    tv.loc[gap.values, c] = np.nan

P = pd.DataFrame(index=S21)
P["R"], P["AR"], P["RV"], P["AV"] = ret["GME"], ar["GME"], rv["GME"], abvol["GME"]
P["ARoc"], P["ARon"] = ar["GME_oc"], ar["GME_on"]
P["dVIX"] = dvix
P["S"], P["SV"] = tf["S"], tv["S"]
P["S_raw"], P["SV_raw"] = tf["raw"], tv["raw"]
P["se2_S"], P["se2_SV"] = tf["se2"], tv["se2"]
P["N"] = tv["N"]
P["AA"], P["AU"] = AA, AU
P["posts_day"] = pp.sum(axis=1, min_count=1) / ndays.reindex(S21)
P = P.loc["2021-01-05":END]
main = P.dropna(subset=["AR", "RV", "AV", "S", "SV", "AA", "dVIX"])
R["main"] = {"n": len(main), "first": main.index.min().strftime("%d %B %Y"),
             "last": main.index.max().strftime("%d %B %Y"), "n_post": int((main.index >= POST).sum()),
             "n_ss": int((main.index >= SS_START).sum()), "n_sessions_2021": int(len(P)),
             "posts_total": int(rd["posts"].sum()),
             "n_gap": int(gap.sum()), "n_thin": int((tv["N"].reindex(P.index) < MIN_POSTS).sum())}

# =========================================================================== 4. sentiment measurement
tl = audit["title_level"]


def meas(col_raw, col_s, se2):
    x = main[col_s]
    return {"mean_raw": float(main[col_raw].mean()), "sd_raw": float(main[col_raw].std()),
            "sd_S": float(x.std()), "ar1": float(x.autocorr(1)),
            "reliability": float(1 - main[se2].mean() / x.var()),
            "reliability_post": float(1 - main.loc[main.index >= POST, se2].mean()
                                      / main.loc[main.index >= POST, col_s].var())}


R["meas"] = {"vader": meas("SV_raw", "SV", "se2_SV"), "finbert": meas("S_raw", "S", "se2_S"),
             "corr_daily": float(main["S"].corr(main["SV"])),
             "corr_daily_post": float(main.loc[main.index >= POST, "S"].corr(main.loc[main.index >= POST, "SV"]))}
with open(TAB / "tab2_sentiment_measures.tex", "w") as f:
    f.write("\\begin{tabular}{lcc}\n\\toprule\n & VADER (dataset) & FinBERT \\\\\n\\midrule\n")
    f.write("\\multicolumn{3}{l}{\\emph{Post titles}} \\\\\n")
    f.write(f"Positive titles (\\%) & {100 * tl['vader_pos']:.1f} & {100 * tl['finbert_pos']:.1f} \\\\\n")
    f.write(f"Negative titles (\\%) & {100 * tl['vader_neg']:.1f} & {100 * tl['finbert_neg']:.1f} \\\\\n")
    f.write(f"Neutral titles (\\%) & {100 * tl['vader_neutral']:.1f} & {100 * tl['finbert_neutral']:.1f} \\\\\n")
    f.write(f"Standard deviation of title scores & {tl['vader_sd']:.3f} & {tl['finbert_sd']:.3f} \\\\\n")
    f.write("\\multicolumn{3}{l}{\\emph{Session series (main sample)}} \\\\\n")
    v, b = R["meas"]["vader"], R["meas"]["finbert"]
    f.write(f"Mean tone & {v['mean_raw']:.3f} & {b['mean_raw']:.3f} \\\\\n")
    f.write(f"Standard deviation & {v['sd_S']:.3f} & {b['sd_S']:.3f} \\\\\n")
    f.write(f"First-order autocorrelation & {v['ar1']:.2f} & {b['ar1']:.2f} \\\\\n")
    f.write(f"Reliability (signal share of variance) & {v['reliability']:.2f} & {b['reliability']:.2f} \\\\\n")
    f.write(f"\\quad from 8 February 2021 & {v['reliability_post']:.2f} & {b['reliability_post']:.2f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# Table 1: data audit
names = {"r_gme": "r/GME", "r_superstonk": "r/Superstonk", "r_ddintogme": "r/DDintoGME",
         "r_gmejungle": "r/GMEJungle"}
with open(TAB / "tab1_data_audit.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrll}\n\\toprule\nForum & Rows & Exact duplicates & Posts used & First day & "
            "Last day \\\\\n\\midrule\n")
    for k, lab in names.items():
        a = audit[k]
        fd = pd.Timestamp(a["first_date"]).strftime("%d %b %Y")
        ld = pd.Timestamp(a["last_date"]).strftime("%d %b %Y")
        f.write(f"{lab} & {a['rows_raw']:,} & {a['exact_duplicate_rows']:,} & {a['posts_used']:,} & {fd} & {ld} \\\\\n")
    t = audit["temple_2023_rgme"]
    f.write("\\midrule\n")
    f.write(f"r/GME, 2023 release & {t['rows']:,} & {t['exact_duplicate_rows']:,} & {t['unique_posts']:,} & "
            f"04 Jan 2021 & {pd.Timestamp(t['last_date']).strftime('%d %b %Y')} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# =========================================================================== 5. descriptive statistics, unit roots
cols = {"Abnormal return (\\%)": main["AR"], "Range volatility (\\%)": main["RV"],
        "Abnormal volume": main["AV"], "Tone, FinBERT": main["S_raw"], "Tone, VADER": main["SV_raw"],
        "Posts per day": main["posts_day"], "Abnormal attention": main["AA"]}
t1 = pd.DataFrame({k: [v.mean(), v.median(), v.std(), v.min(), v.max(), v.skew(), v.kurt() + 3]
                   for k, v in cols.items()},
                  index=["Mean", "Median", "Std. dev.", "Min", "Max", "Skewness", "Kurtosis"])
R["desc"] = {k: dict(zip(t1.index, map(float, t1[k]))) for k in t1.columns}


def fmt(x, c, i):
    if c == "Posts per day" and i not in ("Skewness", "Kurtosis"):
        return f"{x:,.0f}"
    return f"{x:.2f}" if abs(x) >= 10 else f"{x:.3f}"


with open(TAB / "tab3_descriptive.tex", "w") as f:
    f.write("\\begin{tabular}{l" + "r" * 7 + "}\n\\toprule\n & " + " & ".join(
        ["\\shortstack{Abnormal\\\\return (\\%)}", "\\shortstack{Range\\\\volatility (\\%)}",
         "\\shortstack{Abnormal\\\\volume}", "\\shortstack{Tone\\\\FinBERT}", "\\shortstack{Tone\\\\VADER}",
         "\\shortstack{Posts\\\\per day}", "\\shortstack{Abnormal\\\\attention}"]) + " \\\\\n\\midrule\n")
    for i, row in t1.iterrows():
        f.write(f"{i} & " + " & ".join(fmt(v, c, i) for c, v in row.items()) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

rows, R["unitroot"] = [], {}
for name, ser in [("GME log price, 2020--2021", np.log(rep["Close"])),
                  ("Abnormal return", main["AR"]), ("Range volatility", main["RV"]),
                  ("Abnormal volume", main["AV"]), ("Tone, FinBERT", main["S"]), ("Tone, VADER", main["SV"]),
                  ("Abnormal attention", main["AA"])]:
    a, k = ADF(ser.dropna(), trend="c", method="aic"), KPSS(ser.dropna(), trend="c")
    b = ADF(ser.dropna(), trend="c", method="bic")
    rows.append((name, a.lags, a.stat, a.pvalue, b.lags, b.stat, b.pvalue, k.stat, k.pvalue))
    R["unitroot"][name] = {"adf_p": float(a.pvalue), "adf_lags": int(a.lags), "adf_bic_p": float(b.pvalue),
                           "adf_bic_lags": int(b.lags), "kpss_p": float(k.pvalue)}
with open(TAB / "tabA1_unitroot.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{ADF, lags by AIC} & "
            "\\multicolumn{3}{c}{ADF, lags by BIC} & \\multicolumn{2}{c}{KPSS} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}\n"
            "Series & lags & stat. & $p$ & lags & stat. & $p$ & stat. & $p$ \\\\\n\\midrule\n")
    for r_ in rows:
        f.write(f"{r_[0]} & {r_[1]} & {r_[2]:.2f} & {r_[3]:.3f} & {r_[4]} & {r_[5]:.2f} & {r_[6]:.3f} & "
                f"{r_[7]:.3f} & {r_[8]:.3f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# Figure 3: the 2021 panel
fig, ax = plt.subplots(4, 1, figsize=(6.3, 5.0), sharex=True)
ax[0].plot(P.index, P["AR"], color="k", lw=0.6)
ax[0].set_ylabel("Abnormal\nreturn (%)")
ax[1].plot(P.index, P["posts_day"], color="k", lw=0.6)
ax[1].set_yscale("log")
ax[1].set_ylabel("Posts per day\n(log scale)")
ax[2].plot(P.index, P["AA"], color="k", lw=0.6)
ax[2].set_ylabel("Abnormal\nattention")
z = lambda s: (s - s.mean()) / s.std()
ax[3].plot(P.index, z(P["S"]), color="k", lw=0.6, label="FinBERT")
ax[3].plot(P.index, z(P["SV"]), color="0.6", lw=0.6, label="VADER")
ax[3].set_ylabel("Tone\n(standardised)")
fig.legend(*ax[3].get_legend_handles_labels(), frameon=False, ncol=2, loc="lower center",
           bbox_to_anchor=(0.55, -0.03), fontsize=7)
for a in ax:
    a.axvline(EVENT, color="0.4", ls=":", lw=0.8)
    shade(a)
fig.align_ylabels()
ax[3].xaxis.set_major_locator(mdates.MonthLocator())
ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
fig.savefig(FIG / "fig3_panel_2021.pdf")
plt.close(fig)

# =========================================================================== 6. event study, 28 January 2021
ev_i = tdays.get_loc(EVENT)
win = tdays[ev_i - 10: ev_i + 11]
R["event"] = {"cars": {}}
car_path = {}
for t in ["GME"] + MEME + ["BBY"]:
    a = ar.loc[win, t]
    sig = R["market_model"][t]["sigma"]
    car_path[t] = a.cumsum().values
    out = {}
    for lab, (lo, hi) in {"pre": (-10, -1), "day0": (0, 0), "post": (1, 10)}.items():
        seg = ar[t].iloc[ev_i + lo: ev_i + hi + 1]
        car = float(seg.sum())
        out[lab] = {"car": car, "t": car / (sig * np.sqrt(len(seg)))}
    R["event"]["cars"][t] = out
with open(TAB / "tab4_event_study.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrr}\n\\toprule\n & CAR $[-10,-1]$ & AR day 0 & CAR $[+1,+10]$ & "
            "\\shortstack{2019 daily\\\\residual s.d.} \\\\\n\\midrule\n")
    for t in ["GME"] + MEME + ["BBY"]:
        o = R["event"]["cars"][t]
        lab = t + (" (non-meme control)" if t == "BBY" else "")
        z1 = lambda x: f"{round(x, 1) + 0.0:.1f}"     # no "-0.0"
        f.write(f"{lab} & {z1(o['pre']['car'])} & {z1(o['day0']['car'])} & {z1(o['post']['car'])} & "
                f"{z1(R['market_model'][t]['sigma'])} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# Reddit around the event, r/GME, calendar days
g_d = rd[rd["subreddit"] == "r_gme"].set_index("date")
R["event"]["posts"] = {d.strftime("%d %b"): int(g_d.loc[d, "posts"]) for d in
                       pd.date_range("2021-01-21", "2021-02-05") if d in g_d.index}
R["event"]["returns"] = {d.strftime("%d %b"): float(ret.loc[d, "GME"]) for d in tdays[ev_i - 5: ev_i + 6]}


def welch(d1, d2, mcol, sdcol, ncol):
    a, b = g_d.loc[pd.Timestamp(d1)], g_d.loc[pd.Timestamp(d2)]
    diff = b[mcol] - a[mcol]
    se = np.sqrt(a[sdcol] ** 2 / a[ncol] + b[sdcol] ** 2 / b[ncol])
    return {"from": float(a[mcol]), "to": float(b[mcol]), "diff": float(diff), "t": float(diff / se),
            "n_from": int(a[ncol]), "n_to": int(b[ncol])}


R["event"]["tone"] = {}
R["event"]["missing_share"] = {d.strftime("%d %b"): float(share_day.get(d, 0.0))
                               for d in pd.date_range("2021-01-25", "2021-02-03")}
for d2 in ["2021-01-28", "2021-01-29", "2021-02-01", "2021-02-02"]:
    R["event"]["tone"][d2] = {"finbert": welch("2021-01-27", d2, "finbert_tone_mean", "finbert_tone_sd",
                                               "finbert_scored"),
                              "vader": welch("2021-01-27", d2, "vader_mean", "vader_sd", "posts")}

fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5))
x = np.arange(-10, 11)
for t, ls, c in [("GME", "-", "k"), ("AMC", "--", "k"), ("BB", "-.", "0.4"), ("NOK", ":", "0.4"),
                 ("KOSS", "--", "0.6"), ("BBY", "-", "0.7")]:
    ax[0].plot(x, car_path[t], ls=ls, color=c, lw=0.9, label=t)
ax[0].axvline(0, color="0.4", ls=":", lw=0.8)
ax[0].set_xlabel("Sessions relative to 28 January 2021")
ax[0].set_ylabel("Cumulative abnormal return (%)")
ax[0].legend(frameon=False, fontsize=6, ncol=3, loc="upper left", bbox_to_anchor=(0.0, 1.18))
dd = g_d.loc["2021-01-20":"2021-02-12"]
inc = dd.index.isin(gap_days)
ax[1].bar(dd.index[~inc], dd.loc[~inc, "posts"], color="0.8", width=0.8)
ax[1].bar(dd.index[inc], dd.loc[inc, "posts"], color="white", edgecolor="0.5", hatch="////", lw=0.5, width=0.8)
ax[1].set_xlim(pd.Timestamp("2021-01-19"), pd.Timestamp("2021-02-13"))
ax[1].set_ylabel("r/GME posts per day")
ax2 = ax[1].twinx()
ok = dd["posts"] >= 50
ax2.plot(dd.index[ok], dd.loc[ok, "finbert_tone_mean"], color="k", lw=0.9, marker="o", ms=2, label="FinBERT")
ax2.plot(dd.index[ok], dd.loc[ok, "vader_mean"], color="0.45", lw=0.9, marker="s", ms=2, label="VADER")
ax2.set_ylabel("Mean tone (days with 50+ posts)")
ax2.spines["right"].set_visible(True)
ax2.legend(frameon=False, fontsize=6, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.18))
ax[1].axvline(EVENT, color="0.4", ls=":", lw=0.8)
ax[1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
fig.tight_layout()
fig.savefig(FIG / "fig4_event_study.pdf")
plt.close(fig)

# =========================================================================== 7. regressions
V = ["AR", "RV", "AV", "S", "AA"]
Z = main.copy()
sd_ = {c: float(main[c].std()) for c in ["S", "SV", "AA", "AU", "AV"]}
R["sd"] = sd_
for c in ["S", "SV", "AA", "AU", "AV"]:
    P["z" + c] = (P[c] - main[c].mean()) / main[c].std()   # standardised on the main sample
for c in ["AR", "RV", "zS", "zSV", "zAA", "zAU", "zAV", "dVIX"]:
    for k in range(1, 6):
        P[f"{c}_l{k}"] = P[c].shift(k)
P["RV5_l1"] = P["RV"].shift(1).rolling(5).mean()
for a_, b_ in [("zS", "zAV"), ("zS", "zAA"), ("zSV", "zAV"), ("zSV", "zAA")]:
    P[f"{a_}x{b_}"] = P[a_] * P[b_]
    P[f"{a_}x{b_}_l1"] = P[f"{a_}x{b_}"].shift(1)
D = P.loc[main.index]


def hac(y, X, data):
    d = data[[y] + X].dropna()
    return sm.OLS(d[y], sm.add_constant(d[X])).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})


def store(m):
    return {"n": int(m.nobs), "r2": float(m.rsquared),
            "coef": {k: [float(m.params[k]), float(m.bse[k]), float(m.pvalues[k])] for k in m.params.index}}


pred = ["zS_l1", "zAA_l1", "AR_l1", "zAV_l1", "dVIX_l1"]
amp = pred + ["zSxzAV_l1", "zSxzAA_l1"]
cont = ["zS", "zAA", "zAV", "zSxzAV", "zSxzAA", "dVIX"]
volm = ["zAA_l1", "zS_l1", "RV_l1", "RV5_l1", "zAV_l1", "dVIX_l1"]
post = D.index >= POST
M = {"m1": hac("AR", pred, D), "m2": hac("AR", pred, D[post]), "m3": hac("AR", amp, D),
     "m4": hac("AR", cont, D), "m5": hac("RV", volm, D), "m6": hac("RV", volm, D[post])}
for k, m in M.items():
    R[k] = store(m)
# VADER and author-based attention versions of the key models
sw = lambda L: [c.replace("zS", "zSV") if c.startswith("zS") else c for c in L]
R["m1_vader"] = store(hac("AR", sw(pred), D))
R["m2_vader"] = store(hac("AR", sw(pred), D[post]))
R["m3_vader"] = store(hac("AR", sw(amp), D))
R["m4_vader"] = store(hac("AR", sw(cont), D))
R["m5_vader"] = store(hac("RV", sw(volm), D))
au_ = lambda L: [c.replace("zAA", "zAU") for c in L]
R["m1_authors"] = store(hac("AR", au_(pred), D))
R["m5_authors"] = store(hac("RV", au_(volm), D))
# robustness: winsorised abnormal returns (1st/99th percentiles of the main sample)
lo, hi = D["AR"].quantile([0.01, 0.99])
Dw = D.assign(AR=D["AR"].clip(lo, hi), AR_l1=D["AR_l1"].clip(lo, hi))
R["m1_wins"] = store(hac("AR", pred, Dw))
R["m3_wins"] = store(hac("AR", amp, Dw))
R["m4_wins"] = store(hac("AR", cont, Dw))


def stars(p):
    return "^{***}" if p < 0.01 else "^{**}" if p < 0.05 else "^{*}" if p < 0.10 else ""


# robustness of the key coefficients (appendix table)
def key_coefs(data, tone="zS", att="zAA", y="AR", vol=True):
    r_ = lambda L: [c.replace("zSx", tone + "x").replace("xzAA", "x" + att).replace("zAA_l1", att + "_l1")
                    .replace("zS_l1", tone + "_l1") for c in L]
    for a_, b_ in [(tone, "zAV"), (tone, att)]:
        if f"{a_}x{b_}_l1" not in data:
            data = data.assign(**{f"{a_}x{b_}_l1": (P[a_] * P[b_]).shift(1).reindex(data.index)})
    m1_, m3_ = hac(y, r_(pred), data), hac(y, r_(amp), data)
    get = lambda m, v: [float(m.params[v]), float(m.bse[v]), float(m.pvalues[v])]
    out = {"tone": get(m1_, tone + "_l1"), "att": get(m1_, att + "_l1"),
           "tone_x_vol": get(m3_, f"{tone}xzAV_l1"), "tone_x_att": get(m3_, f"{tone}x{att}_l1"),
           "att_vol": None, "n": int(m1_.nobs)}
    if vol:
        out["att_vol"] = get(hac("RV", r_(volm), data), att + "_l1")
    return out


# the two parts of the return: only the open-to-close part starts after every post of session t-1
R["m1_oc"], R["m1_on"] = store(hac("ARoc", pred, D)), store(hac("ARon", pred, D))
R["m2_oc"], R["m2_on"] = store(hac("ARoc", pred, D[post])), store(hac("ARon", pred, D[post]))
R["robust"] = {"base": key_coefs(D), "oc": key_coefs(D, y="ARoc", vol=False),
               "on": key_coefs(D, y="ARon", vol=False), "vader": key_coefs(D, tone="zSV"),
               "authors": key_coefs(D, att="zAU"), "wins": key_coefs(Dw), "post": key_coefs(D[post]),
               "oc_post": key_coefs(D[post], y="ARoc", vol=False), "ss": key_coefs(D[D.index >= SS_START])}
rob_lab = [("base", "Baseline (FinBERT, main sample)"), ("oc", "Open-to-close return"),
           ("on", "Overnight return"), ("vader", "VADER tone"),
           ("authors", "Attention: distinct authors"), ("wins", "Winsorised returns (1\\%, 99\\%)"),
           ("post", "From 8 February 2021"), ("oc_post", "Open-to-close, from 8 February"),
           ("ss", "From 5 April 2021")]
with open(TAB / "tabA2_robustness.tex", "w") as f:
    f.write("\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{4}{c}{Abnormal return$_t$} & "
            "Volatility$_t$ & \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-6}\n"
            "Specification & Tone$_{t-1}$ & \\shortstack{Atten-\\\\tion$_{t-1}$} & \\shortstack{Tone $\\times$\\\\volume} & "
            "\\shortstack{Tone $\\times$\\\\attention} & \\shortstack{Atten-\\\\tion$_{t-1}$} & $N$ \\\\\n\\midrule\n")
    for k, lb in rob_lab:
        o = R["robust"][k]
        ks_ = ["tone", "att", "tone_x_vol", "tone_x_att", "att_vol"]
        cells = [f"${o[v][0]:.2f}{stars(o[v][2])}$" if o[v] else "" for v in ks_]
        f.write(f"{lb} & " + " & ".join(cells) + f" & {o['n']} \\\\\n")
        f.write(" & " + " & ".join(f"$({o[v][1]:.2f})$" if o[v] else "" for v in ks_) + " & \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")


labels = [("zS_l1", "Tone$_{t-1}$"), ("zAA_l1", "Attention$_{t-1}$"), ("zAV_l1", "Abn.\\ volume$_{t-1}$"),
          ("zSxzAV_l1", "Tone$_{t-1}\\times$volume$_{t-1}$"), ("zSxzAA_l1", "Tone$_{t-1}\\times$attention$_{t-1}$"),
          ("AR_l1", "Abn.\\ return$_{t-1}$"), ("RV_l1", "Volatility$_{t-1}$"), ("RV5_l1", "Volatility, 5-day mean$_{t-1}$"),
          ("dVIX_l1", "VIX change$_{t-1}$"),
          ("zS", "Tone$_t$"), ("zAA", "Attention$_t$"), ("zAV", "Abn.\\ volume$_t$"),
          ("zSxzAV", "Tone$_t\\times$volume$_t$"), ("zSxzAA", "Tone$_t\\times$attention$_t$"),
          ("dVIX", "VIX change$_t$"), ("const", "Constant")]
order = ["m1", "m2", "m3", "m4", "m5", "m6"]
with open(TAB / "tab5_regressions.tex", "w") as f:
    f.write("\\begin{tabular}{l" + "c" * 6 + "}\n\\toprule\n & \\multicolumn{4}{c}{Abnormal return$_t$ (\\%)} & "
            "\\multicolumn{2}{c}{Volatility$_t$ (\\%)} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\n"
            " & (1) & (2) & (3) & (4) & (5) & (6) \\\\\n"
            " & predictive & from 8 Feb & amplification & same day & predictive & from 8 Feb \\\\\n\\midrule\n")
    for k, lbl in labels:
        cells, ses = [], []
        for nm in order:
            m = M[nm]
            if k in m.params.index:
                cells.append(f"${m.params[k]:.2f}{stars(m.pvalues[k])}$")
                ses.append(f"$({m.bse[k]:.2f})$")
            else:
                cells.append("")
                ses.append("")
        if any(cells):
            f.write(f"{lbl} & " + " & ".join(cells) + " \\\\\n & " + " & ".join(ses) + " \\\\\n")
    f.write("\\midrule\n$R^2$ & " + " & ".join(f"{M[n].rsquared:.3f}" for n in order) + " \\\\\n")
    f.write("Observations & " + " & ".join(str(int(M[n].nobs)) for n in order) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# =========================================================================== 8. two-way predictability (Granger)
sel = VAR(main[V]).select_order(maxlags=8)
P_BIC, P_AIC = max(1, int(sel.bic)), max(1, int(sel.aic))
R["lag_bic"], R["lag_aic"] = P_BIC, P_AIC
for c in ["S", "SV", "AA", "AV"]:
    for k in range(1, 6):
        P[f"{c}_l{k}"] = P[c].shift(k)
D = P.loc[main.index]


def granger(y, x, p, data, system=V):
    X = [f"{v}_l{k}" for v in system for k in range(1, p + 1)] + ["dVIX"]
    m = hac(y, X, data)
    names_ = [f"{x}_l{k}" for k in range(1, p + 1)]
    w = m.wald_test(" = 0, ".join(names_) + " = 0", scalar=True)
    return {"stat": float(w.statistic), "p": float(w.pvalue), "df": p, "n": int(m.nobs),
            "sum": float(sum(m.params[n] for n in names_)),
            "first": pd.Timestamp(m.model.data.row_labels[0]).strftime("%d %B %Y")}


pairs = [("S", "AR"), ("AR", "S"), ("AA", "AR"), ("AR", "AA"), ("AA", "RV"), ("RV", "AA"),
         ("AA", "AV"), ("AV", "AA")]
lab = {"S": "Tone", "AR": "Abn.\\ return", "AA": "Attention", "RV": "Volatility", "AV": "Abn.\\ volume"}
R["granger"] = {}
for x_, y_ in pairs:
    R["granger"][f"{x_}->{y_}"] = {
        "full_bic": granger(y_, x_, P_BIC, D), "full_5": granger(y_, x_, 5, D),
        "post_bic": granger(y_, x_, P_BIC, D[D.index >= POST]), "post_5": granger(y_, x_, 5, D[D.index >= POST])}
VV = ["AR", "RV", "AV", "SV", "AA"]
R["granger_vader"] = {}
for x_, y_ in [("SV", "AR"), ("AR", "SV")]:
    R["granger_vader"][f"{x_}->{y_}"] = {"full_bic": granger(y_, x_, P_BIC, D, VV),
                                         "full_5": granger(y_, x_, 5, D, VV),
                                         "post_bic": granger(y_, x_, P_BIC, D[D.index >= POST], VV)}
# with five lags, no session before mid-February has five complete lags (collection gaps of late
# January and early February), so the main sample and the sample from 8 February coincide
R["five_lag_samples_identical"] = all(R["granger"][k]["full_5"]["n"] == R["granger"][k]["post_5"]["n"]
                                      for k in R["granger"])
R["five_lag_first"] = R["granger"]["S->AR"]["full_5"]["first"]
COLS6 = ["full_bic", "post_bic", "full_5"]
# multiple testing: Holm adjustment within each column of the table (8 null hypotheses each)
from statsmodels.stats.multitest import multipletests
R["holm"] = {}
for col in COLS6:
    keys_ = [f"{x_}->{y_}" for x_, y_ in pairs]
    rej, padj, _, _ = multipletests([R["granger"][k][col]["p"] for k in keys_], alpha=0.05, method="holm")
    R["holm"][col] = {k: {"p_adj": float(pa), "reject": bool(rj)} for k, pa, rj in zip(keys_, padj, rej)}
with open(TAB / "tab6_granger.tex", "w") as f:
    lg_ = f"{P_BIC} lag{'s' if P_BIC > 1 else ''} (BIC)"
    f.write("\\begin{tabular}{lccc}\n\\toprule\n & Main sample & From 8 February & Both samples \\\\\n"
            f"Null hypothesis & {lg_} & {lg_} & 5 lags \\\\\n\\midrule\n")
    for x_, y_ in pairs:
        k = f"{x_}->{y_}"
        cell = lambda c: f"{R['granger'][k][c]['p']:.3f}" + ("$^{\\dagger}$" if R["holm"][c][k]["reject"] else "")
        f.write(f"{lab[x_]} $\\nrightarrow$ {lab[y_]} & " + " & ".join(cell(c) for c in COLS6) + " \\\\\n")
    f.write("\\midrule\nObservations & " + " & ".join(
        str(R["granger"]["S->AR"][c]["n"]) for c in COLS6) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
R["n_tests_granger"] = len(COLS6) * len(pairs)
R["n_raw_reject_granger"] = int(sum(R["granger"][k][c]["p"] < 0.05 for k in R["granger"] for c in COLS6))
R["n_holm_reject_granger"] = int(sum(v["reject"] for c in R["holm"].values() for v in c.values()))
R["holm_survivors"] = [f"{k} ({c})" for c, v in R["holm"].items() for k, o in v.items() if o["reject"]]
# lag-by-lag coefficients behind the five-lag tests of returns and volatility on attention
X5 = [f"{v}_l{k}" for v in V for k in range(1, 6)] + ["dVIX"]
R["lags5"] = {}
for smp, dd_ in [("full", D)]:
    m = hac("AA", X5, dd_)
    R["lags5"][smp] = {f"{x_}_l{k}": [float(m.params[f"{x_}_l{k}"]), float(m.pvalues[f"{x_}_l{k}"])]
                       for x_ in ["AR", "RV"] for k in range(1, 6)}

# =========================================================================== 9. local projections
H = 10
CTRL = [f"{v}_l{k}" for v in V for k in range(1, P_BIC + 1)] + ["dVIX"]
cumAR = {h: sum(P["AR"].shift(-k) for k in range(1, h + 1)) for h in range(1, H + 1)}


def lp(resp, shock, hs, data_index, cumulative=False):
    out = []
    for h in hs:
        y = cumAR[h] if cumulative else P[resp].shift(-h)
        d = P.assign(_y=y).loc[data_index]
        # same-day values of the other four variables are held fixed, so the response measures what
        # the shock adds to what was known that day (comparable with the Granger tests)
        X = [shock] + [v for v in V if v != shock] + [c for c in CTRL if c != shock]
        dd = d[["_y"] + X].dropna()
        m = sm.OLS(dd["_y"], sm.add_constant(dd[X])).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        scale = float(main[shock].std())
        out.append({"h": h, "b": float(m.params[shock] * scale), "se": float(m.bse[shock] * scale),
                    "p": float(m.pvalues[shock]), "n": int(m.nobs)})
    return out


# every response starts the session after the shock: same-day associations have no direction
specs = {"S_to_AR": ("S", "AR", range(1, H + 1), False), "AA_to_AR": ("AA", "AR", range(1, H + 1), False),
         "RV_to_AA": ("AA", "RV", range(1, H + 1), False),
         "AR_to_cumAR_S": ("AR", "S", range(1, H + 1), True), "AR_to_cumAR_AA": ("AR", "AA", range(1, H + 1), True),
         "RV_from_AA": ("RV", "AA", range(1, H + 1), False)}
R["lp"] = {}
for k, (resp, shock, hs, cum) in specs.items():
    R["lp"][k] = {"full": lp(resp, shock, hs, main.index, cum),
                  "post": lp(resp, shock, hs, main.index[main.index >= POST], cum)}
    for smp in ["full", "post"]:
        o_ = R["lp"][k][smp]
        R["lp"][k][smp + "_count"] = {"horizons": len(o_), "positive": sum(x["b"] > 0 for x in o_),
                                      "sig_pos": sum((x["b"] > 0) & (x["p"] < 0.05) for x in o_),
                                      "sig_neg": sum((x["b"] < 0) & (x["p"] < 0.05) for x in o_)}
titles = {"S_to_AR": "Tone, after return", "AA_to_AR": "Attention, after return",
          "RV_to_AA": "Attention, after volatility",
          "AR_to_cumAR_S": "Cum. return, after tone",
          "AR_to_cumAR_AA": "Cum. return, after attention",
          "RV_from_AA": "Volatility, after attention"}
units = {"S_to_AR": "tone (s.d.)", "AA_to_AR": "attention (s.d.)", "RV_to_AA": "attention (s.d.)",
         "AR_to_cumAR_S": "% ", "AR_to_cumAR_AA": "%", "RV_from_AA": "% per day"}
fig, axs = plt.subplots(2, 3, figsize=(6.5, 3.9))
for ax_, k in zip(axs.flat, specs):
    resp = specs[k][0]
    div = main[resp].std() if resp in ("S", "AA") else 1.0
    f_ = R["lp"][k]["full"]
    hs = [o["h"] for o in f_]
    b = np.array([o["b"] for o in f_]) / div
    se = np.array([o["se"] for o in f_]) / div
    ax_.fill_between(hs, b - 1.96 * se, b + 1.96 * se, color="0.85", lw=0)
    ax_.plot(hs, b, color="k", lw=1.0, label="main sample")
    pst = np.array([o["b"] for o in R["lp"][k]["post"]]) / div
    ax_.plot(hs, pst, color="k", lw=0.8, ls="--", label="from 8 Feb")
    ax_.axhline(0, color="0.5", lw=0.5)
    ax_.set_title(titles[k], fontsize=7.5)
    ax_.set_ylabel(units[k], fontsize=7)
    ax_.set_xlabel("Sessions after the shock", fontsize=7)
    ax_.tick_params(labelsize=7)
    ax_.set_xticks([1, 2, 4, 6, 8, 10])
axs[0, 0].legend(frameon=False, fontsize=6.5)
fig.tight_layout()
fig.savefig(FIG / "fig5_local_projections.pdf")
plt.close(fig)

# =========================================================================== 10. peers, placebo and permutation
R["peers"] = {}
for t in MEME + ["BBY", "SPY"]:
    Q = P.loc[main.index].copy()
    Q["y"] = ar[t].reindex(Q.index)
    Q["y_l1"] = ar[t].shift(1).reindex(Q.index)
    Q["v_l1"] = abvol[t].shift(1).reindex(Q.index)
    Xp = ["zS_l1", "zAA_l1", "y_l1", "v_l1", "dVIX_l1"]
    R["peers"][t] = {"full": store(hac("y", Xp, Q)), "post": store(hac("y", Xp, Q[Q.index >= POST]))}
with open(TAB / "tab7_peers.tex", "w") as f:
    f.write("\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{Main sample} & "
            "\\multicolumn{2}{c}{From 8 February 2021} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
            "Dependent variable & Tone$_{t-1}$ & Attention$_{t-1}$ & Tone$_{t-1}$ & Attention$_{t-1}$ \\\\\n\\midrule\n")
    rowsp = [("GME (Table~\\ref{tab:reg})", {"full": R["m1"], "post": R["m2"]})] + \
            [(f"{t}" + (" (non-meme)" if t == "BBY" else " (market)" if t == "SPY" else ""), R["peers"][t])
             for t in MEME + ["BBY", "SPY"]]
    for lbl, o in rowsp:
        c = []
        for s_ in ["full", "post"]:
            for v in ["zS_l1", "zAA_l1"]:
                b, se, p = o[s_]["coef"][v]
                c.append(f"${b:.2f}{stars(p)}$ $({se:.2f})$")
        f.write(f"{lbl} & " + " & ".join(c) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# circular-shift permutation of the Reddit block relative to market data (all shifts of 20+ sessions)
red = ["zS", "zAA"]
RI = P.index[P[red].notna().all(axis=1)]      # sessions where the Reddit block is observed


def perm_t(shift, rows):
    # rotate the Reddit block over the sessions where it is observed, then lag it on the session
    # calendar exactly as in Table 5 (shift 0 reproduces the table)
    Q = P.copy()
    for c in red:
        Q[c] = np.nan
        Q.loc[RI, c] = np.roll(P.loc[RI, c].values, shift)
        Q[c + "_l1"] = Q[c].shift(1)
    m = hac("AR", pred, Q.loc[rows])
    return {v: float(m.tvalues[v]) for v in ["zS_l1", "zAA_l1"]}


R["perm"] = {}
for nm, rows in [("full", main.index), ("post", main.index[main.index >= POST])]:
    obs_t = perm_t(0, rows)
    draws = [perm_t(s_, rows) for s_ in range(20, len(RI) - 19)]
    R["perm"][nm] = {v: {"t_obs": obs_t[v], "p": float(np.mean([abs(d_[v]) >= abs(obs_t[v]) for d_ in draws])),
                         "n_shifts": len(draws)} for v in obs_t}

# =========================================================================== 11. wavelet coherence
def wtc(x, y, idx_, ax):
    dt, dj, s0_ = 1.0, 1 / 12, 2.0
    J = int(np.log2(64 / s0_) / dj)
    WCT, aWCT, coi, freq, sig = pycwt.wct(x, y, dt, dj=dj, s0=s0_, J=J, sig=True, significance_level=0.95,
                                          wavelet="morlet", normalize=True, cache=False)
    period = 1 / freq
    t_ = np.arange(len(x))
    sig95 = WCT / (np.ones([1, len(t_)]) * sig[:, None])
    inside = period[:, None] <= coi[None, :]
    signif = (sig95 > 1) & inside
    cf = ax.contourf(t_, np.log2(period), WCT, np.linspace(0, 1, 11), cmap="Greys")
    ax.contour(t_, np.log2(period), sig95, [1], colors="k", linewidths=0.9)
    ax.fill_between(t_, np.log2(np.maximum(coi, 2)), np.log2(period.max()), color="white", alpha=0.55,
                    hatch="//", edgecolor="0.6", lw=0)
    for i in range(0, len(period), 6):
        for j in range(0, len(t_), 5):
            if signif[i, j]:
                ax.quiver(t_[j], np.log2(period[i]), np.cos(aWCT[i, j]), np.sin(aWCT[i, j]), scale=40,
                          width=0.0025, headwidth=4, headlength=4, color="k", pivot="middle")
    yt = [2, 4, 8, 16, 32, 64]
    ax.set_yticks(np.log2(yt))
    ax.set_yticklabels(yt)
    ax.set_ylim(np.log2(2), np.log2(64))
    ax.invert_yaxis()
    ticks = [i for i, dd_ in enumerate(idx_) if i == 0 or idx_[i - 1].month != dd_.month]
    keep = []                                                    # drop month labels that would overlap
    for i in ticks:
        if not keep or i - keep[-1] >= 12:
            keep.append(i)
    ticks = keep
    ax.set_xticks(ticks)
    ax.set_xticklabels([idx_[i].strftime("%b") for i in ticks])
    ax.set_ylabel("Period (sessions)")

    def x_leads(a):
        return ((a > 0) & (a < np.pi / 2)) | (a < -np.pi / 2)
    ph = aWCT[signif]
    return cf, {"share_sig": float(signif.sum() / inside.sum()), "n_sig": int(signif.sum()),
                "inphase": float(np.mean(np.abs(ph) < np.pi / 2)) if ph.size else None,
                "first_leads": float(np.mean(x_leads(ph))) if ph.size else None}


W = main[["S", "AR", "AA", "RV"]]
fig, ax = plt.subplots(2, 1, figsize=(6.3, 4.6), sharex=True)
cf, R["wtc_tone_ret"] = wtc(W["S"].values, W["AR"].values, W.index, ax[0])
ax[0].set_title("Tone (FinBERT) and abnormal return", fontsize=8)
cf, R["wtc_att_vol"] = wtc(W["AA"].values, W["RV"].values, W.index, ax[1])
ax[1].set_title("Abnormal attention and volatility", fontsize=8)
fig.colorbar(cf, ax=ax, pad=0.02, shrink=0.8).set_label("Coherence")
fig.savefig(FIG / "fig6_wavelet.pdf")
plt.close(fig)

# =========================================================================== 12. extension: seeking conclusive answers
# Implements analysis_plan_extension.md (committed before these computations were run).
from scipy.stats import norm

EQ = 0.10                                          # equivalence bound on standardised coefficients
R["ext"] = {"eq_bound": EQ}


def equiv(bs, ses):
    """Two one-sided tests of |beta_std| < EQ, plus 90% and 95% intervals."""
    p_tost = float(max(norm.sf((bs + EQ) / ses), norm.cdf((bs - EQ) / ses)))
    lo, hi = bs - 1.645 * ses, bs + 1.645 * ses
    return {"b_std": float(bs), "se_std": float(ses), "ci90": [float(lo), float(hi)],
            "ci95": [float(bs - 1.96 * ses), float(bs + 1.96 * ses)], "p_tost": p_tost,
            "equivalent": bool(lo > -EQ and hi < EQ)}


# A1: tone(t-1) -> next-day abnormal return (Table 5, column 1), standardised by sd of AR in the sample
sdAR = float(main["AR"].std())
R["ext"]["A1"] = equiv(R["m1"]["coef"]["zS_l1"][0] / sdAR, R["m1"]["coef"]["zS_l1"][1] / sdAR)
R["ext"]["A1_vader"] = equiv(R["m1_vader"]["coef"]["zSV_l1"][0] / sdAR, R["m1_vader"]["coef"]["zSV_l1"][1] / sdAR)
sdOC = float(D["ARoc"].std())
R["ext"]["A1_oc"] = equiv(R["m1_oc"]["coef"]["zS_l1"][0] / sdOC, R["m1_oc"]["coef"]["zS_l1"][1] / sdOC)
R["ext"]["sd_AR"], R["ext"]["sd_ARoc"] = sdAR, sdOC

# =========================================================================== panel data (part B)
PMEME, PCTRL = ["GME", "AMC", "BB", "NOK", "KOSS"], ["BBY", "CNK", "OTEX", "ERIC", "SONO"]
PCACHE = HERE / "market_panel_cache.csv"            # Yahoo Finance, not redistributed
if not PCACHE.exists():
    import yfinance as yf
    tk = PMEME + PCTRL + ["SPY"]
    raw = yf.download(tk, start="2019-01-01", end="2025-01-01", auto_adjust=True, progress=False,
                      group_by="ticker", threads=False)
    frames = []
    for t in tk:
        d_ = raw[t][["Open", "High", "Low", "Close", "Volume"]].copy()
        d_.columns = [f"{t}_{c}" for c in d_.columns]
        frames.append(d_)
    pp_ = pd.concat(frames, axis=1)
    pp_.index = pd.to_datetime(pp_.index).tz_localize(None)
    pp_.index.name = "date"
    pp_.dropna(subset=["SPY_Close"]).to_csv(PCACHE, float_format="%.6f")
pxp = pd.read_csv(PCACHE, parse_dates=["date"], index_col="date")
tdp = pxp.index
ndp = pd.Series((tdp[1:] - tdp[:-1]).days, index=tdp[1:])

# A2: minimum detectable effect of an out-of-sample test of H3 on the 2022 sessions with Reddit data
n_oos = int(((tdp >= "2022-01-03") & (tdp <= "2022-02-14")).sum())
se_in, n_in = R["m3"]["coef"]["zSxzAV_l1"][1], R["m3"]["n"]
se_oos = se_in * np.sqrt(n_in / n_oos)
R["ext"]["A2"] = {"n_oos": n_oos, "n_in": n_in, "se_in": float(se_in), "se_oos": float(se_oos),
                  "mde": float(2.49 * se_oos), "estimate": R["m3"]["coef"]["zSxzAV_l1"][0],
                  "run": bool(2.49 * se_oos <= R["m3"]["coef"]["zSxzAV_l1"][0])}

wv = pd.read_csv(HERE / "data" / "wikipedia_pageviews_2019_2024.csv", parse_dates=["date"])
spy_r = 100 * np.log(pxp["SPY_Close"]).diff()
spy_oc = 100 * np.log(pxp["SPY_Close"] / pxp["SPY_Open"])
e19 = (tdp >= "2019-01-03") & (tdp <= "2019-12-31")
panel, PMM = [], {}
for t in PMEME + PCTRL:
    c, o = pxp[f"{t}_Close"], pxp[f"{t}_Open"]
    r_, roc_ = 100 * np.log(c).diff(), 100 * np.log(c / o)
    mA = sm.OLS(r_[e19], sm.add_constant(spy_r[e19]), missing="drop").fit()
    mB = sm.OLS(roc_[e19], sm.add_constant(spy_oc[e19]), missing="drop").fit()
    PMM[t] = (float(mA.params.iloc[0]), float(mA.params.iloc[1]))      # 2019 market model, reused in 2025-2026
    q = pd.DataFrame(index=tdp)
    q["AR"] = r_ - mA.params.iloc[0] - mA.params.iloc[1] * spy_r
    q["ARoc"] = roc_ - mB.params.iloc[0] - mB.params.iloc[1] * spy_oc
    q["RV"] = 100 * np.sqrt(np.log(pxp[f"{t}_High"] / pxp[f"{t}_Low"]) ** 2 / (4 * np.log(2)))
    lv_ = np.log(pxp[f"{t}_Volume"].replace(0, np.nan))
    q["AV"] = lv_ - lv_.shift(1).rolling(20, min_periods=10).mean()
    w_ = wv[wv["ticker"] == t].copy()
    w_ = w_[w_["date"] <= tdp[-1]]
    w_["session"] = tdp[tdp.searchsorted(w_["date"])]
    vs = w_.groupby("session")["views"].sum().reindex(tdp)
    lw = np.log1p(vs / ndp.reindex(tdp))
    q["WA"] = lw - lw.shift(1).rolling(20, min_periods=10).mean()
    q["absAR"] = q["AR"].abs()
    q = q.loc["2020-01-02":"2024-12-31"].copy()
    # standardise within stock over 2020-2024, then build leads and lags on the session calendar
    for col in ["AR", "ARoc", "RV", "AV", "WA", "absAR"]:
        q[col] = (q[col] - q[col].mean()) / q[col].std()
    q["WA_f1"], q["RV_f1"], q["ARoc_f1"], q["AR_f1"] = (q[c_].shift(-1) for c_ in ["WA", "RV", "ARoc", "AR"])
    q["WA_l1"] = q["WA"].shift(1)
    q["RV5"] = q["RV"].rolling(5).mean()
    car_ = sum(q["AR"].shift(-k) for k in range(2, 11))
    q["CAR2_10"] = (car_ - car_.mean()) / car_.std()
    q["ticker"], q["meme"] = t, float(t in PMEME)
    q["WAxMeme"] = q["WA"] * q["meme"]
    q["tnum"] = np.arange(len(q))
    panel.append(q)
PN = pd.concat(panel)
R["ext"]["panel"] = {"n_stocks": len(PMEME + PCTRL),
                     "first": f"{PN.index.min().day} {PN.index.min().strftime('%B %Y')}",
                     "last": f"{PN.index.max().day} {PN.index.max().strftime('%B %Y')}",
                     "n_sessions": int(PN["tnum"].max() + 1),
                     "corr_WA_RV": float(PN[["WA", "RV"]].corr().iloc[0, 1])}


def dk(y, X, data, bw):
    """Stock fixed effects, Driscoll-Kraay standard errors (Bartlett kernel, bandwidth bw)."""
    d_ = data[[y] + X + ["ticker", "tnum"]].dropna().sort_values("tnum")
    fe = pd.get_dummies(d_["ticker"], dtype=float)
    m = sm.OLS(d_[y], pd.concat([d_[X], fe], axis=1)).fit(
        cov_type="hac-groupsum", cov_kwds={"time": d_["tnum"].values, "maxlags": bw})
    return m


BSPEC = {"B1": ("WA_f1", ["absAR", "WA", "WA_l1"], "absAR", 5),
         "B2": ("RV_f1", ["WA", "RV", "RV5", "absAR", "AV"], "WA", 5),
         "B3": ("ARoc_f1", ["WA", "AR", "AV"], "WA", 5),
         "B4": ("CAR2_10", ["WA", "AR", "AV"], "WA", 10),
         "B5": ("RV_f1", ["WAxMeme", "WA", "RV", "RV5", "absAR", "AV"], "WAxMeme", 5),
         "B6": ("ARoc_f1", ["WAxMeme", "WA", "AR", "AV"], "WAxMeme", 5)}


def run_b(data, keys=tuple(BSPEC)):
    out = {}
    for k in keys:
        y, X, v, bw = BSPEC[k]
        m = dk(y, X, data, bw)
        out[k] = {"b": float(m.params[v]), "se": float(m.bse[v]), "p": float(m.pvalues[v]), "n": int(m.nobs)}
        out[k].update({kk: vv for kk, vv in equiv(m.params[v], m.bse[v]).items() if kk not in ("b_std", "se_std")})
    return out


RB = run_b(PN)
rej_, padj_, _, _ = multipletests([RB[k]["p"] for k in BSPEC], alpha=0.05, method="holm")
for k, pa, rj in zip(BSPEC, padj_, rej_):
    RB[k]["p_holm"], RB[k]["effect"] = float(pa), bool(rj)
    RB[k]["verdict"] = "effect" if rj else ("conclusive null" if RB[k]["equivalent"] else "inconclusive")
R["ext"]["B"] = RB
# robustness (reported, not used for conclusions)
R["ext"]["robust"] = {
    "R1_2022_2024": run_b(PN[PN.index >= "2022-01-01"]),
    "R2_no_GME": run_b(PN[PN["ticker"] != "GME"]),
    "R3_close_to_close": {"b": None},
    "R4_meme": run_b(PN[PN["meme"] == 1], ("B1", "B2", "B3", "B4")),
    "R4_controls": run_b(PN[PN["meme"] == 0], ("B1", "B2", "B3", "B4")),
}
m_ = dk("AR_f1", ["WA", "AR", "AV"], PN, 5)
R["ext"]["robust"]["R3_close_to_close"] = {"b": float(m_.params["WA"]), "se": float(m_.bse["WA"]),
                                           "p": float(m_.pvalues["WA"]), "n": int(m_.nobs)}

BLAB = {"B1": "Price moves $\\to$ attention",
        "B2": "Attention $\\to$ volatility",
        "B3": "Attention $\\to$ open-to-close return",
        "B4": "Attention $\\to$ later returns",
        "B5": "Meme $\\times$ attention $\\to$ volatility",
        "B6": "Meme $\\times$ attention $\\to$ return"}
with open(TAB / "tabX1_panel.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lrrrcl@{}}\n\\toprule\nTest & $\\beta_{std}$ & $p$ & Holm $p$ & "
            "90\\% CI & Verdict \\\\\n\\midrule\n")
    for k in BSPEC:
        o = RB[k]
        f.write(f"{k}. {BLAB[k]} & {o['b']:.3f} & {o['p']:.3f} & {o['p_holm']:.3f} & "
                f"$[{o['ci90'][0]:.3f}, {o['ci90'][1]:.3f}]$ & {o['verdict']} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
with open(TAB / "tabX2_panel_robust.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrrr}\n\\toprule\n & Main & 2022--2024 & Without GME & Meme only & Controls only \\\\\n"
            "\\midrule\n")
    for k in ["B1", "B2", "B3", "B4"]:
        cells = [RB[k], R["ext"]["robust"]["R1_2022_2024"][k], R["ext"]["robust"]["R2_no_GME"][k],
                 R["ext"]["robust"]["R4_meme"][k], R["ext"]["robust"]["R4_controls"][k]]
        f.write(f"{k} & " + " & ".join(f"${o['b']:.3f}{stars(o['p'])}$" for o in cells) + " \\\\\n")
        f.write(" & " + " & ".join(f"$({o['se']:.3f})$" for o in cells) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# =========================================================================== 13. out-of-sample confirmation, 2025-2026
# Implements confirmation_plan_2025_2026.md (committed before any 2025-2026 data were downloaded).
CCACHE = HERE / "market_confirm_cache.csv"          # Yahoo Finance, not redistributed
if not CCACHE.exists():
    import yfinance as yf
    tk = PMEME + PCTRL + ["SPY"]
    raw = yf.download(tk, start="2024-10-01", end="2026-12-04", auto_adjust=True, progress=False,
                      group_by="ticker", threads=False)
    frames = []
    for t in tk:
        d_ = raw[t][["Open", "High", "Low", "Close", "Volume"]].copy()
        d_.columns = [f"{t}_{c}" for c in d_.columns]
        frames.append(d_)
    cc_ = pd.concat(frames, axis=1)
    cc_.index = pd.to_datetime(cc_.index).tz_localize(None)
    cc_.index.name = "date"
    cc_.dropna(subset=["SPY_Close"]).to_csv(CCACHE, float_format="%.6f")
pxc = pd.read_csv(CCACHE, parse_dates=["date"], index_col="date")
wc = pd.read_csv(HERE / "data" / "wikipedia_pageviews_2025_2026.csv", parse_dates=["date"])
last_common = min(pxc.index.max(), wc["date"].max())
pxc = pxc.loc[:last_common]
tdc = pxc.index
ndc = pd.Series((tdc[1:] - tdc[:-1]).days, index=tdc[1:])
spy_c = 100 * np.log(pxc["SPY_Close"]).diff()
in_c = tdc >= "2025-01-01"
C = {"first": f"{tdc[in_c][0].day} {tdc[in_c][0].strftime('%B %Y')}",
     "last": f"{tdc[-1].day} {tdc[-1].strftime('%B %Y')}", "sessions": int(in_c.sum()), "excluded": []}
conf = []
for t in PMEME + PCTRL:
    cov_px = float(pxc.loc[in_c, f"{t}_Close"].notna().mean())
    w_ = wc[(wc["ticker"] == t) & (wc["date"] <= last_common)].copy()
    w25 = w_[w_["date"] >= "2025-01-01"]
    n_days = (last_common - pd.Timestamp("2025-01-01")).days + 1
    zero_share = float((w25["views"] == 0).mean()) if len(w25) else 1.0
    if cov_px < 0.90 or len(w25) < n_days or zero_share > 0.05:       # exclusion rule of the plan
        C["excluded"].append(t)
        continue
    a_, b_ = PMM[t]
    q = pd.DataFrame(index=tdc)
    q["AR"] = 100 * np.log(pxc[f"{t}_Close"]).diff() - a_ - b_ * spy_c
    w_["session"] = tdc[tdc.searchsorted(w_["date"])]
    vs = w_.groupby("session")["views"].sum().reindex(tdc)
    lw = np.log1p(vs / ndc.reindex(tdc))
    q["WA"] = lw - lw.shift(1).rolling(20, min_periods=10).mean()
    q["absAR"] = q["AR"].abs()
    q = q.loc["2025-01-01":].copy()
    for col in ["AR", "WA", "absAR"]:
        q[col] = (q[col] - q[col].mean()) / q[col].std()
    q["WA_f1"], q["WA_l1"] = q["WA"].shift(-1), q["WA"].shift(1)
    q["ticker"], q["meme"] = t, float(t in PMEME)
    q["tnum"] = np.arange(len(q))
    conf.append(q)
CN = pd.concat(conf)
n_meme_left = len([t for t in PMEME if t not in C["excluded"]])
C["run"] = n_meme_left >= 3
if C["run"]:
    m_ = dk("WA_f1", ["absAR", "WA", "WA_l1"], CN[CN["meme"] == 1], 5)
    b_, se_ = float(m_.params["absAR"]), float(m_.bse["absAR"])
    p1 = float(norm.sf(b_ / se_))                    # one-sided test of beta > 0
    eq_ = equiv(b_, se_)
    C["meme"] = {"b": b_, "se": se_, "p_one_sided": p1, "n": int(m_.nobs), "ci90": eq_["ci90"],
                 "within_bound": eq_["equivalent"], "p_tost": eq_["p_tost"]}
    C["verdict"] = ("confirmed" if p1 < 0.05 else ("conclusive null" if eq_["equivalent"] else "inconclusive"))
    m_ = dk("WA_f1", ["absAR", "WA", "WA_l1"], CN[CN["meme"] == 0], 5)
    C["controls"] = {"b": float(m_.params["absAR"]), "se": float(m_.bse["absAR"]),
                     "p_two_sided": float(m_.pvalues["absAR"]), "n": int(m_.nobs)}
R["confirm"] = C

# =========================================================================== correlations quoted in the text
R["corr"] = {"S_AR": float(main["S"].corr(main["AR"])), "SV_AR": float(main["SV"].corr(main["AR"])),
             "AA_RV": float(main["AA"].corr(main["RV"])), "AA_AV": float(main["AA"].corr(main["AV"])),
             "S_AA": float(main["S"].corr(main["AA"])), "AU_AA": float(main["AU"].corr(main["AA"])),
             "AV_AR": float(main["AV"].corr(main["AR"]))}
sig_ = [R["peers"][t][s_]["coef"][v][2] < 0.05 for t in MEME for s_ in ["full", "post"] for v in ["zS_l1", "zAA_l1"]]
R["peers_sig5"] = {"n": len(sig_), "sig": int(sum(sig_))}
R["misc"] = {"gme_peak_close": float(px.loc["2021-01-01":"2021-01-31", "GME_Close"].max()),
             "gme_peak_day": px.loc["2021-01-01":"2021-01-31", "GME_Close"].idxmax().strftime("%d %B %Y"),
             "rgme_max_posts_before_22jan": int(g_d.loc[:"2021-01-21", "posts"].max()),
             "superstonk_march_posts": int(audit["r_superstonk"]["unique_posts_2021"] - audit["r_superstonk"]["posts_used"]),
             "finbert_titles": int(audit.get("finbert_titles", 0))}
json.dump(R, open(HERE / "results.json", "w"), indent=1, default=str)

# typographic minus signs in the generated tables (cells outside math mode)
import re as _re
for f_ in TAB.glob("tab*.tex"):
    s_ = f_.read_text()
    s_ = _re.sub(r"\$-(0\.0+)(?=[\$\^])", r"$\1", s_)           # no "-0.00"
    f_.write_text(_re.sub(r"(?<=[&\s])-(?=\d)", "$-$", s_))

# =========================================================================== LaTeX macros for every number in the text
NUMS = {}
WORDS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"]


def fx(x, d=2):
    s = f"{abs(x):,.{d}f}".replace(",", "{,}")
    return ("\\ensuremath{-}" if x < 0 and round(abs(x), d) > 0 else "") + s


def fp(p):
    return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"


def put(name, val):
    assert name.isalpha(), name
    NUMS[name] = val


VC = {"zS_l1": "ToneL", "zSV_l1": "ToneL", "zAA_l1": "AttL", "zAU_l1": "AttL", "zAV_l1": "VolL",
      "zSxzAV_l1": "ToneVolL", "zSVxzAV_l1": "ToneVolL", "zSxzAA_l1": "ToneAttL", "zSVxzAA_l1": "ToneAttL",
      "zS": "Tone", "zSV": "Tone", "zAA": "Att", "zAV": "Vol", "zSxzAV": "ToneVol", "zSVxzAV": "ToneVol",
      "zSxzAA": "ToneAtt", "zSVxzAA": "ToneAtt", "AR_l1": "RetL", "RV_l1": "RvL", "RV5_l1": "RvFiveL",
      "dVIX_l1": "VixL", "dVIX": "Vix", "const": "Const", "y_l1": "OwnL", "v_l1": "OwnVolL"}
PCX = {"AR": "Ret", "RV": "Vol"}
MC = {"m1": "One", "m2": "Two", "m3": "Three", "m4": "Four", "m5": "Five", "m6": "Six", "m1_vader": "OneV",
      "m2_vader": "TwoV", "m3_vader": "ThreeV", "m4_vader": "FourV", "m5_vader": "FiveV", "m1_authors": "OneAu",
      "m5_authors": "FiveAu", "m1_wins": "OneW", "m3_wins": "ThreeW", "m4_wins": "FourW",
      "m1_oc": "OneOc", "m1_on": "OneOn", "m2_oc": "TwoOc", "m2_on": "TwoOn"}
for k, code in MC.items():
    put(f"R{code}", f"{R[k]['r2']:.3f}")
    put(f"N{code}", str(R[k]["n"]))
    for v, (b, se, p) in R[k]["coef"].items():
        put(f"b{code}{VC[v]}", fx(b))
        put(f"p{code}{VC[v]}", fp(p))
for k, o in R["robust"].items():
    for v in ["tone", "att", "tone_x_vol", "tone_x_att", "att_vol"]:
        if o[v] is None:
            continue
        nm = "Rob" + "".join(w.capitalize() for w in k.split("_")) + "".join(w.capitalize() for w in v.split("_"))
        put("b" + nm, fx(o[v][0]))
        put("p" + nm, fp(o[v][2]))
b_, se_ = R["m1"]["coef"]["zS_l1"][:2]
put("ToneCILo", fx(b_ - 1.96 * se_)); put("ToneCIHi", fx(b_ + 1.96 * se_))
put("LagAIC", str(R["lag_aic"]))
put("NTestsGranger", str(R["n_tests_granger"])); put("NRawRejects", str(R["n_raw_reject_granger"]))
put("NHolmRejects", str(R["n_holm_reject_granger"]))
put("ExpectedFalse", fx(0.05 * R["n_tests_granger"], 1))
put("FiveLagFirst", R["five_lag_first"])
for smp in ["full"]:
    for kk, (b, p) in R["lags5"][smp].items():
        x_, lag_ = kk.split("_l")
        nm = f"Lag{PCX[x_]}{WORDS[int(lag_)]}"
        put("b" + nm, fx(b, 3)); put("p" + nm, fp(p))
VN = {"S": "Tone", "AR": "Ret", "AA": "Att", "RV": "Vol", "AV": "Volu"}
for col, cn in [("full_bic", "Full"), ("post_bic", "Post"), ("full_5", "Five")]:
    for k, o in R["holm"][col].items():
        x_, y_ = k.split("->")
        put(f"Holm{cn}{VN[x_]}{VN[y_]}", fp(o["p_adj"]))
PC = {"S": "Tone", "AR": "Ret", "AA": "Att", "RV": "Vol", "AV": "Volu", "SV": "Tone"}
for vad, key, g in [(False, k, v) for k, v in R["granger"].items()] + \
                   [(True, k, v) for k, v in R["granger_vader"].items()]:
    x_, y_ = key.split("->")
    for s_, o in g.items():
        smp, lg = s_.split("_")
        nm = f"Gr{PC[x_]}{PC[y_]}{'Vader' if vad else ''}{smp.capitalize()}{'B' if lg == 'bic' else 'F'}"
        put("p" + nm, fp(o["p"]))
        put("s" + nm, fx(o["sum"]))
put("LagBIC", str(R["lag_bic"]))
LPC = {"S_to_AR": "ToneRet", "AA_to_AR": "AttRet", "RV_to_AA": "AttVol", "AR_to_cumAR_S": "CumTone",
       "AR_to_cumAR_AA": "CumAtt", "RV_from_AA": "VolAtt"}
for k, code in LPC.items():
    resp = specs[k][0]
    div = float(main[resp].std()) if resp in ("S", "AA") else 1.0
    for smp in ["full", "post"]:
        for o in R["lp"][k][smp]:
            nm = f"Lp{code}{smp.capitalize()}{WORDS[o['h']]}"
            put("b" + nm, fx(o["b"] / div))
            put("p" + nm, fp(o["p"]))
        cnt_ = R["lp"][k][smp + "_count"]
        put(f"Lp{code}{smp.capitalize()}NPos", str(cnt_["positive"]))
        put(f"Lp{code}{smp.capitalize()}NSigPos", str(cnt_["sig_pos"]))
        put(f"Lp{code}{smp.capitalize()}NSigNeg", str(cnt_["sig_neg"]))
        put(f"Lp{code}{smp.capitalize()}NH", str(cnt_["horizons"]))
for t, o in R["peers"].items():
    for smp in ["full", "post"]:
        for v in ["zS_l1", "zAA_l1"]:
            b, se, p = o[smp]["coef"][v]
            put(f"bPeer{t.capitalize()}{smp.capitalize()}{VC[v]}", fx(b))
            put(f"pPeer{t.capitalize()}{smp.capitalize()}{VC[v]}", fp(p))
for smp, o in R["perm"].items():
    for v, oo in o.items():
        put(f"pPerm{smp.capitalize()}{VC[v]}", fp(oo["p"]))
        put(f"tPerm{smp.capitalize()}{VC[v]}", fx(oo["t_obs"]))
        put(f"nPerm{smp.capitalize()}", str(oo["n_shifts"]))
for k, nm in [("wtc_tone_ret", "WtcTone"), ("wtc_att_vol", "WtcAtt")]:
    put(nm + "Share", fx(100 * R[k]["share_sig"], 1))
    put(nm + "Inphase", fx(100 * R[k]["inphase"], 0))
    put(nm + "Leads", fx(100 * R[k]["first_leads"], 0))
for t, o in R["event"]["cars"].items():
    for w_, nm in [("pre", "Pre"), ("day0", "Zero"), ("post", "Post")]:
        put(f"Car{t.capitalize()}{nm}", fx(o[w_]["car"], 1))
        put(f"tCar{t.capitalize()}{nm}", fx(o[w_]["t"], 1))
DAYW = WORDS + ["Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen",
                 "Nineteen", "Twenty", "TwentyOne", "TwentyTwo", "TwentyThree", "TwentyFour", "TwentyFive",
                 "TwentySix", "TwentySeven", "TwentyEight", "TwentyNine", "Thirty", "ThirtyOne"]
for d_, v in R["event"]["posts"].items():
    dd_, mm_ = d_.split()
    put(f"Posts{mm_}{DAYW[int(dd_)]}", fx(v, 0))
for d_, v in R["event"]["returns"].items():
    dd_, mm_ = d_.split()
    put(f"Ret{mm_}{DAYW[int(dd_)]}", fx(v, 1))
for d_, v in R["event"]["missing_share"].items():
    dd_, mm_ = d_.split()
    put(f"Miss{mm_}{DAYW[int(dd_)]}", fx(100 * v, 0))
for d2, nm in [("2021-01-28", "TwentyEight"), ("2021-01-29", "TwentyNine"), ("2021-02-01", "FebOne"),
               ("2021-02-02", "FebTwo")]:
    for meas_, mc in [("finbert", "F"), ("vader", "V")]:
        o = R["event"]["tone"][d2][meas_]
        put(f"EvTone{mc}{nm}Diff", fx(o["diff"], 3))
        put(f"EvTone{mc}{nm}T", fx(o["t"], 2))
        put(f"EvTone{mc}{nm}To", fx(o["to"], 3))
    put(f"EvToneFFrom", fx(R["event"]["tone"][d2]["finbert"]["from"], 3))
    put(f"EvToneVFrom", fx(R["event"]["tone"][d2]["vader"]["from"], 3))
# replication and data
rp = R["rep"]
put("RepN", str(rp["n"])); put("RepRtwo", f"{rp['r2']:.3f}"); put("RepF", f"{rp['F']:.0f}")
e_ = int(np.floor(np.log10(rp["cond"])))
put("RepCond", f"${rp['cond'] / 10 ** e_:.1f}\\times10^{{{e_}}}$")
put("RepCorr", fx(rp["corr_close_sent"], 3)); put("RepCorrObs", fx(rp["corr_close_sent_observed"], 2))
put("RepImputed", str(rp["n_imputed"])); put("RepImputedShare", f"{100 * rp['share_imputed']:.0f}")
put("RepFirstValue", f"{rp['first_value']:.3f}"); put("RepFirstPosts", str(rp["first_posts"]))
put("RepSentCoef", fx(rp["coef"]["Sentiment"], 1)); put("RepVixP", f"{rp['p']['VIX']:.3f}")
put("RepVixCoef", fx(rp["coef"]["VIX"], 3))
put("RepVolCoef", f"${rp['coef']['Volume'] * 1e8:.1f}\\times10^{{-8}}$")
put("RepAdfP", f"{rp['adf_p_logclose']:.2f}")
put("RepSentMean", f"{rp['sent_mean']:.3f}"); put("RepSentMedian", f"{rp['sent_median']:.3f}")
a_ = audit
t_ = a_["temple_2023_rgme"]
put("TmRows", fx(t_["rows"], 0)); put("TmDup", fx(t_["exact_duplicate_rows"], 0))
put("TmUnique", fx(t_["unique_posts"], 0)); put("TmDupShare", fx(100 * t_["exact_duplicate_rows"] / t_["rows"], 1))
put("TmMarchRows", fx(t_["rows_dated_16_march"], 0)); put("TmMarchUnique", fx(t_["unique_posts_16_march"], 0))
put("OnlyDv", fx(t_["ids_only_in_dataverse"], 0))
put("DateIdConsistent", fx(100 * a_["rgme_date_consistent_with_id_order"], 0))
put("TmPrefix", "yes" if t_["is_first_rows_of_2022_file"] else "no")
put("DvGmeRows", fx(a_["r_gme"]["rows_raw"], 0)); put("DvGmeDup", fx(a_["r_gme"]["exact_duplicate_rows"], 0))
put("DvGmeUnique", fx(a_["r_gme"]["unique_posts_2021"], 0))
put("PostsTotal", fx(R["main"]["posts_total"], 0))
dp = R["dup_2024"]
put("DupDaysInflated", str(dp["days_inflated"])); put("DupDaysObserved", str(dp["days_observed"]))
put("DupAprJunRatio", fx(dp["rows_apr_jun"] / dp["unique_apr_jun"], 1))
put("DupMaxRatio", fx(dp["max_ratio"], 0)); put("CorrVaderOld", fx(dp["corr_daily_vader_2024_vs_unique"], 2))
mn = R["main"]
put("MainN", str(mn["n"])); put("MainFirst", mn["first"]); put("MainLast", mn["last"])
put("PostN", str(mn["n_post"])); put("SsN", str(mn["n_ss"])); put("GapN", str(mn["n_gap"]))
put("SSEarly", str(R["misc"]["superstonk_march_posts"]))


def day_range_text(a0, a1):
    if a0 == a1:
        return f"{a0.day} {a0.strftime('%B')}"
    if a0.month == a1.month:
        return f"{a0.day}--{a1.day} {a1.strftime('%B')}"
    return f"{a0.day} {a0.strftime('%B')} -- {a1.day} {a1.strftime('%B')}"


gl_ = [day_range_text(a0, a1) for a0, a1 in GAPS]
put("GapList", ", ".join(gl_[:-1]) + " and " + gl_[-1])
put("PeerTotal", str(R["peers_sig5"]["n"]))
NUMW = ["no coefficient is", "only one is", "two are", "three are", "four are"]
put("PeerSigFive", NUMW[R["peers_sig5"]["sig"]] if R["peers_sig5"]["sig"] < 5 else f"{R['peers_sig5']['sig']} are")
put("GapDays", str(len(gap_days)))
put("GapShare", fx(100 * GAP_SHARE, 0))
put("GapFullDays", str(R["gap_full_days"]))
put("GapEvents", str(R["gap_events"]))
put("GapMinLen", fx(R["gap_min_length"], 2))
put("GapMinHours", fx(24 * 0.125, 0))
put("IdsPerDay", fx(audit["intraday_gaps"]["ids_per_day_median"] / 1e6, 2))
pl_ = [f"{pd.Timestamp(d).day} {pd.Timestamp(d).strftime('%B')}" for d in R["gap_partial_days"]]
put("GapPartialList", ", ".join(pl_[:-1]) + " and " + pl_[-1])
put("DvDupShare", fx(100 * audit["r_gme"]["exact_duplicate_rows"] / audit["r_gme"]["rows_raw"], 1))
put("JanThinMax", str(R["misc"]["rgme_max_posts_before_22jan"]))
put("GmePeak", fx(R["misc"]["gme_peak_close"], 2)); put("GmePeakPre", fx(4 * R["misc"]["gme_peak_close"], 2))
put("GmePeakDay", R["misc"]["gme_peak_day"])
put("FbTitles", fx(R["misc"]["finbert_titles"], 0))
tl_ = a_["title_level"]
put("TlN", fx(tl_["n"], 0)); put("TlCorr", fx(tl_["corr_vader_finbert"], 2))
put("TlSpearman", fx(tl_["spearman_vader_finbert"], 2)); put("TlAgree", fx(100 * tl_["agree_sign_nonneutral"], 0))
for k, nm in [("vader_pos", "VPos"), ("vader_neg", "VNeg"), ("vader_neutral", "VNeu"), ("finbert_pos", "FPos"),
              ("finbert_neg", "FNeg"), ("finbert_neutral", "FNeu")]:
    put(nm, fx(100 * tl_[k], 1))
for k, nm in [("vader", "V"), ("finbert", "F")]:
    o = R["meas"][k]
    put(nm + "Mean", fx(o["mean_raw"], 3)); put(nm + "Sd", fx(o["sd_S"], 3)); put(nm + "ArOne", fx(o["ar1"], 2))
    put(nm + "Rel", fx(o["reliability"], 2)); put(nm + "RelPost", fx(o["reliability_post"], 2))
put("CorrDaily", fx(R["meas"]["corr_daily"], 2)); put("CorrDailyPost", fx(R["meas"]["corr_daily_post"], 2))
for k, nm in [("S_AR", "CorrToneRet"), ("SV_AR", "CorrVToneRet"), ("AA_RV", "CorrAttVol"), ("AA_AV", "CorrAttVolu"),
              ("S_AA", "CorrToneAtt"), ("AU_AA", "CorrAuAtt"), ("AV_AR", "CorrVoluRet")]:
    put(nm, fx(R["corr"][k], 2))
dsc = R["desc"]
put("ARsd", fx(dsc["Abnormal return (\\%)"]["Std. dev."], 1)); put("ARmin", fx(dsc["Abnormal return (\\%)"]["Min"], 1))
put("ARmax", fx(dsc["Abnormal return (\\%)"]["Max"], 1)); put("ARkurt", fx(dsc["Abnormal return (\\%)"]["Kurtosis"], 0))
put("RVmean", fx(dsc["Range volatility (\\%)"]["Mean"], 1)); put("RVmax", fx(dsc["Range volatility (\\%)"]["Max"], 1))
put("PostsMedian", fx(dsc["Posts per day"]["Median"], 0)); put("PostsMax", fx(dsc["Posts per day"]["Max"], 0))
mm = R["market_model"]
put("BetaGme", fx(mm["GME"]["beta"], 2)); put("SigmaGme", fx(mm["GME"]["sigma"], 1))
for k, v in R["unitroot"].items():
    pass
put("AdfLogPriceP", f"{R['unitroot']['GME log price, 2020--2021']['adf_p']:.2f}")
uf_ = R["unitroot"]["Tone, FinBERT"]
put("AdfFinAicP", f"{uf_['adf_p']:.2f}"); put("AdfFinAicLags", str(uf_["adf_lags"]))
put("AdfFinBicP", fp(uf_["adf_bic_p"]))
put("AdfMaxBicP", fp(max(v["adf_bic_p"] for k, v in R["unitroot"].items() if not k.startswith("GME"))))
# extension macros
X_ = R["ext"]
put("EqBound", fx(EQ, 2))
for k, nm in [("A1", "XAone"), ("A1_vader", "XAoneV"), ("A1_oc", "XAoneOc")]:
    o = X_[k]
    put(nm + "B", fx(o["b_std"], 3)); put(nm + "Lo", fx(o["ci90"][0], 3)); put(nm + "Hi", fx(o["ci90"][1], 3))
    put(nm + "P", fp(o["p_tost"])); put(nm + "Eq", "yes" if o["equivalent"] else "no")
put("XSdAR", fx(X_["sd_AR"], 2))
a2_ = X_["A2"]
put("XNoos", str(a2_["n_oos"])); put("XSeOos", fx(a2_["se_oos"], 2)); put("XMde", fx(a2_["mde"], 2))
put("XNin", str(a2_["n_in"]))
pn_ = X_["panel"]
put("XPanelFirst", pn_["first"]); put("XPanelLast", pn_["last"]); put("XPanelSessions", fx(pn_["n_sessions"], 0))
put("XPanelStocks", str(pn_["n_stocks"]))
BW = {"B1": "Bone", "B2": "Btwo", "B3": "Bthree", "B4": "Bfour", "B5": "Bfive", "B6": "Bsix"}
for k, nm in BW.items():
    o = X_["B"][k]
    put("X" + nm + "B", fx(o["b"], 3)); put("X" + nm + "P", fp(o["p"])); put("X" + nm + "Holm", fp(o["p_holm"]))
    put("X" + nm + "Lo", fx(o["ci90"][0], 3)); put("X" + nm + "Hi", fx(o["ci90"][1], 3))
    put("X" + nm + "N", fx(o["n"], 0)); put("X" + nm + "Verdict", o["verdict"])
    for rk, rn in [("R1_2022_2024", "Late"), ("R2_no_GME", "NoGme"), ("R4_meme", "Meme"), ("R4_controls", "Ctrl")]:
        if k in X_["robust"][rk]:
            oo = X_["robust"][rk][k]
            put("X" + nm + rn + "B", fx(oo["b"], 3)); put("X" + nm + rn + "P", fp(oo["p"]))
cf_ = R["confirm"]
put("CfFirst", cf_["first"]); put("CfLast", cf_["last"]); put("CfSessions", str(cf_["sessions"]))
put("CfExcluded", ", ".join(cf_["excluded"]) if cf_["excluded"] else "none")
if cf_["run"]:
    put("CfB", fx(cf_["meme"]["b"], 3)); put("CfSe", fx(cf_["meme"]["se"], 3))
    put("CfP", fp(cf_["meme"]["p_one_sided"])); put("CfN", fx(cf_["meme"]["n"], 0))
    put("CfLo", fx(cf_["meme"]["ci90"][0], 3)); put("CfHi", fx(cf_["meme"]["ci90"][1], 3))
    put("CfVerdict", cf_["verdict"])
    put("CfCtrlB", fx(cf_["controls"]["b"], 3)); put("CfCtrlP", fp(cf_["controls"]["p_two_sided"]))
put("XBoneMemeSe", fx(X_["robust"]["R4_meme"]["B1"]["se"], 3))
r3_ = X_["robust"]["R3_close_to_close"]
put("XRthreeB", fx(r3_["b"], 3)); put("XRthreeP", fp(r3_["p"]))
with open(TAB / "numbers.tex", "w", encoding="utf-8") as f:
    f.write("% generated by revised_analysis.py from results.json -- do not edit\n")
    for k, v in NUMS.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("done", len(NUMS), "macros")
