"""
Build the daily Reddit aggregates used in the second revised edition (v2).

Source: Han, J. (2022), "Reddit Dataset on Meme Stock: GameStop", Harvard Dataverse,
doi:10.7910/DVN/TUMIPC (CC0). Post-level files, downloaded from the public Dataverse API
without an account:
  rGME_dataset_features.csv (file id 6370001), rsuperstonk_dataset_features.csv (6370000),
  rDDintoGME_dataset_features.tab (6370002), rGMEJungle_dataset_features.tab (6370003).
These files contain user names and are NOT redistributed; only the daily aggregates written
here are published.

Cleaning
- exact duplicate rows are removed; one row is kept per post id (the r/GME file repeats
  806,034 rows, 603,691 of them dated 16 March 2021);
- VADER compound scores are those supplied with the dataset;
- FinBERT probabilities come from finbert_titles.py (ProsusAI/finbert) and are matched on
  the whitespace-normalised title; tone = P(positive) - P(negative).

Outputs: data/reddit_daily_2021.csv (one row per calendar date and forum) and
data/reddit_daily_2021_audit.json (data-quality counts).

Usage: python build_reddit_daily.py [--raw DIR] [--work DIR] [--temple2023 r_gme.csv]
  --raw        folder holding the four Dataverse files (default: raw_dataverse/)
  --work       folder holding the FinBERT scores written by finbert_titles.py (default: work/)
  --temple2023 optional: the r/GME file of the 2023 Temple University release
               (doi:10.34944/dspace/8959), to document how it relates to the 2022 release
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--raw", type=Path, default=HERE / "raw_dataverse")
ap.add_argument("--work", type=Path, default=HERE / "work")
ap.add_argument("--temple2023", type=Path, default=None)
ARGS = ap.parse_args()
RAW, WORK = ARGS.raw, ARGS.work
OUT = HERE / "data" / "reddit_daily_2021.csv"
OUT.parent.mkdir(exist_ok=True)
FILES = {"r_gme": "rGME_dataset_features.csv", "r_superstonk": "rsuperstonk_dataset_features.csv",
         "r_ddintogme": "rDDintoGME_dataset_features.tab", "r_gmejungle": "rGMEJungle_dataset_features.tab"}
COLS = ["id", "title", "author", "num_comments", "date", "compound"]

fb = None
fb_path = WORK / "finbert_unique_titles.parquet"
chunks = sorted((WORK / "finbert_chunks").glob("chunk_*.parquet"))
if fb_path.exists():
    fb = pd.read_parquet(fb_path)
elif chunks:
    fb = pd.concat(pd.read_parquet(f) for f in chunks)
    print(f"FinBERT: partial run, {len(chunks)} chunks")
if fb is not None:
    n_fb_titles = int(len(fb))
    fb["tone"] = fb["p_positive"] - fb["p_negative"]
    lab = fb[["p_positive", "p_negative", "p_neutral"]].to_numpy().argmax(1)
    fb["fpos"], fb["fneg"] = (lab == 0).astype(float), (lab == 1).astype(float)
    fb = fb.set_index("title")[["tone", "fpos", "fneg"]]

rows, audit, titles_all = [], {}, []
for sub, fn in FILES.items():
    d = pd.read_csv(RAW / fn, usecols=COLS, dtype={"id": str, "title": str, "author": str}, low_memory=False)
    n_raw = len(d)
    n_exact_dup = int(d.duplicated().sum())
    d = d.drop_duplicates()
    n_id_dup = int(d.duplicated("id").sum())
    d = d.drop_duplicates("id")
    d["date"] = pd.to_datetime(d["date"])
    n_unique_all = int(len(d))
    raw_first, raw_last = str(d["date"].min().date()), str(d["date"].max().date())
    d = d[(d["date"] >= "2021-01-01") & (d["date"] <= "2021-12-31")]
    n_unique_2021 = int(len(d))
    d["title"] = d["title"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    d["vpos"] = (d["compound"] >= 0.05).astype(float)
    d["vneg"] = (d["compound"] <= -0.05).astype(float)
    d["auth"] = d["author"].where(~d["author"].isin(["[deleted]", "AutoModerator"]))
    if fb is not None:
        d = d.join(fb, on="title")
    else:
        d[["tone", "fpos", "fneg"]] = np.nan
    if sub == "r_superstonk":   # collection of this forum is only complete from 5 April 2021
        d = d[d["date"] >= "2021-04-05"]
    titles_all.append(d[["compound", "tone", "vpos", "vneg", "fpos", "fneg"]])
    g = d.groupby("date")
    agg = pd.DataFrame({
        "posts": g.size(),
        "authors": g["auth"].nunique(),
        "comments": g["num_comments"].sum(),
        "vader_mean": g["compound"].mean(),
        "vader_sd": g["compound"].std(),
        "vader_pos_share": g["vpos"].mean(),
        "vader_neg_share": g["vneg"].mean(),
        "finbert_tone_mean": g["tone"].mean(),
        "finbert_tone_sd": g["tone"].std(),
        "finbert_pos_share": g["fpos"].mean(),
        "finbert_neg_share": g["fneg"].mean(),
        "finbert_scored": g["tone"].count(),
    })
    agg["subreddit"] = sub
    rows.append(agg.reset_index())
    audit[sub] = {"rows_raw": n_raw, "exact_duplicate_rows": n_exact_dup, "same_id_other_rows": n_id_dup,
                  "unique_posts_all": n_unique_all, "raw_first_date": raw_first, "raw_last_date": raw_last,
                  "unique_posts_2021": n_unique_2021, "posts_used": int(len(d)),
                  "first_date": str(d["date"].min().date()), "last_date": str(d["date"].max().date()),
                  "finbert_coverage": float(d["tone"].notna().mean())}
    print(sub, audit[sub])

# title-level comparison of the two sentiment measures (aggregate statistics only)
ta = pd.concat(titles_all).dropna(subset=["tone"])
audit["title_level"] = {
    "n": int(len(ta)),
    "corr_vader_finbert": float(ta["compound"].corr(ta["tone"])),
    "spearman_vader_finbert": float(ta["compound"].corr(ta["tone"], method="spearman")),
    "vader_pos": float(ta["vpos"].mean()), "vader_neg": float(ta["vneg"].mean()),
    "vader_neutral": float(1 - ta["vpos"].mean() - ta["vneg"].mean()),
    "finbert_pos": float(ta["fpos"].mean()), "finbert_neg": float(ta["fneg"].mean()),
    "finbert_neutral": float(1 - ta["fpos"].mean() - ta["fneg"].mean()),
    "vader_sd": float(ta["compound"].std()), "finbert_sd": float(ta["tone"].std()),
    "agree_sign_nonneutral": float(((ta["vpos"] == 1) & (ta["fpos"] == 1) | (ta["vneg"] == 1) & (ta["fneg"] == 1)).sum()
                                   / max(1, ((ta["vpos"] + ta["vneg"] > 0) & (ta["fpos"] + ta["fneg"] > 0)).sum())),
}
print(audit["title_level"])
audit["finbert_titles"] = n_fb_titles if fb is not None else 0
audit["finbert_model"] = {"name": "ProsusAI/finbert", "revision": "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031",
                          "max_tokens": 64, "tone": "P(positive) - P(negative)"}

# Reddit post ids are base-36 counters: check that r/GME dates are consistent with id order
dv = pd.read_csv(RAW / FILES["r_gme"], usecols=["id", "date", "compound"], dtype={"id": str})
dvu = dv.drop_duplicates("id").set_index("id")
o = dvu.assign(n36=[int(i, 36) for i in dvu.index], date=pd.to_datetime(dvu["date"])).sort_values("n36")
audit["rgme_date_consistent_with_id_order"] = float((o["date"] >= o["date"].cummax() - pd.Timedelta(days=1)).mean())

# comparison with the r/GME file of the 2023 Temple University release used in 2024
if ARGS.temple2023 is not None and ARGS.temple2023.exists():
    t23 = pd.read_csv(ARGS.temple2023, usecols=["id", "date", "compound"], dtype={"id": str})
    prefix = bool((dv["id"].iloc[:len(t23)].values == t23["id"].values).all())
    t23u = t23.drop_duplicates("id").set_index("id")
    common = t23u.index.intersection(dvu.index)
    audit["temple_2023_rgme"] = {
        "rows": int(len(t23)), "exact_duplicate_rows": int(t23.duplicated().sum()), "unique_posts": int(len(t23u)),
        "is_first_rows_of_2022_file": prefix,
        "rows_dated_16_march": int((t23["date"] == "2021-03-16").sum()),
        "unique_posts_16_march": int(t23.loc[t23["date"] == "2021-03-16", "id"].nunique()),
        "last_date": str(t23["date"].max()), "common_ids": int(len(common)),
        "ids_only_in_dataverse": int(len(dvu.index.difference(t23u.index))),
        "ids_only_in_temple": int(len(t23u.index.difference(dvu.index))),
        "same_date_share": float((t23u.loc[common, "date"] == dvu.loc[common, "date"]).mean()),
        "same_compound_share": float((t23u.loc[common, "compound"].round(4) == dvu.loc[common, "compound"].round(4)).mean()),
    }
    print(audit["temple_2023_rgme"])
out = pd.concat(rows, ignore_index=True).sort_values(["date", "subreddit"])
out["date"] = out["date"].dt.strftime("%Y-%m-%d")
num = ["vader_mean", "vader_sd", "vader_pos_share", "vader_neg_share", "finbert_tone_mean", "finbert_tone_sd",
       "finbert_pos_share", "finbert_neg_share"]
out[num] = out[num].round(6)
out.to_csv(OUT, index=False)
pd.Series(audit).to_json(OUT.parent / "reddit_daily_2021_audit.json", indent=1)
print("written", OUT, len(out))
