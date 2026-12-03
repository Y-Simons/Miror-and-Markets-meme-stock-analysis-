# Daily Reddit aggregates, 2021

`reddit_daily_2021.csv` — one row per calendar day and forum, built by
[`../build_reddit_daily.py`](../build_reddit_daily.py) from the post-level files of

> Han, J. (2022). *Reddit Dataset on Meme Stock: GameStop*, version 3. Harvard Dataverse,
> [doi:10.7910/DVN/TUMIPC](https://doi.org/10.7910/DVN/TUMIPC). CC0.

The post-level files contain user names and post titles; they are not redistributed here.
Exact duplicate rows are removed and each post is counted once. r/Superstonk is used from
5 April 2021, when its collection becomes complete. The collection has gaps, some of them
inside days (for example 26–27 January and 18–26 March 2021): they are located from the
order of Reddit's sequential post identifiers, and the share of each day that is missing is
given in the audit file. The source gives dates but no times.

| Column | Meaning |
|---|---|
| `date` | calendar date of the posts, as given in the source |
| `subreddit` | `r_gme`, `r_superstonk`, `r_ddintogme` or `r_gmejungle` |
| `posts` | number of distinct posts |
| `authors` | number of distinct authors (excluding `[deleted]` and `AutoModerator`) |
| `comments` | total number of comments on these posts, as recorded in the source |
| `vader_mean`, `vader_sd` | mean and standard deviation of the VADER compound score supplied with the data |
| `vader_pos_share`, `vader_neg_share` | share of titles with compound ≥ 0.05 / ≤ −0.05 |
| `finbert_tone_mean`, `finbert_tone_sd` | mean and standard deviation of FinBERT tone, P(positive) − P(negative), model `ProsusAI/finbert` (revision `0bc2ac1`) |
| `finbert_pos_share`, `finbert_neg_share` | share of titles whose most likely FinBERT label is positive / negative |
| `finbert_scored` | number of titles scored by FinBERT |

`wikipedia_pageviews_2019_2024.csv` — daily views of the English Wikipedia pages of the ten
stocks of the pre-registered extension (columns `date`, `ticker`, `page`, `views`; all
access methods, user agents only), downloaded by
[`../get_wikipedia_views.py`](../get_wikipedia_views.py) from the Wikimedia REST API. The
Wikimedia pageview data are released under CC0.

`reddit_daily_2021_audit.json` — data-quality counts: rows, exact duplicates and posts used
per forum, title-level comparison of the two tone measures, how the r/GME file of the
2023 Temple University release (used in 2024) relates to the 2022 release, and the
collection gaps (`intraday_gaps`: method, each gap's length in days, and the missing share
of each affected day).
