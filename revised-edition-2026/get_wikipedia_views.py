"""
Download daily English Wikipedia page views for the panel of the extension (see
analysis_plan_extension.md) from the Wikimedia REST API (no account needed; the pageview
data are released under CC0) and write data/wikipedia_pageviews_2019_2024.csv.

Columns: date, ticker, page, views (all access methods, user agents only).

Usage: python get_wikipedia_views.py [START END OUTFILE]
  default: 20190101 20241231 data/wikipedia_pageviews_2019_2024.csv
  confirmation sample (confirmation_plan_2025_2026.md):
           20241101 20261231 data/wikipedia_pageviews_2025_2026.csv
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
START, END = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("20190101", "20241231")
OUT = HERE / sys.argv[3] if len(sys.argv) > 3 else HERE / "data" / "wikipedia_pageviews_2019_2024.csv"
PAGES = {"GME": "GameStop", "AMC": "AMC_Theatres", "BB": "BlackBerry_Limited", "NOK": "Nokia",
         "KOSS": "Koss_Corporation", "BBY": "Best_Buy", "CNK": "Cinemark_Theatres", "OTEX": "OpenText",
         "ERIC": "Ericsson", "SONO": "Sonos"}
API = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
       "{page}/daily/" + START + "/" + END)
HEADERS = {"User-Agent": "academic-replication-script/1.0"}

rows = []
for ticker, page in PAGES.items():
    for attempt in range(5):
        try:
            req = urllib.request.Request(API.format(page=urllib.parse.quote(page, safe="")), headers=HEADERS)
            items = json.load(urllib.request.urlopen(req, timeout=60))["items"]
            break
        except Exception:
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"could not download {page}")
    for it in items:
        rows.append({"date": f"{it['timestamp'][:4]}-{it['timestamp'][4:6]}-{it['timestamp'][6:8]}",
                     "ticker": ticker, "page": page, "views": int(it["views"])})
    time.sleep(1.5)
d = pd.DataFrame(rows).sort_values(["ticker", "date"])
d.to_csv(OUT, index=False)
print(OUT, len(d), d.groupby("ticker").size().to_dict())
