"""Score Reddit post titles with FinBERT (ProsusAI/finbert, Hugging Face).

Reads the four post files of Han (2022), Harvard Dataverse, doi:10.7910/DVN/TUMIPC, keeps one
row per post id, scores every distinct title string once and writes
  <work>/finbert_unique_titles.parquet   title -> p_positive, p_negative, p_neutral
That file contains post titles and is not published; only daily aggregates are.

Usage: python finbert_titles.py [--raw DIR] [--work DIR] [--threads N] [--batch N]
Runs on CPU (about five hours for the 755,671 distinct titles on a laptop).
Resumable: finished chunks are kept in <work>/finbert_chunks/.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
RAW, WORK, CHUNKS = HERE / "raw_dataverse", HERE / "work", HERE / "work" / "finbert_chunks"
MODEL = "ProsusAI/finbert"
REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"   # model version used for the published results
FILES = {"r_gme": "rGME_dataset_features.csv", "r_superstonk": "rsuperstonk_dataset_features.csv",
         "r_ddintogme": "rDDintoGME_dataset_features.tab", "r_gmejungle": "rGMEJungle_dataset_features.tab"}


def load_titles():
    out = []
    for sub, fn in FILES.items():
        d = pd.read_csv(RAW / fn, usecols=["id", "title"], dtype={"id": str, "title": str})
        d = d.drop_duplicates("id")
        out.append(d["title"].fillna("").astype(str))
    t = pd.concat(out).str.replace(r"\s+", " ", regex=True).str.strip()
    return pd.Series(sorted(set(t)))


def main():
    global RAW, WORK, CHUNKS
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--work", type=Path, default=WORK)
    a = ap.parse_args()
    RAW, WORK, CHUNKS = a.raw, a.work, a.work / "finbert_chunks"
    CHUNKS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION).eval()
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    print("labels:", labels, flush=True)
    titles = load_titles()
    print(f"distinct titles: {len(titles):,}", flush=True)
    if a.bench:
        titles = titles.sample(a.bench, random_state=1)
    # random chunk order (fixed seed): any set of finished chunks is a uniform random sample of
    # the distinct titles; within a chunk, titles are sorted by length to limit padding
    titles = titles.sample(frac=1.0, random_state=20240831).reset_index(drop=True)
    n_chunks = int(np.ceil(len(titles) / a.chunk))
    t0 = time.time()
    done = 0
    for c in range(n_chunks):
        fn = CHUNKS / (f"bench_{c:04d}.parquet" if a.bench else f"chunk_{c:04d}.parquet")
        part = titles.iloc[c * a.chunk:(c + 1) * a.chunk]
        part = part.loc[part.str.len().sort_values(kind="stable").index]
        if fn.exists() and not a.bench:
            done += len(part)
            continue
        probs = []
        with torch.inference_mode():
            for i in range(0, len(part), a.batch):
                batch = part.iloc[i:i + a.batch].tolist()
                enc = tok(batch, padding=True, truncation=True, max_length=64, return_tensors="pt")
                probs.append(torch.softmax(model(**enc).logits, dim=-1).numpy())
        p = np.vstack(probs)
        res = pd.DataFrame({"title": part.values})
        for j, lab in enumerate(labels):
            res[f"p_{lab}"] = p[:, j].astype("float32")
        res.to_parquet(fn, index=False)
        done += len(part)
        el = time.time() - t0
        print(f"chunk {c + 1}/{n_chunks} done, {done:,} titles, {el / 60:.1f} min elapsed", flush=True)
    if not a.bench:
        allp = pd.concat([pd.read_parquet(f) for f in sorted(CHUNKS.glob("chunk_*.parquet"))])
        allp.to_parquet(WORK / "finbert_unique_titles.parquet", index=False)
        print("written", len(allp), flush=True)
    else:
        print(f"bench: {len(titles)} titles in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
