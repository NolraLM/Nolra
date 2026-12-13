#!/usr/bin/env python3
"""Nolra corpus filter: streaming per-shard cleaner.

Pipeline per shard (parquet, HPLT layout):
  1. language gate   : keep rows lang == target AND prob > 0.85 (HPLT's own langid)
  2. cheap regex trim: drop docs with spam keywords (slot/judi/porn/...)
  3. python checks   : min words, alpha ratio, global exact dedup (sqlite 64-bit hash)

Decontam mechanism: eval-set documents are registered into the same dedup DB
before filtering, so they (and their exact duplicates) never enter training.

Output: cleaned parquet (text column only) + JSON stats printed to stdout.

Usage: uv run src/filter_corpus.py IN.parquet OUT.parquet --lang ind
"""
import argparse
import hashlib
import sqlite3
import time
from pathlib import Path

import polars as pl

MIN_WORDS = 40
MIN_ALPHA_RATIO = 0.7
MIN_LANG_PROB = 0.85
DEDUP_DB = "/workspace/Nolra/corpus_stage/dedup_hashes.sqlite"

SPAM_RX = (
    r"(?i)(slot|judi online|togel|casino|poker online|porn|escort|viagra"
    r"|gacor|bandar bola|situs resmi slot|agen sbobet)"
)


def dedup_db() -> sqlite3.Connection:
    Path(DEDUP_DB).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DEDUP_DB)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("CREATE TABLE IF NOT EXISTS seen (h INTEGER PRIMARY KEY)")
    return con


def register_eval_hashes(hashes: list[int]) -> None:
    """Decontam: eval docs enter the dedup table so training never sees them."""
    con = dedup_db()
    con.executemany("INSERT OR IGNORE INTO seen(h) VALUES(?)", [(h,) for h in hashes])
    con.commit()


def clean_shard(in_path: str, out_path: str, target_lang: str, batch: int = 50_000) -> dict:
    con = dedup_db()
    lazy = (
        pl.scan_parquet(in_path)
        .with_columns(
            top_lang=pl.col("lang").list.get(0),
            top_prob=pl.col("prob").list.get(0),
        )
        .filter(pl.col("top_lang") == target_lang)
        .filter(pl.col("top_prob") > MIN_LANG_PROB)
        .filter(pl.col("text").str.len_chars() > 200)
        .filter(
            pl.col("text")
            .str.to_lowercase()
            .str.contains(SPAM_RX)
            .not_()
        )
        .select("text")
    )
    total_lang = lazy.select(pl.len()).collect(engine="streaming").item()

    kept: list[str] = []
    dropped_short = dropped_alpha = dropped_dup = 0
    t0 = time.time()
    for chunk in lazy.collect(engine="streaming").iter_slices(batch):
        new_texts = []
        for text in chunk["text"]:
            if len(text.split()) < MIN_WORDS:
                dropped_short += 1
                continue
            letters = sum(ch.isalpha() for ch in text)
            if letters / max(len(text), 1) < MIN_ALPHA_RATIO:
                dropped_alpha += 1
                continue
            h = int.from_bytes(
                hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(),
                "big",
                signed=True,
            )
            cur = con.execute("INSERT OR IGNORE INTO seen(h) VALUES(?)", (h,))
            if cur.rowcount == 0:
                dropped_dup += 1
                continue
            new_texts.append(text)
        kept.extend(new_texts)

    out = pl.DataFrame({"text": kept}, schema={"text": pl.String})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(out_path)
    n_words = out["text"].str.split(" ").list.len().sum()
    stats = {
        "in_path": in_path,
        "lang_rows": total_lang,
        "kept_docs": len(kept),
        "kept_words": int(n_words),
        "dropped_short": dropped_short,
        "dropped_alpha": dropped_alpha,
        "dropped_dup": dropped_dup,
        "secs": round(time.time() - t0, 1),
    }
    con.commit()
    con.close()
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("in_path")
    ap.add_argument("out_path")
    ap.add_argument("--lang", default="ind_Latn")
    args = ap.parse_args()
    print(clean_shard(args.in_path, args.out_path, args.lang))


if __name__ == "__main__":
    main()
