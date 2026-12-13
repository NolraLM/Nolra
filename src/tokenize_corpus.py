#!/usr/bin/env python3
"""Tokenize cleaned corpus shards into packed binary shards for training.

Input: cleaned parquet shards (text column).
Output: .npy uint32 token streams (docs separated by </s>), ~64M tokens/file.

Usage: uv run src/tokenize_corpus.py <clean.parquet...> --tok tokenizer/nolra_bpe.json --out-dir corpus_stage/tokens
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from tokenizers import Tokenizer

TOKENS_PER_SHARD = 64_000_000  # 64M x 4B = 256MB per .npy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--tok", default="tokenizer/nolra_bpe.json")
    ap.add_argument("--out-dir", default="corpus_stage/tokens")
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tok)
    tok.enable_parallelism()
    eot = tok.get_vocab()["</s>"]
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    buffer: list[list[int]] = []
    buffer_len = 0
    shard_idx = 0
    total_tokens = 0
    total_docs = 0
    t0 = time.time()

    def flush() -> None:
        nonlocal buffer, buffer_len, shard_idx
        if not buffer:
            return
        flat = np.fromiter(
            (i for ids in buffer for i in ids), dtype=np.uint32, count=buffer_len
        )
        out = Path(args.out_dir) / f"tokens_{shard_idx:05d}.npy"
        flat.tofile(out)
        print(f"wrote {out.name} ({buffer_len:,} tokens)", flush=True)
        shard_idx += 1

    for p in args.inputs:
        df = pl.scan_parquet(p).select("text").collect(engine="streaming")
        texts = df["text"].to_list()
        encs = tok.encode_batch_fast(texts)  # rust-parallel
        for e in encs:
            ids = e.ids
            buffer.append(ids)
            buffer.append([eot])
            buffer_len += len(ids) + 1
            total_tokens += len(ids) + 1
            total_docs += 1
            if buffer_len >= TOKENS_PER_SHARD:
                flush()
    flush()
    print(json.dumps({"total_tokens": total_tokens, "shards": shard_idx, "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
