#!/usr/bin/env python3
"""Train a BPE tokenizer on a sample of cleaned corpus.

Reads cleaned parquet shards, samples ~400MB of text, trains BPE (vocab 32k),
saves tokenizer to tokenizer/nolra_bpe.json + uploads to HF nolra-corpus.

Usage: uv run src/train_tokenizer.py <clean_parquet...> --out tokenizer/nolra_bpe.json
"""
import argparse
import json
import random

from tokenizers import Tokenizer, models, trainers

VOCAB_SIZE = 32768
SPECIALS = ["<unk>", "<s>", "</s>", "<pad>"]


def iter_docs(paths: list[str]):
    import polars as pl

    for p in paths:
        f = pl.scan_parquet(p)
        for batch in f.select("text").collect(engine="streaming").iter_slices(20_000):
            yield from batch["text"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="tokenizer/nolra_bpe.json")
    ap.add_argument("--sample-docs", type=int, default=400_000)
    ap.add_argument("--vocab", type=int, default=32768)
    args = ap.parse_args()

    docs = []
    random.Random(42)
    # reservoir-ish sample: take every k-th doc so we span shards evenly
    len(args.inputs)
    per_shard = max(1, args.sample_docs // max(1, len(args.inputs)))
    for p in args.inputs:
        import polars as pl

        df = pl.scan_parquet(p).select("text").collect(engine="streaming")
        k = max(1, df.height // per_shard)
        docs.extend(t[:10_000] for t in df["text"][::k].to_list()[:per_shard])
    print(f"sampled {len(docs)} docs for tokenizer training", flush=True)

    tok = Tokenizer(models.BPE())
    tok.train_from_iterator(
        iter(docs),
        trainers.BpeTrainer(
            vocab_size=args.vocab,
            special_tokens=SPECIALS,
            min_frequency=2,
        ),
    )
    tok.save(args.out)
    print(json.dumps({"vocab_size": tok.get_vocab_size(), "n_docs": len(docs)}))


if __name__ == "__main__":
    main()
