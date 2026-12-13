#!/usr/bin/env python3
"""Create the held-out eval set + decontam hash list.

Samples N docs from cleaned local shards -> eval.parquet (uploaded to
nolra-corpus/eval/) + eval_hashes.json (registered into the dedup DB so eval
docs and their exact duplicates never enter training).

Usage: uv run src/make_eval.py --shards corpus_stage/clean/*.parquet --n 3000
"""
import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import polars as pl

import filter_corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=str(REPO / "corpus_stage/eval/eval_ind.parquet"))
    ap.add_argument("--hashes", default=str(REPO / "corpus/manifests/eval_hashes.json"))
    args = ap.parse_args()

    per = max(1, args.n // len(args.shards))
    rng = random.Random(args.seed)
    sampled: list[str] = []
    for p in args.shards:
        df = pl.scan_parquet(p).select("text").collect(engine="streaming")
        rows = df["text"].to_list()
        rng.shuffle(rows)
        sampled.extend(rows[:per])
    print(f"sampled {len(sampled)} eval docs")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"text": sampled}, schema={"text": pl.String}).write_parquet(args.out)

    hashes = [
        int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest(), "big", signed=True)
        for t in sampled
    ]
    Path(args.hashes).parent.mkdir(parents=True, exist_ok=True)
    with open(args.hashes, "w") as f:
        json.dump(hashes, f)

    # decontam: also register into the dedup DB for future filter runs
    filter_corpus.register_eval_hashes(hashes)
    print(f"registered {len(hashes)} eval hashes into dedup DB")

    r = subprocess.run(
        ["hf", "upload", "openfloop/nolra-corpus", args.out, "eval/eval_ind.parquet",
         "--repo-type", "dataset", "--quiet"],
        check=False, capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise SystemExit(f"upload failed: {r.stderr[-500:]}")
    print("uploaded eval set to openfloop/nolra-corpus")


if __name__ == "__main__":
    main()
