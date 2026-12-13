#!/usr/bin/env python3
"""Nolra corpus orchestrator: batch filter + tokenize + upload to openfloop/nolra-corpus.

Stages:
  filter   : raw shard (from nolra-raw, per manifest) -> cleaned parquet -> upload -> delete local
  tokenize : cleaned parquet shards -> packed .npy token shards -> upload

Both stages are resumable via corpus/manifests/build_log.jsonl entries
{stage, key, status: "ok"}.

Usage:
  uv run src/build_corpus.py filter [--limit N]
  uv run src/build_corpus.py tokenize
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

RAW_REPO = "openfloop/nolra-raw"
CLEAN_REPO = "openfloop/nolra-corpus"
MANIFEST = REPO / "corpus/manifests/raw_download_log.jsonl"
BUILD_LOG = REPO / "corpus/manifests/build_log.jsonl"
WORK = REPO / "corpus_stage/build"

FILTER_LANG = "ind_Latn"  # EN handled in a second pass with eng_Latn


def log_ok(stage: str, key: str, stats: dict | None = None) -> None:
    with open(BUILD_LOG, "a") as f:
        f.write(json.dumps({"stage": stage, "key": key, "status": "ok", "stats": stats}) + "\n")


def done(stage: str, key: str) -> bool:
    if not BUILD_LOG.exists():
        return False
    with open(BUILD_LOG) as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("stage") == stage and e.get("key") == key and e.get("status") == "ok":
                return True
    return False


def hf_download(path_in_repo: str, dest_dir: Path, retries: int = 4) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / Path(path_in_repo).name
    # clean files live in nolra-corpus, raw files in nolra-raw
    repo = CLEAN_REPO if path_in_repo.startswith("clean/") else RAW_REPO
    for attempt in range(retries):
        if dest.exists() and dest.stat().st_size > 10_000_000:
            return dest
        r = subprocess.run(
            ["curl", "-sL", "--fail", "-o", str(dest),
             f"https://huggingface.co/datasets/{repo}/resolve/main/{path_in_repo}"],
            check=False,
        )
        if r.returncode == 0 and dest.exists() and dest.stat().st_size > 10_000_000:
            # validate parquet integrity (truncated downloads can pass size check)
            try:
                import polars as pl

                pl.scan_parquet(dest).select(pl.len()).collect()
                return dest
            except Exception:  # noqa: BLE001 - any read error means corrupt file
                dest.unlink(missing_ok=True)
        dest.unlink(missing_ok=True)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download failed after {retries} tries: {path_in_repo}")


def hf_upload(local: Path, path_in_repo: str) -> None:
    r = subprocess.run(
        ["hf", "upload", CLEAN_REPO, str(local), path_in_repo, "--repo-type", "dataset"],
        check=False, capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"upload failed: {r.stderr[-500:]}")


def raw_keys(lang_prefix: str) -> list[str]:
    keys = []
    with open(MANIFEST) as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("status") == "ok" and e.get("shard", "").startswith(lang_prefix):
                keys.append(e["shard"])
    return list(dict.fromkeys(keys))


def stage_filter(limit: int | None, lang_prefix: str) -> None:
    """Filter raw shards; upload cleaned files in folder batches (1 commit / N shards)
    to stay under HF's commit rate limit."""
    import filter_corpus

    keys = raw_keys(lang_prefix)
    if limit:
        keys = keys[:limit]
    todo = [k for k in keys if not done("filter", k)]
    print(f"filter stage: {len(keys)} raw shards, {len(todo)} todo", flush=True)

    BATCH = 16
    pending: list[tuple[str, Path, dict]] = []

    def flush_batch() -> None:
        if not pending:
            return
        n_upload = sum(1 for _k, _o, s in pending if s["kept_docs"] > 0)
        if n_upload:
            r = subprocess.run(
                ["hf", "upload", CLEAN_REPO, str(WORK / "clean"), "clean",
                 "--repo-type", "dataset", "--quiet"],
                check=False, capture_output=True, text=True,
            )
            if r.returncode != 0:
                raise RuntimeError(f"batch upload failed: {r.stderr[-500:]}")
        for key, out, stats in pending:
            # zero-kept shards are true duplicates: no clean file to upload
            out.unlink(missing_ok=True)
            log_ok("filter", key, stats)
        print(f"batch done: {len(pending)} shards ({n_upload} uploaded)", flush=True)
        pending.clear()

    for key in todo:
        remote = f"{key}.parquet" if not key.endswith(".parquet") else key
        local = hf_download(remote, WORK / "raw")
        # per-source-dir layout: clean/<dir>/<file> — dirs reuse identical basenames
        shard_dir = Path(remote).parts[0]
        out = WORK / "clean" / shard_dir / Path(remote).name
        stats = filter_corpus.clean_shard(str(local), str(out), lang_prefix)
        local.unlink(missing_ok=True)
        pending.append((key, out, stats))
        print(f"filtered {key}: kept={stats['kept_docs']}", flush=True)
        if len(pending) >= BATCH:
            flush_batch()
    flush_batch()
    print("filter stage complete", flush=True)


def stage_tokenize(lang_prefix: str) -> None:
    """Tokenize cleaned shards -> packed .npy streams (64M tokens each),
    skipping eval-set hashes (decontam). Uploads in folder batches."""
    import hashlib

    import numpy as np
    import polars as pl
    from tokenizers import Tokenizer

    tok_path = REPO / "tokenizer/nolra_bpe.json"
    tok = Tokenizer.from_file(str(tok_path))
    eot = tok.get_vocab()["</s>"]

    eval_hashes: set[int] = set()
    eval_file = REPO / "corpus/manifests/eval_hashes.json"
    if eval_file.exists():
        with open(eval_file) as fh:
            eval_hashes = set(json.load(fh))
    print(f"decontam: {len(eval_hashes)} eval hashes loaded", flush=True)

    keys = []
    with open(BUILD_LOG) as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("stage") == "filter" and e.get("status") == "ok" and lang_prefix in e.get("key", ""):
                keys.append(e["key"])
    todo = list(dict.fromkeys(k for k in keys if not done("tokenize", k)))
    print(f"tokenize stage: {len(keys)} cleaned shards, {len(todo)} todo", flush=True)

    TOKENS_PER_SHARD = 64_000_000
    UPLOAD_BATCH = 16
    arr = np.empty(TOKENS_PER_SHARD, dtype=np.uint32)
    pos = 0
    shard_idx = 0
    total_tokens = 0
    pending: list[Path] = []

    def flush(full: bool) -> None:
        nonlocal arr, pos, shard_idx, pending
        if pos == 0:
            return
        out = WORK / f"tokens_{lang_prefix}_{shard_idx:05d}.npy"
        out.parent.mkdir(parents=True, exist_ok=True)
        if full:
            arr.tofile(out)
        else:
            arr[:pos].tofile(out)
        shard_idx += 1
        pos = 0
        pending.append(out)
        if len(pending) >= UPLOAD_BATCH or not full:
            _upload_tokens(pending, lang_prefix)
            pending = []

    def _upload_tokens(files: list[Path], _lp: str) -> None:
        r = subprocess.run(
            ["hf", "upload", CLEAN_REPO, str(WORK), "tokens", "--repo-type", "dataset", "--quiet"],
            check=False, capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"token upload failed: {r.stderr[-500:]}")
        for f_ in files:
            f_.unlink(missing_ok=True)
        print(f"uploaded {len(files)} token shard(s)", flush=True)

    for key in todo:
        local = hf_download(f"clean/{Path(key).parts[0]}/{Path(key).name}", WORK / "clean")
        df = pl.scan_parquet(local).select("text").collect(engine="streaming")
        # encode in chunks to bound memory; skip eval docs (decontam) by hash
        CHUNK = 10_000
        for chunk in df.iter_slices(CHUNK):
            texts = [
                t for t in chunk["text"]
                if int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest(), "big", signed=True)
                not in eval_hashes
            ]
            for e in tok.encode_batch_fast(texts):
                n = len(e.ids) + 1
                if pos + n > TOKENS_PER_SHARD:
                    flush(full=True)
                arr[pos:pos + n - 1] = e.ids
                arr[pos + n - 1] = eot
                pos += n
                total_tokens += n
        local.unlink(missing_ok=True)
        log_ok("tokenize", key)
        print(f"tokenized {key} (total {total_tokens:,})", flush=True)
    flush(full=False)
    print(f"tokenize stage complete: {total_tokens:,} tokens, {shard_idx} files", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["filter", "tokenize"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--lang", default="ind_Latn")
    args = ap.parse_args()
    if args.stage == "filter":
        stage_filter(args.limit, args.lang)
    else:
        stage_tokenize(args.lang)


if __name__ == "__main__":
    main()
