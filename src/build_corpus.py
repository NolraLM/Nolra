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


def hf_download(path_in_repo: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / Path(path_in_repo).name
    if not dest.exists() or dest.stat().st_size < 10_000_000:
        subprocess.run(
            ["curl", "-sL", "--fail", "-o", str(dest),
             f"https://huggingface.co/datasets/{RAW_REPO}/resolve/main/{path_in_repo}"],
            check=True,
        )
    return dest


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
    return keys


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
            if stats["kept_docs"] > 0:
                out.unlink(missing_ok=True)
            else:
                # all-duplicate shard: cleaned content already covered elsewhere
                out.unlink(missing_ok=True)
            log_ok("filter", key, stats)
        print(f"batch done: {len(pending)} shards ({n_upload} uploaded)", flush=True)
        pending.clear()

    for key in todo:
        remote = f"{key}.parquet" if not key.endswith(".parquet") else key
        local = hf_download(remote, WORK / "raw")
        out = WORK / "clean" / Path(remote).name
        stats = filter_corpus.clean_shard(str(local), str(out), lang_prefix)
        local.unlink(missing_ok=True)
        pending.append((key, out, stats))
        print(f"filtered {key}: kept={stats['kept_docs']}", flush=True)
        if len(pending) >= BATCH:
            flush_batch()
    flush_batch()
    print("filter stage complete", flush=True)


def stage_tokenize(lang_prefix: str) -> None:
    from tokenizers import Tokenizer

    tok_path = REPO / "tokenizer/nolra_bpe.json"
    tok = Tokenizer.from_file(str(tok_path))
    # iterate cleaned shard keys from build log
    keys = []
    with open(BUILD_LOG) as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("stage") == "filter" and e.get("status") == "ok" and lang_prefix in e.get("key", ""):
                keys.append(e["key"])
    print(f"tokenize stage: {len(keys)} cleaned shards", flush=True)
    # download cleaned shards, encode, pack
    buffer: list[list[int]] = []
    buffer_len = 0
    shard_idx = sum(
        1 for k in raw_keys("tokens/")  # placeholder count of existing token files
    ) if False else 0
    for key in keys:
        local = hf_download(f"clean/{lang_prefix}/{key}.parquet", WORK / "clean")
        import polars as pl

        texts = pl.scan_parquet(local).select("text").collect(engine="streaming")["text"].to_list()
        for e in tok.encode_batch_fast(texts):
            ids = e.ids
            buffer.append(ids)
            buffer.append([tok.get_vocab()["</s>"]])
            buffer_len += len(ids) + 1
            if buffer_len >= 64_000_000:
                import numpy as np

                flat = np.fromiter((i for ids_ in buffer for i in ids_), dtype=np.uint32, count=buffer_len)
                out = WORK / f"tokens_{lang_prefix}_{shard_idx:05d}.npy"
                flat.tofile(out)
                hf_upload(out, f"tokens/{out.name}")
                out.unlink(missing_ok=True)
                shard_idx += 1
                buffer = []
                buffer_len = 0
        local.unlink(missing_ok=True)
        log_ok("tokenize", key)
    if buffer:
        import numpy as np

        flat = np.fromiter((i for ids_ in buffer for i in ids_), dtype=np.uint32, count=buffer_len)
        out = WORK / f"tokens_{lang_prefix}_{shard_idx:05d}.npy"
        flat.tofile(out)
        hf_upload(out, f"tokens/{out.name}")
        out.unlink(missing_ok=True)
    print("tokenize stage complete", flush=True)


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
