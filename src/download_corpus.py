#!/usr/bin/env python3
"""Download HPLT2.0 shards and mirror them to openfloop/nolra-raw.

Batch processing: download shard -> upload to HF -> delete local -> log manifest.
Designed for small disk (43GB) and 7GB RAM. Bandwidth-bound, safe to run long.
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_RAW = "openfloop/nolra-raw"
WORKDIR = Path("/workspace/Nolra")
STAGE = WORKDIR / "corpus_stage"  # local staging dir, outside git
MANIFEST = WORKDIR / "corpus" / "manifests" / "raw_download_log.jsonl"


def run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"cmd failed: {cmd}\n{r.stdout[-500:]}\n{r.stderr[-500:]}")
    return r.stdout


def list_shards(source_dir: str, limit: int | None = None) -> list[str]:
    out = run(["curl", "-s", f"https://huggingface.co/api/datasets/HPLT/HPLT2.0_cleaned/tree/main/{source_dir}"])
    tree = json.loads(out)
    return sorted(t["path"] for t in tree if t["path"].endswith(".parquet"))


def done_ok(shard: str) -> bool:
    """Skip shards already mirrored successfully per manifest."""
    if not MANIFEST.exists():
        return False
    with open(MANIFEST) as fh:
        for line in fh:
            try:
                e = json.loads(line)
                if e.get("shard") == shard and e.get("status") == "ok":
                    return True
            except json.JSONDecodeError:
                continue
    return False


def process_batch(shards: list[str], tmp_dir: str, batch_size: int = 24) -> None:
    """Download `batch_size` shards, upload the folder once (1 commit), cleanup."""
    from pathlib import Path as P

    for base in range(0, len(shards), batch_size):
        chunk = shards[base:base + batch_size]
        todo = [s for s in chunk if not done_ok(s)]
        if not todo:
            for s in chunk:
                print(f"skip (done) {s}", flush=True)
            continue
        stage = P(tmp_dir) / "batch"
        if stage.exists():
            for f_ in stage.rglob("*"):
                if f_.is_file():
                    f_.unlink()
        for shard in todo:
            run(["hf", "download", "HPLT/HPLT2.0_cleaned", shard,
                 "--repo-type", "dataset", "--local-dir", str(stage)])
        local_files = [p for p in stage.rglob("*.parquet")]
        if len(local_files) < len(todo):
            raise RuntimeError(f"missing downloads: {len(local_files)}/{len(todo)}")
        # drop hf download cache so only parquet files are committed;
        # remove the WHOLE dir or hf's next download resume breaks
        cache = stage / ".cache"
        if cache.exists():
            shutil.rmtree(cache, ignore_errors=True)
        # single folder upload = 1 commit for up to `batch_size` shards
        first = P(chunk[0]).parts[0]
        # stage already mirrors repo layout: stage/<source_dir>/<file> -> upload at root
        uploaded = False
        for attempt in range(5):
            up = subprocess.run(
                ["hf", "upload", REPO_RAW, str(stage), ".", "--repo-type", "dataset", "--quiet"],
                check=False, capture_output=True, text=True,
            )
            if up.returncode == 0:
                uploaded = True
                break
            print(f"upload attempt {attempt + 1} failed: {up.stderr[-200:]}", flush=True)
            time.sleep(120 * (attempt + 1))
        if not uploaded:
            raise RuntimeError(f"batch upload failed after retries: {chunk[0]}..{chunk[-1]}")
        for shard in chunk:
            with open(MANIFEST, "a") as f:
                f.write(json.dumps({"source_dir": first, "shard": shard, "status": "ok"}) + "\n")
        print(f"batch uploaded {len(todo)} shards ({chunk[0]} .. {chunk[-1]})", flush=True)
        for f_ in stage.rglob("*"):
            if f_.is_file():
                f_.unlink()


def main() -> None:
    source_dir = sys.argv[1]          # e.g. ind_Latn_1
    start = int(sys.argv[2])          # shard index start
    count = int(sys.argv[3])          # how many shards this run
    tmp_dir = sys.argv[4] if len(sys.argv) > 4 else "/tmp/nolra_dl"
    shards = list_shards(source_dir)[start:start + count]
    Path(MANIFEST.parent).mkdir(parents=True, exist_ok=True)
    process_batch(shards, tmp_dir)


if __name__ == "__main__":
    main()
