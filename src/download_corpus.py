#!/usr/bin/env python3
"""Download HPLT2.0 shards and mirror them to openfloop/nolra-raw.

Batch processing: download shard -> upload to HF -> delete local -> log manifest.
Designed for small disk (43GB) and 7GB RAM. Bandwidth-bound, safe to run long.
"""
import json
import os
import subprocess
import sys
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


def process(shard_path: str, tmp_dir: str) -> None:
    # 1. download
    run(["hf", "download", "HPLT/HPLT2.0_cleaned", shard_path, "--repo-type", "dataset", "--local-dir", tmp_dir])
    local = Path(tmp_dir) / shard_path
    if not local.exists():
        raise FileNotFoundError(local)
    # 2. upload mirror (same layout in nolra-raw)
    run(["hf", "upload", REPO_RAW, str(local), shard_path, "--repo-type", "dataset", "--quiet"])
    # 3. delete local
    local.unlink()


def main() -> None:
    source_dir = sys.argv[1]          # e.g. ind_Latn_1
    start = int(sys.argv[2])          # shard index start
    count = int(sys.argv[3])          # how many shards this run
    tmp_dir = sys.argv[4] if len(sys.argv) > 4 else "/tmp/nolra_dl"
    shards = list_shards(source_dir)[start:start + count]
    Path(MANIFEST.parent).mkdir(parents=True, exist_ok=True)
    for i, shard in enumerate(shards):
        if done_ok(shard):
            print(f"skip (done) {shard}", flush=True)
            continue
        print(f"[{start + i + 1}/{count}] {shard}", flush=True)
        try:
            process(shard, tmp_dir)
            status = "ok"
        except Exception as e:  # noqa: BLE001 - log and continue
            print(f"FAIL {shard}: {e}", file=sys.stderr)
            status = f"error: {e}"
        with open(MANIFEST, "a") as f:
            f.write(json.dumps({"source_dir": source_dir, "shard": shard, "status": status}) + "\n")
        # cleanup staging
        for root, _dirs, files in os.walk(tmp_dir, topdown=False):
            for name in files:
                Path(root, name).unlink()


if __name__ == "__main__":
    main()
