#!/usr/bin/env python3
"""Nolra build pipeline on Kaggle CPU (internet-enabled, account aryaseptiananggara).

Cycle (one `run` = one Kaggle session, up to ~12h):
  prepare : shard_list.json (unfiltered raw keys) + dedup.sqlite + tokenizer.json
            + eval_hashes.json -> Kaggle dataset `nolra-state` (new version)
            -> push kernel `nolra-builder` (script generated from template)
  wait    : poll kernel status every 15 min until COMPLETE/ERROR
  collect : download kernel output -> upload .npy tokens to nolra-corpus/tokens,
            append build_log entries, upload updated dedup.sqlite back to state
            dataset for the next run.

Usage: uv run src/kaggle_pipeline.py run [--max-shards 60] [--repeats N]
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from build_corpus import BUILD_LOG

KAGGLE_USER = "aryaseptiananggara"
STATE_DATASET = f"{KAGGLE_USER}/nolra-state"
KERNEL = f"{KAGGLE_USER}/nolra-builder"
RAW_REPO = "openfloop/nolra-raw"
CLEAN_REPO = "openfloop/nolra-corpus"
STATE_DIR = Path("/workspace/Nolra/corpus_stage/state")
OUT_DIR = Path("/workspace/Nolra/corpus_stage/kout")
MAX_MINUTES = 13 * 60

KERNEL_SCRIPT = '''# Nolra builder: filter + tokenize raw shards (input: nolra-state dataset)
# Runs up to ~11h, uploads tokens to HF incrementally.
import hashlib, json, os, shutil, sqlite3, subprocess as sp, time, urllib.request
from pathlib import Path

import polars as pl
from tokenizers import Tokenizer

sp.run(["pip", "install", "-q", "huggingface_hub", "polars", "tokenizers"], check=False)

IN = "/kaggle/input/nolra-state"
WORK = Path("/kaggle/working")
HF_TOKEN = open(f"{IN}/hf_token.txt").read().strip()
from huggingface_hub import HfApi
api = HfApi(token=HF_TOKEN)

(shards_dir := WORK / "raw").mkdir(exist_ok=True)
(shards_out := WORK / "out").mkdir(exist_ok=True)
DEADLINE = time.time() + 11 * 3600
UPLOAD_EVERY = 8  # shards per HF commit

shard_list = json.load(open(f"{IN}/shard_list.json"))
try:
    ALLOW_RESEEN = open(f"{IN}/allow_reseen.txt").read().strip() == "1"
except FileNotFoundError:
    ALLOW_RESEEN = False
eval_hashes = set(json.load(open(f"{IN}/eval_hashes.json")))
shutil.copy(f"{IN}/dedup.sqlite", WORK / "dedup.sqlite")
con = sqlite3.connect(WORK / "dedup.sqlite")
con.execute("PRAGMA journal_mode=WAL")
con.execute("PRAGMA synchronous=NORMAL")
con.execute("CREATE TABLE IF NOT EXISTS seen (h INTEGER PRIMARY KEY)")

tok = Tokenizer.from_file(f"{IN}/tokenizer.json")
eot = tok.get_vocab()["</s>"]

results = []

SPAM_RX = r"(slot|judi online|togel|casino|poker online|porn|escort|viagra|gacor|bandar bola|situs resmi slot|agen sbobet)"

def lang_of(shard):
    d = shard.split("/")[0]
    return "ind_Latn" if d.startswith("ind") else ("eng_Latn" if d.startswith("eng") else "ind_Latn")

def flush_results():
    with open(WORK / "results.json", "w") as fh:
        json.dump(results, fh)

def upload_batch():
    api.upload_folder(folder_path=str(shards_out), repo_id="openfloop/nolra-corpus",
                      repo_type="dataset", path_in_repo="tokens", commit_message="tokens from kaggle run")
    for f_ in shards_out.iterdir():
        f_.unlink()

import numpy as np
done_count = 0
for shard in shard_list:
    if time.time() > DEADLINE:
        print("deadline reached, finalizing", flush=True)
        break
    try:
        dest = shards_dir / Path(shard).name
        if not dest.exists():
            url = f"https://huggingface.co/datasets/openfloop/nolra-raw/resolve/main/{shard}"
            urllib.request.urlretrieve(url, dest)
        target = lang_of(shard)
        lazy = (
            pl.scan_parquet(dest)
            .with_columns(top_lang=pl.col("lang").list.get(0), top_prob=pl.col("prob").list.get(0))
            .filter(pl.col("top_lang") == target)
            .filter(pl.col("top_prob") > 0.85)
            .filter(pl.col("text").str.len_chars() > 200)
            .filter(pl.col("text").str.to_lowercase().str.contains(SPAM_RX).not_())
            .select("text")
        )
        df = lazy.collect()
        buf = bytearray()
        n_tokens = 0
        for chunk in df.iter_slices(20_000):
            texts = []
            for t in chunk["text"]:
                if len(t.split()) < 40:
                    continue
                letters = sum(c.isalpha() for c in t)
                if letters / max(len(t), 1) < 0.7:
                    continue
                h = int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "big", signed=True)
                if h in eval_hashes:
                    continue
                cur = con.execute("INSERT OR IGNORE INTO seen(h) VALUES(?)", (h,))
                if cur.rowcount == 0 and not ALLOW_RESEEN:
                    continue
                texts.append(t)
            encs = tok.encode_batch_fast(texts)
            for e in encs:
                buf.extend(np.array(e.ids + [eot], dtype=np.uint32).tobytes())
                n_tokens += len(e.ids) + 1
        a = np.frombuffer(bytes(buf), dtype=np.uint32)
        out = shards_out / (shard.replace("/", "_").replace(".parquet", "") + ".npy")
        a.tofile(out)
        results.append({"key": shard, "kept_docs": int(df.height), "n_tokens": n_tokens})
        done_count += 1
        dest.unlink()
        del buf, a
        con.commit()
        flush_results()
        print("done", shard, n_tokens, flush=True)
        if done_count % UPLOAD_EVERY == 0:
            con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            upload_batch()
            api.upload_file(path_or_fileobj=str(WORK / "dedup.sqlite"),
                            path_in_repo="_state/dedup.sqlite", repo_id="openfloop/nolra-corpus",
                            repo_type="dataset", commit_message="dedup checkpoint")
            print("batch uploaded", flush=True)
    except Exception as e:
        print("FAIL", shard, repr(e)[:200], flush=True)
        results.append({"key": shard, "error": repr(e)[:300]})

con.execute("PRAGMA wal_checkpoint(TRUNCATE);"); con.close()
upload_batch()
flush_results()
api.upload_file(path_or_fileobj=str(WORK / "dedup.sqlite"),
                path_in_repo="_state/dedup.sqlite", repo_id="openfloop/nolra-corpus",
                repo_type="dataset", commit_message="dedup final")
print("BUILDER_DONE", flush=True)
'''


def kaggle(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    r = subprocess.run(["kaggle", *args], check=False, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args[:3])} failed: {r.stderr[-500:]}")
    return r


# time-based picking: kernel runs up to 11h (uploads incrementally)
MIN_PER_SHARD = {"eng": 5.5, "ind": 2.0}
TIME_BUDGET_MIN = 11 * 60
# composition cap: ID full (~39B tok), EN capped (~14B tok ≈ 215 shards)
EN_MAX_TOKENIZED_SHARDS = 215

def pick_shards(todo: list[str], max_shards: int) -> list[str]:
    budget = TIME_BUDGET_MIN
    picked = []
    for k in todo:
        m = MIN_PER_SHARD["eng"] if k.startswith("eng") else MIN_PER_SHARD["ind"]
        if budget - m < 0:
            break
        budget -= m
        picked.append(k)
    return picked


def raw_keys() -> list[str]:
    keys = []
    with open(BUILD_LOG.parent / "raw_download_log.jsonl") as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("status") == "ok":
                keys.append(e["shard"])
    return list(dict.fromkeys(keys))


def done_keys() -> set[str]:
    out = set()
    if not BUILD_LOG.exists():
        return out
    with open(BUILD_LOG) as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("stage") == "filter" and e.get("status") == "ok":
                out.add(e["key"])
    return out


def en_done_count() -> int:
    """count UNIQUE EN shards already tokenized."""
    if not BUILD_LOG.exists():
        return 0
    seen = set()
    with open(BUILD_LOG) as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("stage") == "tokenize" and e.get("status") == "ok":
                seen.add(e["key"])
    return sum(1 for k in seen if k.startswith("eng"))


def log_ok(key: str, stats: dict) -> None:
    with open(BUILD_LOG, "a") as f:
        f.write(json.dumps({"stage": "filter", "key": key, "status": "ok", "stats": stats}) + "\n")
    with open(BUILD_LOG, "a") as f:
        f.write(json.dumps({"stage": "tokenize", "key": key, "status": "ok"}) + "\n")


def prepare(max_shards: int) -> list[str]:
    pending = [k for k in raw_keys() if k not in done_keys()]
    if en_done_count() >= EN_MAX_TOKENIZED_SHARDS:
        print(f"EN cap reached ({EN_MAX_TOKENIZED_SHARDS} shards) — skipping all EN shards")
        pending = [k for k in pending if not k.startswith("eng")]
    todo = pick_shards(pending, max_shards)
    if not todo:
        print("no shards to process")
        return []
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    for f_ in ("dedup_hashes.sqlite", "dedup_hashes.sqlite-wal", "dedup_hashes.sqlite-shm"):
        src = Path("/workspace/Nolra/corpus_stage") / f_
        if f_.endswith(("-wal", "-shm")) and not src.exists():
            continue
        dst = STATE_DIR / f_.replace("dedup_hashes", "dedup")
        shutil.copy(src, dst)
    shutil.copy(REPO / "tokenizer/nolra_bpe.json", STATE_DIR / "tokenizer.json")
    shutil.copy(REPO / "corpus/manifests/eval_hashes.json", STATE_DIR / "eval_hashes.json")
    hf_tok = subprocess.run(
        ["grep", "-oE", r"hf_[A-Za-z0-9]+", str(Path.home() / ".secrets/hf_token.env")],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()[0]
    (STATE_DIR / "hf_token.txt").write_text(hf_tok)
    with open(STATE_DIR / "shard_list.json", "w") as fh:
        json.dump(todo, fh)
    # checkpoint wal into the main db file before shipping
    subprocess.run(
        ["sqlite3", str(STATE_DIR / "dedup.sqlite"), "PRAGMA wal_checkpoint(TRUNCATE);"],
        check=False,
    )
    meta = {
        "title": "nolra-state",
        "id": STATE_DATASET,
        "licenses": [{"name": "CC0-1.0"}],
    }
    with open(STATE_DIR / "dataset-metadata.json", "w") as fh:
        json.dump(meta, fh)
    r = kaggle("datasets", "create", "-p", str(STATE_DIR), check=False)
    if r.returncode != 0:
        # dataset exists -> version it
        meta2 = {"title": "nolra-state", "id": STATE_DATASET, "licenses": [{"name": "CC0-1.0"}]}
        with open(STATE_DIR / "dataset-metadata.json", "w") as fh:
            json.dump(meta2, fh)
        rv = kaggle("datasets", "version", "-p", str(STATE_DIR), "-m", "update state", check=False)
        if rv.returncode != 0:
            print("VERSION FAIL:", rv.stdout[-300:], rv.stderr[-300:], flush=True)
            raise RuntimeError("dataset version failed")
    # wait for the dataset version to finish processing before attaching it,
    # and VERIFY it actually serves our shard list (stale-version race guard)
    ver_dir = Path("/tmp/nolra_vercheck")
    for attempt in range(5):
        time.sleep(60)
        ok = False
        for _ in range(30):
            st = kaggle("datasets", "status", STATE_DATASET, check=False).stdout.strip()
            if "ready" in st.lower() or "complete" in st.lower():
                break
            time.sleep(30)
        shutil.rmtree(ver_dir, ignore_errors=True)
        ver_dir.mkdir(parents=True, exist_ok=True)
        dl = kaggle("datasets", "download", "-f", "shard_list.json", STATE_DATASET,
                    "-p", str(ver_dir), check=False)
        served = None
        if dl.returncode == 0:
            with open(ver_dir / "shard_list.json") as fh:
                served = json.load(fh)
        if served == todo:
            ok = True
        if ok:
            print("state dataset verified (shard list matches)", flush=True)
            break
        print(f"state dataset stale, re-versioning (attempt {attempt + 1})", flush=True)
        kaggle("datasets", "version", "-p", str(STATE_DIR), "-m", "re-version state")
    else:
        raise RuntimeError("could not verify state dataset version")
    # push kernel
    kdir = Path("/tmp/nolra_kernel")
    kdir.mkdir(exist_ok=True)
    (kdir / "nolra_builder.py").write_text(KERNEL_SCRIPT)
    kmeta = {
        "id": KERNEL,
        "title": "nolra-builder",
        "code_file": "nolra_builder.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [STATE_DATASET],
        "competition_sources": [],
        "kernel_sources": [],
    }
    with open(kdir / "kernel-metadata.json", "w") as fh:
        json.dump(kmeta, fh)
    kaggle("kernels", "push", "-p", str(kdir))
    print(f"kernel pushed with {len(todo)} shards: {todo[0]} .. {todo[-1]}")
    return todo


def wait_and_collect(todo: list[str]) -> None:
    waited = 0
    while waited < MAX_MINUTES:
        time.sleep(900)
        waited += 15
        s = kaggle("kernels", "status", KERNEL, check=False).stdout
        print(f"[{waited}m] {s.strip()}", flush=True)
        if "COMPLETE" in s or "ERROR" in s or "CANCEL" in s:
            break
    shutil.rmtree(OUT_DIR, ignore_errors=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", KERNEL, "-p", str(OUT_DIR))
    # log results
    with open(OUT_DIR / "results.json") as fh:
        results = json.load(fh)
    already = done_keys()
    n_new = 0
    for e in results:
        if "error" in e or e["key"] in already:
            continue
        log_ok(e["key"], {"kept_docs": e["kept_docs"], "kaggle_tokens": e["n_tokens"]})
        n_new += 1
    print(f"logged {n_new} new shards")
    # ship updated dedup db back into state dataset
    db = OUT_DIR / "dedup.sqlite"
    if db.exists():
        shutil.copy(db, STATE_DIR / "dedup.sqlite")
        # sync the authoritative server-side DB used by the downloader/filter tools
        shutil.copy(db, Path("/workspace/Nolra/corpus_stage/dedup_hashes.sqlite"))
        kaggle("datasets", "version", "-p", str(STATE_DIR), "-m", "dedup db update")
        print("state dataset updated")


def collect_once() -> None:
    """collect the last kernel run without re-uploading tokens (kernel did it)."""
    shutil.rmtree(OUT_DIR, ignore_errors=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", KERNEL, "-p", str(OUT_DIR))
    with open(OUT_DIR / "results.json") as fh:
        results = json.load(fh)
    already = done_keys()
    n_new = 0
    for e in results:
        if "error" in e or e["key"] in already:
            continue
        log_ok(e["key"], {"kept_docs": e["kept_docs"], "kaggle_tokens": e["n_tokens"]})
        n_new += 1
    print(f"logged {n_new} new shards")
    db = OUT_DIR / "dedup.sqlite"
    if db.exists():
        shutil.copy(db, STATE_DIR / "dedup.sqlite")
        shutil.copy(db, Path("/workspace/Nolra/corpus_stage/dedup_hashes.sqlite"))
        kaggle("datasets", "version", "-p", str(STATE_DIR), "-m", "dedup db update")
        print("state dataset updated")
    time.sleep(60)
    for _ in range(30):
        st = kaggle("datasets", "status", STATE_DATASET, check=False).stdout.strip()
        if "ready" in st.lower() or "complete" in st.lower():
            print("dataset:", st)
            break
        time.sleep(30)


def run_repair_id() -> None:
    """re-tokenize ID shards whose tokens were lost (allow_reseen=1), loop until done."""
    with open(REPO / "corpus/manifests/id_missing.json") as fh:
        missing = json.load(fh)
    for rep in range(20):
        todo = pick_shards(missing, 100000)
        if not todo:
            print("REPAIR_DONE")
            return
        print(f"repair run {rep + 1}: {len(todo)} shards", flush=True)
        _prepare_custom(todo, allow_reseen=True)
        wait_and_collect(todo)
        missing = [k for k in missing if k not in done_keys()]


def _prepare_custom(todo: list[str], allow_reseen: bool = False) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    for f_ in ("dedup_hashes.sqlite", "dedup_hashes.sqlite-wal", "dedup_hashes.sqlite-shm"):
        src = Path("/workspace/Nolra/corpus_stage") / f_
        if f_.endswith(("-wal", "-shm")) and not src.exists():
            continue
        shutil.copy(src, STATE_DIR / f_.replace("dedup_hashes", "dedup"))
    shutil.copy(REPO / "tokenizer/nolra_bpe.json", STATE_DIR / "tokenizer.json")
    shutil.copy(REPO / "corpus/manifests/eval_hashes.json", STATE_DIR / "eval_hashes.json")
    hf_tok = subprocess.run(
        ["grep", "-oE", r"hf_[A-Za-z0-9]+", str(Path.home() / ".secrets/hf_token.env")],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()[0]
    (STATE_DIR / "hf_token.txt").write_text(hf_tok)
    with open(STATE_DIR / "shard_list.json", "w") as fh:
        json.dump(todo, fh)
    (STATE_DIR / "allow_reseen.txt").write_text("1" if allow_reseen else "0")
    subprocess.run(
        ["python3", "-c",
         (f"import sqlite3; c=sqlite3.connect({str(STATE_DIR / 'dedup.sqlite')!r});"
          "c.execute('PRAGMA wal_checkpoint(TRUNCATE);'); c.close()")],
        check=False,
    )
    meta = {"title": "nolra-state", "id": STATE_DATASET, "licenses": [{"name": "CC0-1.0"}]}
    with open(STATE_DIR / "dataset-metadata.json", "w") as fh:
        json.dump(meta, fh)
    kaggle("datasets", "create", "-p", str(STATE_DIR), check=False)
    rv = kaggle("datasets", "version", "-p", str(STATE_DIR), "-m", "repair-id state", check=False)
    if rv.returncode != 0:
        raise RuntimeError(f"dataset version failed: {rv.stderr[-300:]}")
    ver_dir = Path("/tmp/nolra_vercheck")
    for attempt in range(5):
        time.sleep(60)
        for _ in range(30):
            st = kaggle("datasets", "status", STATE_DATASET, check=False).stdout.strip()
            if "ready" in st.lower() or "complete" in st.lower():
                break
            time.sleep(30)
        shutil.rmtree(ver_dir, ignore_errors=True)
        ver_dir.mkdir(parents=True, exist_ok=True)
        dl = kaggle("datasets", "download", "-f", "shard_list.json", STATE_DATASET,
                    "-p", str(ver_dir), check=False)
        served = None
        if dl.returncode == 0:
            with open(ver_dir / "shard_list.json") as fh:
                served = json.load(fh)
        if served == todo:
            print("state dataset verified", flush=True)
            break
        print(f"stale, re-versioning (attempt {attempt + 1})", flush=True)
        kaggle("datasets", "version", "-p", str(STATE_DIR), "-m", "re-version state")
    else:
        raise RuntimeError("could not verify state dataset version")
    kdir = Path("/tmp/nolra_kernel")
    kdir.mkdir(exist_ok=True)
    (kdir / "nolra_builder.py").write_text(KERNEL_SCRIPT)
    kmeta = {
        "id": KERNEL, "title": "nolra-builder", "code_file": "nolra_builder.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": False, "enable_internet": True,
        "dataset_sources": [STATE_DATASET],
        "competition_sources": [], "kernel_sources": [],
    }
    with open(kdir / "kernel-metadata.json", "w") as fh:
        json.dump(kmeta, fh)
    kaggle("kernels", "push", "-p", str(kdir))
    print(f"kernel pushed with {len(todo)} shards", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "collect", "repair-id"])
    ap.add_argument("--max-shards", type=int, default=60)
    ap.add_argument("--repeats", type=int, default=100)
    args = ap.parse_args()
    if args.cmd == "collect":
        collect_once()
        return
    if args.cmd == "repair-id":
        run_repair_id()
        return
    for i in range(args.repeats):
        todo = prepare(args.max_shards)
        if not todo:
            print("PIPELINE_IDLE: no unprocessed raw shards (waiting for downloads)")
            time.sleep(1800)
            continue
        wait_and_collect(todo)
    print("PIPELINE_EXIT")


if __name__ == "__main__":
    main()
