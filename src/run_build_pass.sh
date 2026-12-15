#!/bin/bash
# One corpus-build pass: filter+tokenize ind, then filter+tokenize eng.
# Resumable: both stages skip shards already logged. Retries stages on transient
# failures (OOM kill of the python child does not abort this script).
set -u
export PATH="$HOME/.local/bin:$PATH"
export POLARS_STREAMING_CHUNK_SIZE=10000
cd /workspace/Nolra

echo "=== PASS START $(date -u +%FT%TZ) ==="

stage() {  # stage <name> <cmd...> — retry up to 3x
  local name="$1"; shift
  for i in 1 2 3; do
    "$@" && return 0
    echo "[stage $name] attempt $i failed, sleeping 300s"; sleep 300
  done
  echo "[stage $name] GIVING UP this pass"
  return 1
}

stage filter-ind  uv run src/build_corpus.py filter   --lang ind_Latn
stage tok-ind     uv run src/build_corpus.py tokenize --lang ind_Latn
stage filter-eng  uv run src/build_corpus.py filter   --lang eng_Latn
stage tok-eng     uv run src/build_corpus.py tokenize --lang eng_Latn

echo "=== PASS DONE $(date -u +%FT%TZ) ==="
