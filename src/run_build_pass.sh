#!/bin/bash
# One corpus-build pass: filter+tokenize ind, then filter+tokenize eng.
# Resumable: both stages skip shards already logged. Safe to run repeatedly.
set -u
export PATH="$HOME/.local/bin:$PATH"
cd /workspace/Nolra

echo "=== PASS START $(date -u +%FT%TZ) ==="

echo "--- filter ind_Latn ---"
uv run src/build_corpus.py filter --lang ind_Latn || echo "filter ind failed"
echo "--- tokenize ind_Latn ---"
uv run src/build_corpus.py tokenize --lang ind_Latn || echo "tokenize ind failed"

echo "--- filter eng_Latn ---"
uv run src/build_corpus.py filter --lang eng_Latn || echo "filter eng failed"
echo "--- tokenize eng_Latn ---"
uv run src/build_corpus.py tokenize --lang eng_Latn || echo "tokenize eng failed"

echo "=== PASS DONE $(date -u +%FT%TZ) ==="
