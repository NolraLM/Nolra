#!/bin/bash
# Parallel-safe raw download: each worker handles its own dir list.
# Usage: bash src/run_download.sh <worker: id1|id2|en>
set -u
export PATH="$HOME/.local/bin:$PATH"
export HF_TOKEN=$(grep -oE 'hf_[A-Za-z0-9]+' ~/.secrets/hf_token.env | head -1)
cd /workspace/Nolra
W="$1"
case "$W" in
  id1) DIRS="ind_Latn_1" ;;
  id2) DIRS="ind_Latn_2 ind_Latn_3 ind_Latn_4" ;;
  en)  DIRS="eng_Latn_1 eng_Latn_2 eng_Latn_3 eng_Latn_4 eng_Latn_5 eng_Latn_6 eng_Latn_7 eng_Latn_8" ;;
  *) echo "worker must be id1|id2|en"; exit 1 ;;
esac
for d in $DIRS; do
  python3 src/download_corpus.py "$d" 0 140 /workspace/Nolra/corpus_stage/dl_$W
done
echo "WORKER_${W}_COMPLETE"
