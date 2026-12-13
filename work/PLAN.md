# Nolra Corpus Roadmap

Tujuan tahap corpus: **50B raw token pool (ID dominan + EN + code) → filter → decontam → tokenize → corpus bersih ter-shard di HF.**

## Sumber data (terverifikasi 2026-12-13)

| Sumber | Bahasa | Estimasi raw | Status |
|---|---|---|---|
| HPLT/HPLT2.0_cleaned ind_Latn_1..4 | ID | ±40B token (560 shard parquet ~270MB) | utama ID |
| wikimedia/wikipedia 20231101.id | ID | ±0.7B token | pelengkap |
| HPLT/HPLT2.0_cleaned eng_Latn_* | EN | diambil sebagian (target ~25-30% pool) | planned |
| Code (The Stack v2 slice) | CODE | ~1-2B token | planned |

Catatan: `allenai/c4` tidak lagi menyimpan subset non-EN; OSCAR-2301 di HF hanya `_meta`.

## Tahap

1. **[download]** `src/download_corpus.py` — download shard per batch (RAM/disk dibatasi 43GB), langsung push ke `openfloop/nolra-raw`, hapus lokal, catat manifest.
2. **[filter]** `src/filter_corpus.py` (polars, streaming) — buang spam/low-quality: duplikat persis (hash), dokumen pendek, ratio karakter aneh, kata slot/gambling patterns, lang prob rendah.
3. **[decontam]** buang dokumen yang overlap dengan eval set (n-gram 13) — eval set disimpan terpisah & tidak ikut training.
4. **[tokenize]** BPE tokenizer dilatih dari sample corpus bersih (`src/train_tokenizer.py`), lalu tokenize semua → shard `.npy`/jsonl ter-tokenize ke `openfloop/nolra-corpus`.
5. **[manifest]** statistik per tahap → `corpus/manifests/*.json` di GitHub; record lengkap → `work/record.md`.
6. **[CI]** GitHub Actions: lint + test pipeline tiap push.

## Target

- Raw pool: ±50B token (ID ~60%, EN ~30%, code ~10% di level sampling nanti)
- Corpus bersih: tokenized shards siap training (target realistis pasca-filter & dedup: ~15-25B token)
