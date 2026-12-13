# Nolra Corpus Build Record

Semua progres ditulis apa adanya: apa yang dikerjain, hasil real, dan masalah yang muncul.

## 2026-12-13 — Setup & reconnaissance

- **Sumber raw ID:** `allenai/c4` TIDAK lagi menyimpan subset `id` (sudah dihapus; hanya `en`). OSCAR-2301 di HF hanya menyimpan file `_meta` (metadata, bukan teks). Solusi: **HPLT/HPLT2.0_cleaned** — punya `ind_Latn_1..4` (4 dir × 140 shard parquet ~270MB) + `jav_Latn`, `bjn_Latn`, `min_Latn`, `sun_Latn` bonus.
- **Tes shard pertama** (`ind_Latn_1/train-00000-of-00140.parquet`, 195MB): 85.088 dokumen, 52.073.890 kata ≈ **73 juta token raw** per shard. → 560 shard ≈ **±40B token raw ID**.
- Sampel teks menunjukkan banyak spam judi online → tahap filter wajib.
- Repo HF dibuat: `openfloop/nolra-raw`, `openfloop/nolra-corpus`.
- Tooling: `uv 0.13.15`, `hf` CLI (auth openfloop), pyarrow via `uv run`.
- Struktur repo GitHub init & push (`src/`, `corpus/`, `configs/`, `work/`).
- **Kendala disk:** server cuma 43GB free → pipeline harus batch (download → upload → hapus lokal).

## Progres

- [x] Recon sumber data
- [x] Repo HF dibuat
- [x] `src/download_corpus.py` (downloader → mirror ke nolra-raw)
- [ ] Download batch pertama + verifikasi end-to-end
- [ ] Filter (polars streaming)
- [ ] Decontam
- [ ] Tokenizer training + tokenisasi
- [ ] Shard final → openfloop/nolra-corpus
- [ ] Manifest + statistik final
- [ ] CI/CD
- [ ] Laporan PDF
