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

## 2026-12-13 — Filter pipeline & tokenizer (sesi 2, autopilot)

- **`src/filter_corpus.py`** selesai & diuji: gate bahasa (`lang.list.get(0) == target`, `prob > 0.85`), regex spam (slot/judi/togel/casino/porn/gacor/bandar/...), min 40 kata, alpha ratio ≥ 0.7, **dedup exact global** via sqlite (hash blake2b 64-bit, `INSERT OR IGNORE`), dan mekanisme **decontam** (hash dokumen eval diregistrasi ke DB dedup → dok eval + duplikat exact-nya tidak pernah masuk training).
- Hasil tes di 2 shard ID asli: 85k→72,4k docs (shard 0, 21,5s) dan 76,8k docs/53,3 juta kata (shard 16, 39,2s). Spam judi benar-benar terbuang.
- **Tests: 7 pytest hijau** (spam, bahasa, pendek, dup exact, decontam-eval, tokenize roundtrip, dtype). **Ruff bersih.** Semua bug awal ditemukan lewat test: dtype Null saat output kosong, dup dalam batch sama, overflow int64 sqlite, `lang` ternyata list.
- **CI/CD**: `.github/workflows/ci.yml` — `uv sync` → `ruff check` → `pytest` di setiap push/PR.
- **Bug runner download ditemukan**: `run_download.sh` lama pakai `corpus_stage` sebagai tmp dan cleanup-nya menghapus log-nya sendiri. Diperbaiki: tmp per-worker di `/tmp/nolra_dl_<worker>`, 3 worker paralel (id1, id2, en), resume tetap lewat manifest `raw_download_log.jsonl`.
- `hf` CLI sempat logout → re-login openfloop sukses. Fallback download langsung via `curl resolve/main`.
- Commit `59b9f0e` di-push ke GitHub.

## Progres

- [x] Recon sumber data
- [x] Repo HF dibuat
- [x] `src/download_corpus.py` (downloader → mirror ke nolra-raw)
- [x] Filter + dedup + decontam mechanism + tests hijau
- [x] CI/CD (GitHub Actions: ruff + pytest)
- [ ] Download batch verifikasi (3 worker paralel jalan, 29+ shard done)
- [ ] Tokenizer training + tokenisasi
- [ ] Shard final → openfloop/nolra-corpus
- [ ] Manifest + statistik final
- [ ] Laporan PDF
