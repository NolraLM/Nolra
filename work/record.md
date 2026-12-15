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

## 2026-12-14 — Kaggle tokenizer + batch upload

- **Masalah 1: HF commit rate limit** (128 commit/jam) kepentok karena upload per-shard → downloader & build filter dirombak jadi **batch upload** (1 commit per 16–24 shard, folder upload). Semua worker dihentikan sementara sampai limit reset.
- **Masalah 2: tokenizer OOM** di server (`oom_kill: 4`, cgroup RAM limit 5,9GB) → pindah latihan tokenizer ke **Kaggle CPU** (RAM 30GB) sesuai arahan user.
- Kaggle API jalan via `KAGGLE_API_TOKEN` (`~/.kaggle/access_token`, user openfloop). CLI `kaggle 2.2.5` via `uv tool install kaggle --with six`.
- Kernel pertama gagal: **internet di Kaggle kernel tidak aktif** (perlu verifikasi HP) → solusi tanpa internet: 4 shard bersih (~550MB) di-upload sebagai dataset privat Kaggle `openfloop/nolra-sample-clean`, kernel baca dari `/kaggle/input`.
- Kernel v2 (`nolra-tokenizer`, script) di-push dan berjalan. Output `nolra_bpe.json` akan di-download lewat `kaggle kernels output`.
- **Tokenizer BPE 32k BERHASIL dilatih di Kaggle** (4 shard bersih, ~120k docs) → `nolra_bpe.json` (2,2MB), vocab 32768, tokenisasi Indonesia sehat (contoh: `' bre'`, `' bahasa '`, `'Indonesia '` jadi satu token). Di-upload ke `openfloop/nolra-corpus/tokenizer/`.
- **Eval set + decontam**: `src/make_eval.py` — 3.000 dokumen di-sample jadi eval set (`eval/eval_ind.parquet` di nolra-corpus), 3.000 hash didaftarkan ke dedup DB + `corpus/manifests/eval_hashes.json`; tahap tokenize otomatis skip dokumen yang hash-nya ada di eval set.
- **Akar OOM ditemukan**: worker download lama menyimpan shard di `/tmp` (tmpfs = makan RAM 3,4GB!) → dipindah ke disk (`corpus_stage/dl_<worker>`). Filter build sekarang stabil (RSS ~850MB/shard).
- **Temuan dedup nyata**: ada shard HPLT yang isinya duplikat penuh antar-dir (mis. `ind_Latn_1/train-00007` → 76.618 dup) — dedup global sqlite berhasil menangkapnya.
- Temuan ukuran baru: `ind_Latn_2` = 283 shard, `eng_Latn_1` = 356 shard (bukan 140 semua dir) → pool raw lebih besar dari estimasi awal.
- **BUG FATAL + RESET (penting buat dipelajari)**: upload clean awal pakai basename saja (`clean/train-00024.parquet`) → file `ind_Latn_1` dan `ind_Latn_2` SALING NIMPA karena nama sama; plus filter dobel (dua proses jalan bareng) bikin file kosong ter-upload. Fix: path upload sekarang `clean/<dir>/<file>`, shard `kept=0` (duplikat asli) tidak di-upload, dan proses filter dilarang jalan paralel. `clean/` di HF di-reset total, dedup DB di-reset, hash eval di-register ulang, filter diulang dari nol dengan DB bersih — hasil jauh lebih konsisten (kept 72–76k/shard).

- Run ketiga filter (DB bersih, 91 unique keys): sukses penuh — 91 shard bersih = **7.753.493 docs / 4.419.136.070 kata**, layout `clean/<dir>/<file>` benar, zero data loss.
- **Tokenize ID tahap 1 KELAR: 6.317.093.780 token** (±50 jt token/shard ≈ 1,43 token/kata) → 99 file `.npy` uint32 à 64 jt token, di-upload ke `openfloop/nolra-corpus/tokens/` dengan batch folder.
- Bug yang ditembak di jalur tokenize: (1) `hf_download` selalu download dari repo RAW → file clean 404 (fix: pilih repo berdasarkan prefix path); (2) download parquet kepotong lolos cek ukuran (fix: validasi baca parquet); (3) encode full-shard OOM (fix: chunk 10k docs); (4) path tokenize dobel `.parquet.parquet`.
- Repair 10 shard yang output-nya hilang karena crash (41–46 `ind_Latn_1`, 39–42 `ind_Latn_2`) — di-filter ulang dengan DB sementara, di-upload ulang, stats dicatat.
- Ekstrapolasi pool: 91 raw shard → 6,3B token; target 50B raw ≈ ±720 shard. Pool ID penuh (ind_1..4 ≈ 700+ shard) + EN (8 dir × 300+) akan melebihi target.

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

## 2026-12-15 — Kaggle pipeline switchover
- Kernel tes internet akun `aryaseptiananggara` → **INTERNET OK** (akses HF langsung).
- Stop loop build server (dedup DB hanya boleh 1 writer).
- `src/kaggle_pipeline.py` baru: siklus prepare (upload `aryaseptiananggara/nolra-state`: dedup.sqlite 150MB + tokenizer + eval_hashes + shard_list 60 shard) → push kernel `nolra-builder` (filter+tokenize 60 shard raw, internet on) → poll tiap 15m → collect (upload .npy ke nolra-corpus/tokens, log build_log, sync dedup DB balik, version state dataset). Loop repeat 50×.
- Fixes: path dedup_hashes.sqlite, race dataset processing (wait status "ready"), status check fix.
- Kernel v1 builder: RUNNING (60 shard ind_Latn). Ruff+pytest hijau, commit & push.
