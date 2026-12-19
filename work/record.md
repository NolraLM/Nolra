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

## 2026-12-16 — pipeline status check
- Kernel v5 RUNNING (~5 jam): memproses list 60 shard versi lama (48 eng + ind_Latn_2 dst), upload .npy ke HF berlangsung.
- MASALAH DITEMUKAN: banyak .npy hasil kernel di tokens/ = 0 byte (eng 00000-00046, ind_Latn_2 43-44). Filter chain direproduksi lokal di shard eng asli → 98.152 docs lolos, 2000/2000 lolos word/alpha. Jadi filter OK lokal; penyebab di kernel belum pasti (menunggu log + results.json setelah COMPLETE). Kandidat: df.height=0 di Kaggle atau encode gagal.
- 1 file sehat: eng_Latn_1_train-00047 286MB. Token ID lama 99 file 25.27GB aman.
- Raw download: 402 shard. Disk 43%.
- TODO: (1) tunggu kernel COMPLETE → baca results.json utk diagnosis; (2) hapus .npy 0-byte dari HF; (3) fix + rerun shards yang gagal.

## 2026-12-16 — cleanup & status
- Mystery 0-byte npy: HF tree API menampilkan size 0 untuk file yang sedang di-upload (commit in-flight) + file kosong asli dari shard yang diproses ulang (dedup menolak semua, n_tokens=0).
- Ditemukan 2 pipeline loop jalan paralel (sisa run lama) → shard dobel diproses, tapi dedup DB mencegah data dobel. Sekarang 1 loop.
- build_log 606 entri (312 unik). Di-tokenize unik: ID 216 + EN 96 shard.
- Cleanup: 191 npy 0-byte dihapus dari nolra-corpus/tokens → sisa 129 file sehat 32.2GB (~8B token).
- Kernel run terakhir COMPLETE; loop lanjut ke shard belum diproses.

## 2026-12-16 — RAW POOL SELESAI + komposisi cap
- RAW POOL 100% termirror: 1.680 shard unik (12 dir × 140; ind_Latn_1..4 + eng_Latn_1..8) di openfloop/nolra-raw. Estimasi lama ~1.700 meleset.
- Bug terakhir download worker: "WORKER_$W_COMPLETE" unbound var → patch + push; worker resmi COMPLETE semua.
- Keputusan komposisi (user delegasi): ID full 560 shard (~39B tok), EN capped 215 shard (~14B tok ≈ 28%), bahasa daerah bonus nanti. EN_MAX_TOKENIZED_SHARDS=215 di kaggle_pipeline.py (skip eng di shard_list kalau cap tercapai).
- Tokenize unik: 536+ (ID 440 / EN 96) → ~9B token. Sisa ID ~120 shard, EN ~119 shard (sampai cap).
- Pipeline loop di-restart dengan cap aktif.

## 2026-12-19 — kernel 11 jam (terobos limit sesi)
- User request: manfaatin sesi CPU Kaggle 12 jam, bukan 45 menit per run.
- Rombak KERNEL_SCRIPT: DEADLINE 11 jam per run, upload token INCREMENTAL tiap 8 shard (commit "tokens from kaggle run") + checkpoint dedup.sqlite ke _state/dedup.sqlite tiap batch + hasil.json ditulis incremental. Output kaggle jadi kecil → tidak lagi kena limit 20GB.
- Server: pick_shards jadi TIME-BASED (5.5 min/shard EN, 2.0 min/shard ID, budget 660 min ≈ 11h); MAX_MINUTES 13 jam.
- Commit pushed. Loop lama di-kill setelah banyak run 16-shard (semua terlog); chain background baru: tunggu kernel lama COMPLETE → collect → mulai loop 11 jam.
