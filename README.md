# Nolra

AI chat Indonesia buat sehari-hari — ngobrol, tugas ringan, jawab pertanyaan.

- **GitHub = dapur + resep** (kode, config, manifest). **HuggingFace = gudang + etalase** (corpus, bobot model).
- Target: corpus 50B raw token (ID dominan + EN + code), model 500M / 1B / 1.5B, versi base → 1.0 → 1.5.
- Pipeline corpus: raw download → filter → decontam dari eval → tokenize → shard bersih.

Data: hf datasets `openfloop/nolra-raw` (raw) & `openfloop/nolra-corpus` (bersih ter-tokenize). Repo ini cuma nyimpen manifest & statistik, bukan datanya.
