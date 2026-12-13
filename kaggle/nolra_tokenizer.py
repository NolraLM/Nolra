# Nolra tokenizer training on Kaggle CPU (30GB RAM)
# Reads cleaned corpus shards from Kaggle dataset openfloop/nolra-sample-clean,
# trains BPE 32k, saves tokenizer.json as kernel output. No internet needed.
import os

import polars as pl
from tokenizers import Tokenizer, models, trainers

IN = "/kaggle/input/nolra-sample-clean"
files = [f"{IN}/{f}" for f in os.listdir(IN) if f.endswith(".parquet")]
print("input shards:", files)

docs = []
PER_SHARD = 30_000
for p in sorted(files):
    df = pl.scan_parquet(p).select("text").collect()
    k = max(1, df.height // PER_SHARD)
    docs.extend(t[:5_000] for t in df["text"][::k].to_list()[:PER_SHARD])
print(f"total sampled docs: {len(docs)}", flush=True)

tok = Tokenizer(models.BPE())
tok.train_from_iterator(
    docs,
    trainers.BpeTrainer(
        vocab_size=32768,
        special_tokens=["<unk>", "<s>", "</s>", "<pad>"],
        min_frequency=2,
    ),
)
tok.save("/kaggle/working/nolra_bpe.json")
print("vocab:", tok.get_vocab_size())
enc = tok.encode("Halo bre, gua lagi latih model bahasa Indonesia bernama Nolra.")
print(enc.tokens[:25])
print("done")
