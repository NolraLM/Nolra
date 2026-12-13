import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tokenizers import Tokenizer


@pytest.fixture(scope="module")
def tiny_tokenizer(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tok")
    from tokenizers import models, trainers

    tok = Tokenizer(models.BPE())
    texts = ["indonesia negara kepulauan besar dunia " * 20, "belajar machine learning " * 20]
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=500, special_tokens=["<unk>", "<s>", "</s>", "<pad>"]))
    p = tmp / "tok.json"
    tok.save(str(p))
    return str(p)


def test_tokenize_roundtrip(tmp_path, tiny_tokenizer):
    GOOD = "negara indonesia memiliki banyak pulau besar di dunia " * 10
    df = pl.DataFrame({"text": [GOOD, GOOD]})
    p = tmp_path / "clean.parquet"
    df.write_parquet(p)

    tok = Tokenizer.from_file(tiny_tokenizer)
    eot = tok.get_vocab()["</s>"]
    encs = tok.encode_batch_fast(df["text"].to_list())
    ids = []
    for e in encs:
        ids.extend(e.ids)
        ids.append(eot)
    arr = np.array(ids, dtype=np.uint32)
    out = tmp_path / "tokens.npy"
    arr.tofile(out)

    loaded = np.fromfile(out, dtype=np.uint32)
    assert len(loaded) == len(arr)
    assert (loaded == arr).all()
    # decode back: no EOT in decoded text stream
    decoded = tok.decode(loaded[: len(loaded) - 1].tolist(), skip_special_tokens=True)
    assert "indonesia" in decoded


def test_dtype_uint32():
    arr = np.array([0, 1, 2 ** 32 - 1], dtype=np.uint32)
    assert arr.dtype == np.uint32
