import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.filter_corpus as fc


@pytest.fixture()
def tmp_db(tmp_path, monkeypatch):
    db = tmp_path / "dedup.sqlite"
    monkeypatch.setattr(fc, "DEDUP_DB", str(db))
    return db


def write_shard(path, rows):
    df = pl.DataFrame(rows)
    df.write_parquet(path)
    return path


def hplt_row(text, lang="ind_Latn", prob=0.99):
    return {"lang": [lang], "prob": [prob], "text": text}


GOOD = "Ini adalah contoh dokumen yang cukup panjang untuk lulus filter karena memiliki banyak kata di dalamnya. " * 6


def test_spam_dropped(tmp_path, tmp_db):
    p = write_shard(
        tmp_path / "in.parquet",
        [hplt_row(GOOD), hplt_row(GOOD + " daftar situs slot gacor hari ini")],
    )
    stats = fc.clean_shard(str(p), str(tmp_path / "out.parquet"), "ind_Latn")
    assert stats["kept_docs"] >= 1
    out = pl.read_parquet(tmp_path / "out.parquet")
    assert not any("slot" in t for t in out["text"])


def test_wrong_lang_dropped(tmp_path, tmp_db):
    p = write_shard(tmp_path / "in.parquet", [hplt_row(GOOD, lang="eng_Latn")])
    stats = fc.clean_shard(str(p), str(tmp_path / "out.parquet"), "ind_Latn")
    assert stats["kept_docs"] == 0


def test_short_doc_dropped(tmp_path, tmp_db):
    p = write_shard(tmp_path / "in.parquet", [hplt_row("terlalu pendek")])
    stats = fc.clean_shard(str(p), str(tmp_path / "out.parquet"), "ind_Latn")
    assert stats["kept_docs"] == 0


def test_exact_duplicate_dropped(tmp_path, tmp_db):
    p = write_shard(tmp_path / "in.parquet", [hplt_row(GOOD), hplt_row(GOOD)])
    stats = fc.clean_shard(str(p), str(tmp_path / "out.parquet"), "ind_Latn")
    assert stats["kept_docs"] == 1
    assert stats["dropped_dup"] == 1


def test_eval_docs_never_enter_training(tmp_path, tmp_db):
    """Decontam: a registered eval hash is excluded from the cleaned output."""
    import hashlib

    h = int.from_bytes(
        hashlib.blake2b(GOOD.encode(), digest_size=8).digest(), "big", signed=True
    )
    fc.register_eval_hashes([h])
    p = write_shard(tmp_path / "in.parquet", [hplt_row(GOOD)])
    stats = fc.clean_shard(str(p), str(tmp_path / "out.parquet"), "ind_Latn")
    assert stats["kept_docs"] == 0
