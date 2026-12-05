import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lakn.data.records import languages, read_records  # noqa: E402

STAGE2_LANGS = ["zh", "en", "fr", "fi", "hu", "ja", "ko", "de", "es", "hi", "ru", "et", "ur"]


def test_every_stage2_language_has_1201_records_in_the_same_order():
    ref = [r["fact_id"] for r in read_records("en", stage=2)]
    assert len(ref) == 1201
    for lang in STAGE2_LANGS:
        recs = read_records(lang, stage=2)
        assert [r["fact_id"] for r in recs] == ref, lang


def test_record_fields():
    r = read_records("de", stage=2)[0]
    assert set(r) >= {"fact_id", "relation", "lang", "subject", "answer", "answers", "queries", "source"}
    assert r["answers"][0] == r["answer"]
    assert all("[Y]" in q for q in r["queries"])


def test_stage1_languages():
    assert languages(1) == ["zh", "en", "fr", "fi", "hu", "ja", "ko"]
    assert len(read_records("zh", stage=1)) == 7849


def test_unknown_lang_or_stage_raises():
    with pytest.raises(ValueError):
        read_records("xx", stage=2)
    with pytest.raises(ValueError):
        read_records("en", stage=3)
    with pytest.raises(ValueError):
        read_records("de", stage=1)


def test_missing_file_raises(tmp_path, monkeypatch):
    from lakn.data import records
    monkeypatch.setitem(records.STAGE_DIRS, 2, tmp_path)
    with pytest.raises(FileNotFoundError):
        records.read_records("de", stage=2)
