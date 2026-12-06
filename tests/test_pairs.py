import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lakn.data.pairs import pair_rows  # noqa: E402

ROWS = pair_rows()


def test_78_pairs_unique():
    keys = {(r["lang_a"], r["lang_b"]) for r in ROWS}
    assert len(ROWS) == 78 and len(keys) == 78


def test_family_branch_script_counts():
    assert sum(r["same_family"] for r in ROWS) == 21 + 3
    assert sorted(r["same_branch"] for r in ROWS if r["same_branch"] != "none") == ["Finnic", "Germanic", "Indic", "Romance"]
    assert sum(r["same_script"] for r in ROWS) == 21


def test_shares_han_only_zh_ja():
    shared = [(r["lang_a"], r["lang_b"]) for r in ROWS if r["shares_han"]]
    assert shared == [("zh", "ja")]


def test_written_file_matches():
    with open(Path(__file__).resolve().parents[1] / "results/tables/pair_predictors.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 78


def test_same_answer_table_size_and_counts():
    from collections import Counter
    from lakn.data.pairs import same_answer_rows
    rows, counts = same_answer_rows(2)
    assert len(rows) == 78 * 1201
    per_pair = Counter()
    for (a, b, _same), n in counts.items():
        per_pair[(a, b)] += n
    assert set(per_pair.values()) == {1201}


def test_table1_languages_rows():
    with open(Path(__file__).resolve().parents[1] / "results/tables/table1_languages.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 13
    assert {r["n_facts"] for r in rows} == {"1201"}
    assert {r["n_queries"] for r in rows} == {"4175"}


def test_selection_400_tables():
    import json
    root = Path(__file__).resolve().parents[1]
    sel = set(json.loads((root / "results/selection/facts_400.json").read_text(encoding="utf-8"))["fact_ids"])
    assert len(sel) == 400
    with open(root / "results/tables/same_answer_pairs_400.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 78 * 400
    assert {r["fact_id"] for r in rows} == sel
    for model in ("bert-base-multilingual-cased", "mGPT"):
        with open(root / f"results/tables/token_overlap_{model}_400.csv", encoding="utf-8") as f:
            assert len(list(csv.DictReader(f))) == 78 * 6
