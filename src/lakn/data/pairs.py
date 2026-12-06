"""Language-pair metadata for the 78 stage-2 pairs (results/tables/pair_predictors.csv).

Family and genus come from configs/languages.yaml (Glottolog family; WALS-style genus). same_branch is the
shared genus when the two languages have the same one, else "none"; ja and ko are their own families.
"""
from __future__ import annotations

import csv
from collections import Counter
from itertools import combinations

from .build_templates import REPO, load_languages
from .records import read_records

TABLES_DIR = REPO / "results" / "tables"

SCRIPT_LABEL = {
    "Hans": "han",
    "Latn": "latin",
    "Cyrl": "cyrillic",
    "Deva": "devanagari",
    "Arab": "arabic-nastaliq",
    "Jpan": "han+kana",
    "Kore": "hangul",
}


def all_languages() -> list[dict]:
    return load_languages("stage1") + load_languages("stage2")


def pair_rows(cfgs: list[dict] | None = None) -> list[dict]:
    cfgs = cfgs or all_languages()
    rows = []
    for a, b in combinations(cfgs, 2):
        rows.append({
            "lang_a": a["code"], "lang_b": b["code"],
            "same_family": a["family"] == b["family"],
            "same_branch": a["genus"] if a["genus"] == b["genus"] else "none",
            "same_script": SCRIPT_LABEL[a["script"]] == SCRIPT_LABEL[b["script"]],
            "shares_han": {a["code"], b["code"]} == {"zh", "ja"},
        })
    return rows


def write_pair_predictors(out_dir=TABLES_DIR) -> object:
    rows = pair_rows()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "pair_predictors.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def same_answer_rows(stage: int = 2, fact_ids: set[str] | None = None) -> tuple[list[dict], Counter]:
    langs = [c["code"] for c in all_languages()]
    recs = {l: read_records(l, stage) for l in langs}
    if fact_ids is not None:
        recs = {l: [r for r in rs if r["fact_id"] in fact_ids] for l, rs in recs.items()}
    fact_ids = [r["fact_id"] for r in recs[langs[0]]]
    for l in langs:
        assert [r["fact_id"] for r in recs[l]] == fact_ids, l
    rows, counts = [], Counter()
    for a, b in combinations(langs, 2):
        for fid, ra, rb in zip(fact_ids, recs[a], recs[b]):
            same = ra["answer"] == rb["answer"]
            rows.append({"fact_id": fid, "lang_a": a, "lang_b": b, "same_answer_string": same})
            counts[(a, b, same)] += 1
    return rows, counts


def write_same_answer_pairs(out_dir=TABLES_DIR, stage: int = 2, fact_ids: set[str] | None = None) -> tuple[object, Counter]:
    rows, counts = same_answer_rows(stage, fact_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ("same_answer_pairs.csv" if fact_ids is None else "same_answer_pairs_400.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path, counts


def table1_languages(stage: int = 2, out_dir=TABLES_DIR) -> object:
    import csv as _csv
    from .token_overlap import model_tag
    from .records import read_records
    stats = {}
    for model_id in ("bert-base-multilingual-cased", "ai-forever/mGPT"):
        with open(out_dir / f"token_stats_{model_tag(model_id)}.csv", encoding="utf-8") as f:
            stats[model_tag(model_id)] = {r["lang"]: r for r in _csv.DictReader(f)}
    rows = []
    for c in all_languages():
        recs = read_records(c["code"], stage)
        rows.append({
            "lang": c["code"], "family": c["family"], "branch": c["genus"],
            "script": SCRIPT_LABEL[c["script"]], "n_facts": len(recs),
            "n_queries": sum(len(r["queries"]) for r in recs),
            "mean_tokens_answer_mbert": stats["bert-base-multilingual-cased"][c["code"]]["mean_tokens_answer"],
            "mean_tokens_answer_mgpt": stats["mGPT"][c["code"]]["mean_tokens_answer"],
        })
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "table1_languages.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path
