"""Language-pair metadata for the 78 stage-2 pairs (results/tables/pair_predictors.csv).

Family and genus come from configs/languages.yaml (Glottolog family; WALS-style genus). same_branch is the
shared genus when the two languages have the same one, else "none"; ja and ko are their own families.
"""
from __future__ import annotations

import csv
from itertools import combinations

from .build_templates import REPO, load_languages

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
