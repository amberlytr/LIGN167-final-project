"""Tokenizer-only statistics for the stage-2 dataset (no model weights, no torch).

Per language: mean tokens per answer, subject and query; share of single-token answers.
Per language pair: per-fact Jaccard of token-id sets, averaged over facts, for answers, subjects and
full queries. The `_differ` rows only use facts where the two strings differ, since Latin-script
languages often share the English string.

Full query = all queries of a fact, with [Y] replaced by the answer (a complete sentence).
Both languages in a pair are tokenized by the same tokenizer, so a shared id is a shared subword.
"""
from __future__ import annotations

import csv
import itertools
from statistics import mean

from .build_templates import REPO
from .records import languages, read_records

TABLES_DIR = REPO / "results" / "tables"
MODELS = ["bert-base-multilingual-cased", "ai-forever/mGPT"]
FIELDS = ["answer", "subject", "query"]


def model_tag(model_id: str) -> str:
    return model_id.split("/")[-1]


def load_tokenizer(model_id: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id)


def _ids(tok, texts: list[str]) -> list[list[int]]:
    return tok(texts, add_special_tokens=False)["input_ids"]


def language_view(tok, recs: list[dict]) -> dict:
    answers = [r["answer"] for r in recs]
    subjects = [r["subject"] for r in recs]
    queries = [[q.replace("[Y]", r["answer"]) for q in r["queries"]] for r in recs]
    flat_q = [q for qs in queries for q in qs]
    q_strings = [tuple(qs) for qs in queries]
    q_ids = [set(i for ids in _ids(tok, qs) for i in ids) for qs in queries]
    a_ids = _ids(tok, answers)
    s_ids = _ids(tok, subjects)
    flat_q_ids = _ids(tok, flat_q)
    return {
        "n_facts": len(recs),
        "n_queries": len(flat_q),
        "tok_answer": mean(len(x) for x in a_ids),
        "tok_subject": mean(len(x) for x in s_ids),
        "tok_query": mean(len(x) for x in flat_q_ids),
        "single_answer": mean(1 if len(x) == 1 else 0 for x in a_ids),
        "sets": {"answer": [set(x) for x in a_ids], "subject": [set(x) for x in s_ids], "query": q_ids},
        "strings": {"answer": answers, "subject": subjects, "query": q_strings},
    }


def jaccard(a: set, b: set):
    u = a | b
    return len(a & b) / len(u) if u else None


def pair_rows(A: dict, B: dict, la: str, lb: str) -> list[dict]:
    rows = []
    for field in FIELDS:
        all_vals, diff_vals = [], []
        for i in range(A["n_facts"]):
            j = jaccard(A["sets"][field][i], B["sets"][field][i])
            if j is None:
                continue
            all_vals.append(j)
            if A["strings"][field][i] != B["strings"][field][i]:
                diff_vals.append(j)
        rows.append({"lang_a": la, "lang_b": lb, "field": field,
                     "jaccard": round(mean(all_vals), 4) if all_vals else "", "n_facts": len(all_vals)})
        rows.append({"lang_a": la, "lang_b": lb, "field": f"{field}_differ",
                     "jaccard": round(mean(diff_vals), 4) if diff_vals else "", "n_facts": len(diff_vals)})
    return rows


def run(model_id: str, stage: int = 2, langs: list[str] | None = None, fact_ids: set[str] | None = None) -> tuple[list[dict], list[dict]]:
    tok = load_tokenizer(model_id)
    langs = langs or languages(stage)
    views = {}
    fact_order = None
    for l in langs:
        recs = read_records(l, stage)
        if fact_ids is not None:
            recs = [r for r in recs if r["fact_id"] in fact_ids]
        ids = [r["fact_id"] for r in recs]
        if fact_order is None:
            fact_order = ids
        elif ids != fact_order:
            raise ValueError(f"{l}: fact order differs from the other languages")
        views[l] = language_view(tok, recs)
    stats = [{"lang": l, "n_facts": v["n_facts"], "n_queries": v["n_queries"],
              "mean_tokens_answer": round(v["tok_answer"], 3), "mean_tokens_subject": round(v["tok_subject"], 3),
              "mean_tokens_query": round(v["tok_query"], 3), "share_single_token_answer": round(v["single_answer"], 4)}
             for l, v in views.items()]
    overlap = []
    for la, lb in itertools.combinations(langs, 2):
        overlap += pair_rows(views[la], views[lb], la, lb)
    return stats, overlap


def write(model_id: str, stage: int = 2, out_dir=TABLES_DIR) -> tuple:
    stats, overlap = run(model_id, stage)
    tag = model_tag(model_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, rows in ((f"token_stats_{tag}.csv", stats), (f"token_overlap_{tag}.csv", overlap)):
        path = out_dir / name
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        paths.append(path)
    return tuple(paths)


def write_400(model_id: str, fact_ids: set[str], stage: int = 2, out_dir=TABLES_DIR) -> object:
    _, overlap = run(model_id, stage, fact_ids=fact_ids)
    path = out_dir / f"token_overlap_{model_tag(model_id)}_400.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(overlap[0].keys()))
        w.writeheader()
        w.writerows(overlap)
    return path
