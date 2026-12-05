# OWNER: 1 (Data)
"""Acceptable answers per record: every gold object of the record's (subject, relation) in the dataset,
labelled in the record's language, `answer` first. Shared by stage 1 and stage 2.

Gold set of a fact: its own object, every other object the dataset holds for the same (subject, relation),
and for Wikidata facts all truthy values. An object without a usable label in a language is left out there.
"""
from __future__ import annotations

import re
from collections import defaultdict

from . import wikidata_facts as wf
from .build_templates import MLAMA_DIR, load_mlama_facts
from .fill_queries import to_simplified

QID = re.compile(r"Q\d+")


def gold_objects(facts: list[dict]) -> dict[str, list[str]]:
    same = defaultdict(list)
    for f in facts:
        same[(f["sub_uri"], f["relation"])].append(f["obj_uri"])
    gold = {}
    for f in facts:
        extra = same[(f["sub_uri"], f["relation"])] + [q for q in f["all_objects"] if QID.fullmatch(q)]
        gold[f["fact_id"]] = list(dict.fromkeys([f["obj_uri"], *extra]))
    return gold


def label_index(facts: list[dict], gold: dict[str, list[str]], langs: list[str],
                wd: wf.WikidataClient) -> dict[str, dict[str, str]]:
    idx: dict[str, dict[str, str]] = defaultdict(dict)
    for lang in langs:
        for path in sorted((MLAMA_DIR / lang).glob("P*.jsonl")):
            for d in load_mlama_facts(lang, path.stem).values():
                idx[d["sub_uri"]].setdefault(lang, d["sub_label"])
                idx[d["obj_uri"]].setdefault(lang, d["obj_label"])
    for f in facts:
        for uri, labels in ((f["sub_uri"], f["sub_labels"]), (f["obj_uri"], f["obj_labels"])):
            for lang, v in labels.items():
                if v:
                    idx[uri].setdefault(lang, v)
    missing = sorted({q for g in gold.values() for q in g
                      if any(l not in idx.get(q, {}) for l in langs)})
    for q, labels in wf.fetch_labels(wd, missing).items():
        for lang, v in labels.items():
            idx[q].setdefault(lang, v)
    return idx


def answers_for(fact: dict, lang: str, gold: dict[str, list[str]], idx: dict[str, dict[str, str]]) -> list[str]:
    sub = fact["sub_labels"][lang]
    labels = [fact["obj_labels"][lang]]
    for q in gold[fact["fact_id"]][1:]:
        lab = idx.get(q, {}).get(lang)
        if lab and not wf.bad_label(lab) and not wf.object_inside_subject(sub, lab, lang):
            labels.append(lab)
    if lang == "zh":
        labels = [to_simplified(x) for x in labels]
    return list(dict.fromkeys(labels))


def attach_answers(records: dict[str, list[dict]], facts: list[dict], langs: list[str],
                   wd: wf.WikidataClient) -> dict[str, list[dict]]:
    """Insert `answers` right after `answer` in every record. `facts` must cover every record's fact_id."""
    gold = gold_objects(facts)
    idx = label_index(facts, gold, langs, wd)
    by_id = {f["fact_id"]: f for f in facts}
    out = {}
    for lang in langs:
        out[lang] = []
        for r in records[lang]:
            ans = answers_for(by_id[r["fact_id"]], lang, gold, idx)
            out[lang].append({**{k: r[k] for k in ("fact_id", "relation", "lang", "subject", "answer")},
                              "answers": ans,
                              **{k: v for k, v in r.items() if k not in ("fact_id", "relation", "lang", "subject", "answer")}})
    return out
