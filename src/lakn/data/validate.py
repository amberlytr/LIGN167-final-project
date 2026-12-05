# OWNER: 1 (Data)
"""Sanity checks on the built dataset, the Table-I-style summary, and the human review sample."""
from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .build_templates import REPO, RELATIONS, load_templates

REVIEW_DIR = REPO / "data" / "review"

# Cao et al. 2024, Table I: (#facts, #queries, #rel, avg.len)
PAPER_TABLE1 = {
    "zh": (7849, 23553, 8, 11.2), "en": (7849, 31669, 8, 6.3), "fr": (7849, 26440, 8, 6.8),
    "fi": (7849, 22782, 8, 5.0), "hu": (7849, 20432, 8, 4.5), "ja": (7849, 23129, 8, 19.4),
    "ko": (7849, 23736, 8, 17.4),
}


def query_length(query: str, answer: str, unit: str) -> int:
    """Length of the complete sentence ([Y] filled with the answer).
    word: whitespace tokens; char: non-space characters (zh/ja/ko)."""
    s = query.replace("[Y]", answer)
    if unit == "char":
        return len(re.sub(r"\s", "", s))
    return len(s.split())


def check(records_by_lang: dict[str, list[dict]]) -> list[str]:
    """Return a list of problems (empty = all checks pass)."""
    problems = []
    ids = {l: {r["fact_id"] for r in recs} for l, recs in records_by_lang.items()}
    base = next(iter(ids.values()))
    for l, s in ids.items():
        if s != base:
            problems.append(f"{l}: fact_id set differs from other languages ({len(s ^ base)} ids)")
    for l, recs in records_by_lang.items():
        n_dup = len(recs) - len({r["fact_id"] for r in recs})
        if n_dup:
            problems.append(f"{l}: {n_dup} duplicate fact_ids")
        srcs = [r.get("source") for r in recs]
        if any(s not in ("mlama", "wikidata") for s in srcs):
            problems.append(f"{l}: records with missing/unknown source")
        if "wikidata" in srcs and "mlama" in srcs[srcs.index("wikidata"):]:
            problems.append(f"{l}: mLAMA facts are not all listed before the Wikidata facts")
        for r in recs:
            if r.get("source") == "wikidata" and not r["fact_id"].startswith(f"wd-{r['relation']}-Q"):
                problems.append(f"{l} {r['fact_id']}: bad Wikidata fact_id")
            if not r["queries"]:
                problems.append(f"{l} {r['fact_id']}: no queries")
            if len(set(r["queries"])) != len(r["queries"]):
                problems.append(f"{l} {r['fact_id']}: duplicate queries")
            for q in r["queries"]:
                if "[X]" in q or q.count("[Y]") != 1:
                    problems.append(f"{l} {r['fact_id']}: placeholder problem in {q!r}")
    return problems


def check_answers(records_by_lang: dict[str, list[dict]]) -> list[str]:
    problems = []
    for l, recs in records_by_lang.items():
        for r in recs:
            ans = r.get("answers")
            if not ans or ans[0] != r["answer"]:
                problems.append(f"{l} {r['fact_id']}: answers must start with the answer")
            if len(set(ans)) != len(ans):
                problems.append(f"{l} {r['fact_id']}: duplicate answers")
    return problems


def table1(records_by_lang: dict[str, list[dict]], lang_cfgs: list[dict]) -> list[dict]:
    rows = []
    for cfg in lang_cfgs:
        l = cfg["code"]
        recs = records_by_lang[l]
        lens = [query_length(q, r["answer"], cfg["len_unit"]) for r in recs for q in r["queries"]]
        nq = len(lens)
        p = PAPER_TABLE1.get(l, (None, None, None, None))
        rows.append({
            "family": cfg["paper_family"], "language": cfg["name"], "code": l,
            "facts": len(recs), "queries": nq, "rel": len({r["relation"] for r in recs}),
            "avg_len": round(sum(lens) / nq, 1) if nq else 0.0, "len_unit": cfg["len_unit"],
            "queries_per_fact": round(nq / len(recs), 2) if recs else 0.0,
            "paper_facts": p[0], "paper_queries": p[1], "paper_rel": p[2], "paper_avg_len": p[3],
            "paper_queries_per_fact": round(p[1] / p[0], 2) if p[0] else None,
        })
    return rows


def per_relation(records_by_lang: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for l, recs in records_by_lang.items():
        facts, queries, src = Counter(), Counter(), Counter()
        for r in recs:
            facts[r["relation"]] += 1
            queries[r["relation"]] += len(r["queries"])
            src[(r["relation"], r.get("source", "mlama"))] += 1
        for rel in RELATIONS:
            rows.append({"code": l, "relation": rel, "facts": facts[rel], "queries": queries[rel],
                         "facts_mlama": src[(rel, "mlama")], "facts_wikidata": src[(rel, "wikidata")]})
    return rows


def write_csv(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def format_table(rows: list[dict]) -> str:
    head = f"{'Family':<14}{'Language':<11}{'#Facts':>8}{'(paper)':>9}{'#Queries':>10}{'(paper)':>9}" \
           f"{'#Rel':>6}{'Avg.Len':>9}{'(paper)':>9}{'Q/fact':>8}{'(paper)':>9}"
    out = [head, "-" * len(head)]
    for r in rows:
        out.append(f"{r['family']:<14}{r['language']:<11}{r['facts']:>8,}{r['paper_facts'] or 0:>9,}"
                   f"{r['queries']:>10,}{r['paper_queries'] or 0:>9,}{r['rel']:>6}"
                   f"{r['avg_len']:>9}{r['paper_avg_len'] or 0:>9}{r['queries_per_fact']:>8}"
                   f"{r['paper_queries_per_fact'] or 0:>9}")
    return "\n".join(out)


def review_sample(records_by_lang: dict[str, list[dict]], lang_cfgs: list[dict], seed: int,
                  n_templates: int = 10, n_queries: int = 5) -> list[dict]:
    """Seeded sample for human review, stratified across language x relation.

    Templates: per language, one non-original template per relation (8), then the rest of the
    quota drawn at random from the remaining non-original templates. For English these are
    ParaRel paraphrases (nothing is generated), so reviewers can check the source side too.
    Queries: per language, n_queries filled queries from distinct relations.
    """
    rng = random.Random(seed)
    rows = []
    for cfg in lang_cfgs:
        l = cfg["code"]
        tmpls = load_templates(l)
        by_rel = defaultdict(list)
        for r in records_by_lang[l]:
            by_rel[r["relation"]].append(r)
        pool = [(rel, i) for rel in RELATIONS for i in range(1, len(tmpls[rel]))]
        picked = []
        for rel in RELATIONS:
            cands = [p for p in pool if p[0] == rel]
            if cands:
                picked.append(rng.choice(cands))
        rest = [p for p in pool if p not in picked]
        picked += rng.sample(rest, max(0, min(n_templates - len(picked), len(rest))))
        for rel, i in picked:
            t = tmpls[rel][i]
            fact = rng.choice(by_rel[rel])
            q = fact["queries"][i] if i < len(fact["queries"]) else t["template"].replace("[X]", fact["subject"])
            rows.append({"kind": "template", "lang": l, "relation": rel, "template_index": i,
                         "source": t["source"], "en_source_template": t["en_source"],
                         "mlama_template": tmpls[rel][0]["template"], "generated_template": t["template"],
                         "filled_example": q.replace("[Y]", f"[{fact['answer']}]"),
                         "answer": fact["answer"], "ok?": "", "notes": "", "reviewer": ""})
        rels = rng.sample(RELATIONS, min(n_queries, len(RELATIONS)))
        for rel in rels:
            fact = rng.choice(by_rel[rel])
            i = rng.randrange(len(fact["queries"]))
            t = tmpls[rel][i]
            rows.append({"kind": "query", "lang": l, "relation": rel, "template_index": i,
                         "source": t["source"], "en_source_template": t["en_source"],
                         "mlama_template": tmpls[rel][0]["template"], "generated_template": t["template"],
                         "filled_example": fact["queries"][i].replace("[Y]", f"[{fact['answer']}]"),
                         "answer": fact["answer"], "ok?": "", "notes": "", "reviewer": ""})
    return rows


def wikidata_review_sample(records_by_lang: dict[str, list[dict]], pool: list[dict], seed: int,
                           per_relation: int = 5) -> list[dict]:
    """Seeded sample of the Wikidata-added facts: `per_relation` facts per relation, the SAME facts
    in every language (so reviewers can compare labels across languages), one random query each."""
    rng = random.Random(seed)
    by_rel = defaultdict(list)
    for d in pool:
        by_rel[d["relation"]].append(d)
    picked = []
    for rel in RELATIONS:
        picked += rng.sample(by_rel[rel], min(per_relation, len(by_rel[rel])))
    rows = []
    for l, recs in records_by_lang.items():
        idx = {r["fact_id"]: r for r in recs}
        tmpls = load_templates(l)
        for d in picked:
            r = idx[d["fact_id"]]
            i = rng.randrange(len(r["queries"]))
            t = tmpls[r["relation"]][i]
            rows.append({"kind": "wikidata_fact", "lang": l, "relation": r["relation"], "template_index": i,
                         "source": t["source"], "en_source_template": t["en_source"],
                         "mlama_template": tmpls[r["relation"]][0]["template"],
                         "generated_template": t["template"],
                         "filled_example": r["queries"][i].replace("[Y]", f"[{r['answer']}]"),
                         "answer": r["answer"], "ok?": "", "notes": "", "reviewer": "",
                         "fact_id": d["fact_id"], "subject_qid": d["sub_uri"], "object_qid": d["obj_uri"],
                         "subject_url": f"https://www.wikidata.org/wiki/{d['sub_uri']}",
                         "object_url": f"https://www.wikidata.org/wiki/{d['obj_uri']}",
                         "subject_label_en": d["sub_labels"]["en"], "object_label_en": d["obj_labels"]["en"]})
    return rows
