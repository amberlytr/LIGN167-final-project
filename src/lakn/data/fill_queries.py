# OWNER: 1 (Data) -- reviewed by 2: single-token answers and blank position must match the tokenizers
"""Fill templates with subject/object to form queries (RML-LAMA construction, step 3).

Record format (one per fact per language), read by src/lakn/attribution.py:
    {"fact_id", "relation", "lang", "subject", "answer", "queries": [...]}
- fact_id is the mLAMA uuid, identical across languages.
- [X] is replaced by the subject; [Y] is KEPT as the blank to predict (`answer` is the object).
  attribution.to_amig_prompt() turns "[Y]" into the model's mask format.
- queries[i] comes from data/templates/{lang}.json[relation][i] (same order, all templates
  apply to every fact), so queries[0] is always the original mLAMA query.
- Chinese labels are converted traditional -> simplified with OpenCC (t2s), as in AMIG's
  data.py from the same authors; mLAMA's zh labels are ~1/3 traditional while its zh
  templates are simplified.
"""
from __future__ import annotations

import json
from pathlib import Path

from .build_templates import REPO, RELATIONS, load_mlama_facts, load_templates, shared_fact_ids

RMLLAMA_DIR = REPO / "data" / "rmllama"

_t2s = None


def to_simplified(s: str) -> str:
    global _t2s
    if _t2s is None:
        from opencc import OpenCC  # pip install opencc-python-reimplemented
        _t2s = OpenCC("t2s")
    return _t2s.convert(s)


def fill(template: str, subject: str) -> str:
    return template.replace("[X]", subject)


def build_records(lang: str, langs: list[str], relations: list[str] = RELATIONS,
                  templates_dir: Path | None = None) -> list[dict]:
    templates = load_templates(lang, templates_dir) if templates_dir else load_templates(lang)
    records = []
    for rel in relations:
        facts = load_mlama_facts(lang, rel)
        tmpls = [t["template"] for t in templates[rel]]
        for uuid in shared_fact_ids(langs, rel):
            d = facts[uuid]
            sub, obj = d["sub_label"], d["obj_label"]
            if lang == "zh":
                sub, obj = to_simplified(sub), to_simplified(obj)
            queries, seen = [], set()
            for t in tmpls:
                q = fill(t, sub)
                if q not in seen:
                    seen.add(q)
                    queries.append(q)
            records.append({"fact_id": uuid, "relation": rel, "lang": lang,
                            "subject": sub, "answer": obj, "queries": queries})
    return records


def write_records(lang: str, records: list[dict], out_dir: Path = RMLLAMA_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{lang}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def read_records(lang: str, out_dir: Path = RMLLAMA_DIR) -> list[dict]:
    with open(out_dir / f"{lang}.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

# TODO: keep only facts whose answer is a single token for each model's tokenizer
#   (do this as a per-model filter at probe/attribution time, not here, so the dataset stays model-neutral)
# TODO: sample the fact subset (e.g. ~50 facts per relation), same facts across all languages
