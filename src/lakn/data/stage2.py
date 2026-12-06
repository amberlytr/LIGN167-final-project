# OWNER: 1 (Data)
"""Stage-2 dataset: the stage-1 recipe on the facts that exist in all 13 languages (the 7 stage-1
languages plus de, es, hi, ru, et, ur). Kept apart from stage 1: its records, tables, review sample
and template files live in their own directories, and no stage-1 file is read for writing.

- Facts: mLAMA facts whose (subject, object) URIs match in all 13 mLAMA files, and Wikidata pool facts
  with usable labels in all 13 languages (wikidata_facts.usable_in). Same facts in every language.
- Answers: see answers.py.
- Templates: stage-1 languages reuse data/templates/{lang}.json; stage-2 languages use data/templates/stage2/.
"""
from __future__ import annotations

from collections import Counter

from . import wikidata_facts as wf
from .answers import answers_for, gold_objects, label_index
from .build_templates import RELATIONS, language_codes, load_mlama_facts, load_templates, shared_fact_ids
from .fill_queries import RMLLAMA_DIR, make_record

OUT_DIR = RMLLAMA_DIR / "stage2"


def languages() -> list[str]:
    return list(language_codes("stage1")) + list(language_codes("stage2"))


def mlama_facts(relation: str, langs: list[str]) -> list[dict]:
    per_lang = {l: load_mlama_facts(l, relation) for l in langs}
    out = []
    for uuid in shared_fact_ids(langs, relation):
        d = per_lang[langs[0]][uuid]
        out.append({"fact_id": uuid, "relation": relation, "source": "mlama",
                    "sub_uri": d["sub_uri"], "obj_uri": d["obj_uri"],
                    "sub_labels": {l: per_lang[l][uuid]["sub_label"] for l in langs},
                    "obj_labels": {l: per_lang[l][uuid]["obj_label"] for l in langs},
                    "all_objects": []})
    return out


def fact_table(pool: list[dict], langs: list[str]) -> list[dict]:
    mlama = [f for rel in RELATIONS for f in mlama_facts(rel, langs)]
    wikidata = [{"fact_id": d["fact_id"], "relation": d["relation"], "source": "wikidata",
                 "sub_uri": d["sub_uri"], "obj_uri": d["obj_uri"],
                 "sub_labels": d["sub_labels"], "obj_labels": d["obj_labels"],
                 "all_objects": d["all_objects"]}
                for rel in RELATIONS for d in pool
                if d["relation"] == rel and all(wf.usable_in(d, l) for l in langs)]
    return mlama + wikidata


MUSIC_P136_ANSWERS = {"jazz", "opera", "blues", "reggae"}


def nonmusic_p136(fact: dict) -> bool:
    return fact["relation"] == "P136" and fact["obj_labels"]["en"] not in MUSIC_P136_ANSWERS


def build(pool: list[dict], wd: wf.WikidataClient) -> tuple[dict[str, list[dict]], dict]:
    langs = languages()
    facts = fact_table(pool, langs)
    gold = gold_objects(facts)
    idx = label_index(facts, gold, langs, wd)
    records: dict[str, list[dict]] = {}
    for lang in langs:
        tmpls = {r: [t["template"] for t in load_templates(lang)[r]] for r in RELATIONS}
        records[lang] = [
            {**make_record(f["fact_id"], f["relation"], lang, f["sub_labels"][lang], f["obj_labels"][lang],
                           tmpls[f["relation"]], f["source"], answers=answers_for(f, lang, gold, idx)),
             "p136_nonmusic": nonmusic_p136(f)}
            for f in facts]
    summary = {
        "facts": len(facts),
        "facts_by_source": dict(Counter(f["source"] for f in facts)),
        "facts_by_relation": dict(Counter(f["relation"] for f in facts)),
        "p136_nonmusic_facts": sum(1 for f in facts if nonmusic_p136(f)),
        "facts_with_multiple_gold_objects": sum(1 for f in facts if len(gold[f["fact_id"]]) > 1),
        "facts_with_extra_answers_by_lang": {
            l: sum(1 for r in recs if len(r["answers"]) > 1) for l, recs in records.items()},
        "mean_answers_per_fact_by_lang": {
            l: round(sum(len(r["answers"]) for r in recs) / len(recs), 3) for l, recs in records.items()},
    }
    return records, summary
