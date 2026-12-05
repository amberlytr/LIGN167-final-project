"""Load built RML-LAMA records.

stage 1 -> data/rmllama/{lang}.jsonl (7 languages)
stage 2 -> data/rmllama/stage2/{lang}.jsonl (13 languages, one shared fact set)

Each record: fact_id, relation, lang, subject, answer, answers (list), queries (list of str, blank = "[Y]"), source.
"""
from __future__ import annotations

import json

from .build_templates import REPO, language_codes

RMLLAMA_DIR = REPO / "data" / "rmllama"
STAGE_DIRS = {1: RMLLAMA_DIR, 2: RMLLAMA_DIR / "stage2"}


def languages(stage: int = 2) -> list[str]:
    if stage not in STAGE_DIRS:
        raise ValueError(f"unknown stage {stage!r}; use 1 or 2")
    langs = list(language_codes("stage1"))
    return langs if stage == 1 else langs + list(language_codes("stage2"))


def read_records(lang: str, stage: int = 2) -> list[dict]:
    langs = languages(stage)
    if lang not in langs:
        raise ValueError(f"unknown lang {lang!r} for stage {stage}; choose from {langs}")
    path = STAGE_DIRS[stage] / f"{lang}.jsonl"
    if not path.exists():
        build = "scripts/01_build_data.py" + (" --stage 2" if stage == 2 else "")
        raise FileNotFoundError(f"missing {path}; build it with {build}")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
