"""Stage 01d: tables restricted to the 400-fact selection (results/selection/facts_400.json).

    python scripts/01d_selection_tables.py
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn.data import pairs, token_overlap as to  # noqa: E402


def main():
    fact_ids = set(json.loads((REPO / "results/selection/facts_400.json").read_text(encoding="utf-8"))["fact_ids"])
    assert len(fact_ids) == 400
    for model_id in ("bert-base-multilingual-cased", "ai-forever/mGPT"):
        print(to.write_400(model_id, fact_ids).relative_to(REPO))
    path, counts = pairs.write_same_answer_pairs(fact_ids=fact_ids)
    print(path.relative_to(REPO))
    per = {}
    for (a, b, same), n in counts.items():
        per.setdefault((a, b), {True: 0, False: 0})[same] = n
    for a, b in [("hi", "ur"), ("zh", "ja"), ("en", "de"), ("fi", "et"), ("en", "fi")]:
        key = (a, b) if (a, b) in per else (b, a)
        print(f"{a}-{b}: same {per[key][True]}, different {per[key][False]}")


if __name__ == "__main__":
    main()
