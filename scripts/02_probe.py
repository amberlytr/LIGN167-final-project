# OWNER: 2 (Attribution + compute)
"""Stage 02: probe. Cloze accuracy per language, and the time of one attribution query.
    python scripts/02_probe.py --model mgpt --max-facts 200
    python scripts/02_probe.py --model mgpt --dry-run        # no GPU/model: usable-query counts only
Writes results/tables/probe_{model}.csv. Run this small first, before the expensive stage 03.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn import attribution, models, probe  # noqa: E402
from lakn.data.records import languages, read_records  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mgpt")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=2)
    ap.add_argument("--langs", nargs="*")
    ap.add_argument("--max-facts", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    model_id = models.resolve(args.model)
    kind, tag = models.model_kind(model_id), models.model_tag(model_id)
    langs = args.langs or languages(args.stage)
    out = REPO / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        rows = []
        for l in langs:
            rows.append({"lang": l, **attribution.count_usable_queries(read_records(l, args.stage), kind)})
        df = pd.DataFrame(rows)
        print(df.to_string(index=False))
        df.to_csv(out / f"usable_queries_{tag}.csv", index=False)
        return

    print("hardware:", models.device_info())
    saig = attribution.SAIG(args.model)
    rows = []
    for l in langs:
        recs = read_records(l, args.stage)
        res = probe.probe_language(saig, recs, args.max_facts)
        rows.append({"lang": l, **res})
        print(l, res)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"probe_{tag}.csv", index=False)

    # time one attribution query, then extrapolate to the whole dataset
    rec = next(r for r in read_records("en", args.stage) if any(saig.usable(q, r["answer"]) for q in r["queries"]))
    sec = probe.time_one_query(saig, rec)
    n_queries = sum(attribution.count_usable_queries(read_records(l, args.stage), kind)["usable_queries"]
                    for l in langs)
    print("compute estimate (upper bound; ignores the single-token filter):",
          probe.estimate_compute(sec, n_queries))


if __name__ == "__main__":
    main()
