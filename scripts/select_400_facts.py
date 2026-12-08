"""Pick the stratified 400-fact subset of stage 2 (proportional by relation, non-music P136 excluded).

Usage: python scripts/select_400_facts.py [--source data/rmllama/stage2/en.jsonl] [--n 400] [--seed 0]
Writes results/selection/facts_<n>.json (fact_ids, per-relation counts) and facts_<n>.txt (one fact_id per line).
"""
import argparse
import collections
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def allocate(counts, n):
    """Largest-remainder proportional allocation of n across relations, at least 1 per non-empty relation."""
    total = sum(counts.values())
    raw = {r: n * c / total for r, c in counts.items()}
    alloc = {r: max(1, int(v)) for r, v in raw.items()}
    short = n - sum(alloc.values())
    order = sorted(counts, key=lambda r: raw[r] - int(raw[r]), reverse=True)
    i = 0
    while short > 0:
        alloc[order[i % len(order)]] += 1
        short -= 1
        i += 1
    while short < 0:
        r = max(alloc, key=lambda x: alloc[x] - raw[x])
        if alloc[r] > 1:
            alloc[r] -= 1
            short += 1
        else:
            break
    return alloc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(REPO / "data" / "rmllama" / "stage2" / "en.jsonl"))
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    records = [json.loads(line) for line in open(args.source, encoding="utf-8") if line.strip()]
    pool = [r for r in records if not r.get("p136_nonmusic", False)]
    by_rel = collections.defaultdict(list)
    for r in pool:
        by_rel[r["relation"]].append(r["fact_id"])
    counts = {rel: len(ids) for rel, ids in by_rel.items()}
    alloc = allocate(counts, args.n)

    rng = random.Random(args.seed)
    chosen = {}
    for rel in sorted(by_rel):
        ids = sorted(by_rel[rel])
        chosen[rel] = rng.sample(ids, alloc[rel])
    fact_ids = sorted(fid for rel in chosen for fid in chosen[rel])

    out_dir = REPO / "results" / "selection"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "n": len(fact_ids),
        "seed": args.seed,
        "pool_size": len(pool),
        "excluded_nonmusic_p136": len(records) - len(pool),
        "pool_counts": dict(sorted(counts.items())),
        "allocated": dict(sorted(alloc.items())),
        "fact_ids": fact_ids,
    }
    (out_dir / f"facts_{args.n}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / f"facts_{args.n}.txt").write_text("\n".join(fact_ids) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n", "pool_size", "excluded_nonmusic_p136", "allocated")}, indent=2))


if __name__ == "__main__":
    main()
