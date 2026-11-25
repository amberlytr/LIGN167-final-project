# OWNER: 1 (Data)
"""Stage 01: build_data. Entry point; logic lives in src/lakn/data/.

Stage 1 (paper replication, 7 languages):
    python scripts/01_build_data.py --dry-run --relation P136 --lang fr   # print exact prompts, no API
    python scripts/01_build_data.py --estimate                            # facts + call/cost estimate
    python scripts/01_build_data.py                                       # full build (needs ANTHROPIC_API_KEY
                                                                          #   unless every response is cached)
    python scripts/01_build_data.py --fetch-wikidata --skip-templates     # add Wikidata facts (network, cached
                                                                          #   under data/raw/wikidata/), rebuild
    python scripts/01_build_data.py --skip-templates                      # rebuild records/tables from cached
                                                                          #   templates + data/facts/ (no API)
    python scripts/01_build_data.py --stage2-check                        # coverage of planned languages
Inputs: data/raw/mlama/mlama1.1/, data/raw/pararel/pararel-main/, data/facts/wikidata_facts.jsonl.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

# Each person keeps their own key in a gitignored .env at the repo root (copy .env.example).
# A key already exported in the shell wins over the file.
from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO / ".env", override=False)

from lakn.data import build_templates as bt  # noqa: E402
from lakn.data import fill_queries as fq      # noqa: E402
from lakn.data import validate as va          # noqa: E402
from lakn.data import wikidata_facts as wf    # noqa: E402

STAGE2 = ["de", "es", "hi", "ru", "et", "ur"]
# USD per million tokens (input, output), for the estimate only.
PRICES = {"claude-3-opus-20240229": (15.0, 75.0), "claude-opus-5-5": (4.0, 20.0)}


def fact_summary(langs):
    per_rel = {r: len(bt.shared_fact_ids(langs, r)) for r in bt.RELATIONS}
    return per_rel, sum(per_rel.values())


def estimate(langs):
    n_gen = sum(1 for l in langs if l != "en") * len(bt.RELATIONS)
    print(f"Generation calls (1 per relation x non-English language): {n_gen}")
    print(f"QC regeneration calls: at most {n_gen * bt.MAX_QC_ROUNDS} (only for (rel, lang) pairs with flagged templates)")
    in_tok, out_tok = 900, 400  # per call, measured on the dry-run prompt; output = JSON list (+thinking for 4.6+)
    for m, (pi, po) in PRICES.items():
        o = out_tok if m.startswith("claude-3") else out_tok * 3
        base = n_gen * (in_tok * pi + o * po) / 1e6
        print(f"  {m}: ~${base:.2f} for the generation calls, worst case ~${base * 2.5:.2f} with all QC rounds")


def stage2_check(stage1_langs):
    """Facts that survive adding each planned language: mLAMA facts need the fact in that mLAMA
    language file; Wikidata facts need plain subject and object labels in that language (and the
    object label must not be inside the subject label), see wikidata_facts.usable_in."""
    pool = wf.read_pool()

    def survivors(extra):
        out = {}
        for r in bt.RELATIONS:
            n = len(bt.shared_fact_ids(stage1_langs + extra, r))
            n += sum(1 for d in pool if d["relation"] == r
                     and all(wf.usable_in(d, l) for l in extra))
            out[r] = n
        return out

    base = survivors([])
    total = sum(base.values())
    n_ml = sum(len(bt.shared_fact_ids(stage1_langs, r)) for r in bt.RELATIONS)
    print(f"stage-1 facts: {total} (mLAMA {n_ml} + Wikidata {total - n_ml})")
    rows = []
    for l in STAGE2 + ["all six"]:
        extra = STAGE2 if l == "all six" else [l]
        if l != "all six" and not (bt.MLAMA_DIR / l / "templates.jsonl").exists():
            print(f"  {l}: NOT in mLAMA")
            continue
        per = survivors(extra)
        n = sum(per.values())
        print(f"  +{l}: {n} facts survive ({n / total:.0%})")
        rows.append({"added": l, "facts": n, "share": round(n / total, 3), **per})
        if l in ("hi", "ur"):
            print("      by relation: " + ", ".join(f"{r} {per[r]}/{base[r]}" for r in bt.RELATIONS))
    va.write_csv(rows, fq.RMLLAMA_DIR / "stage2_coverage.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--relation", default="P136")
    ap.add_argument("--lang", default="fr")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--stage2-check", action="store_true")
    ap.add_argument("--max-qc-rounds", type=int, default=bt.MAX_QC_ROUNDS)
    ap.add_argument("--seed", type=int, default=bt.SEED, help="seed for the review samples")
    ap.add_argument("--skip-templates", action="store_true",
                    help="use data/templates/*.json as they are (no template building, no API)")
    ap.add_argument("--fetch-wikidata", action="store_true",
                    help="(re)build data/facts/wikidata_facts.jsonl from Wikidata (cached under data/raw/wikidata/)")
    args = ap.parse_args()

    cfgs = bt.load_languages("stage1")
    langs = [c["code"] for c in cfgs]

    if args.dry_run:
        print(bt.dry_run(args.relation, args.lang))
        return
    if args.stage2_check:
        stage2_check(langs)
        return
    per_rel, total = fact_summary(langs)
    print(f"Facts shared by all of {langs}: {total} (paper: 7,849)  {per_rel}")
    if args.estimate:
        estimate(langs)
        return

    if not args.skip_templates:
        have_model = (bt.TEMPLATES_DIR / "model.json").exists()
        if not have_model and not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("ANTHROPIC_API_KEY is not set and no cached model choice exists; run with --dry-run or set the key.")
        llm = bt.Claude()
        model = llm.resolve_model()
        print(f"Model: {model}")
        qc_log = []
        for cfg in cfgs:
            tm = bt.build_language(cfg, langs, llm, max_qc_rounds=args.max_qc_rounds, qc_log=qc_log)
            bt.write_templates(cfg["code"], tm)
            n = sum(len(v) for v in tm.values())
            print(f"  templates {cfg['code']}: {n} over {len(tm)} relations")
        with open(bt.TEMPLATES_DIR / "qc_log.jsonl", "w", encoding="utf-8") as f:
            for e in qc_log:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"API: {llm.n_calls} billed calls this run, {llm.n_cached} served from cache, usage {llm.usage}")

    if args.fetch_wikidata:
        pool, log = wf.build_pool(langs)
        wf.write_pool(pool, log)
    pool = wf.read_pool()
    print(f"Wikidata facts: {len(pool)}")

    recs = {}
    for cfg in cfgs:
        recs[cfg["code"]] = fq.build_records(cfg["code"], langs, wikidata_facts=pool)
        fq.write_records(cfg["code"], recs[cfg["code"]])

    problems = va.check(recs)
    print("validation:", "OK" if not problems else f"{len(problems)} problems, e.g. {problems[:5]}")
    rows = va.table1(recs, cfgs)
    va.write_csv(rows, fq.RMLLAMA_DIR / "table1.csv")
    va.write_csv(va.per_relation(recs), fq.RMLLAMA_DIR / "table1_by_relation.csv")
    print(va.format_table(rows))

    # The stage-1 sample covers mLAMA facts only; it is written once and never overwritten,
    # since people may already be reviewing it.
    s1 = va.REVIEW_DIR / "stage1_sample.csv"
    if not s1.exists():
        mrecs = {l: [r for r in rs if r["source"] == "mlama"] for l, rs in recs.items()}
        sample = va.review_sample(mrecs, cfgs, seed=args.seed)
        va.write_csv(sample, s1)
        print(f"review sample: {len(sample)} rows (seed {args.seed}) -> {s1.relative_to(REPO)}")
    if pool:
        ws = va.wikidata_review_sample(recs, pool, seed=args.seed)
        va.write_csv(ws, va.REVIEW_DIR / "wikidata_sample.csv")
        print(f"wikidata review sample: {len(ws)} rows (seed {args.seed}) -> data/review/wikidata_sample.csv")


if __name__ == "__main__":
    main()
