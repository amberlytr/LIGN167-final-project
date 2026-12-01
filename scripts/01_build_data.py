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

Stage 2 (13 languages, the facts that exist in all of them; see src/lakn/data/stage2.py):
    python scripts/01_build_data.py --stage 2                             # templates for de es hi ru et ur, then records
    python scripts/01_build_data.py --stage 2 --skip-templates --offline  # rebuild from caches only (no API, no network)

Inputs: data/raw/mlama/mlama1.1/, data/raw/pararel/pararel-main/, data/facts/wikidata_facts.jsonl.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO / ".env", override=False)

from lakn.data import answers as ans        # noqa: E402
from lakn.data import build_templates as bt  # noqa: E402
from lakn.data import fill_queries as fq      # noqa: E402
from lakn.data import stage2 as s2           # noqa: E402
from lakn.data import validate as va          # noqa: E402
from lakn.data import wikidata_facts as wf    # noqa: E402

IN_TOKENS_PER_CALL = 900
OUT_TOKENS_PER_CALL = 1200
PRICE_PER_MTOK = {bt.MODEL: {"in": 4.0, "out": 20.0}}


def estimate(cfgs):
    n_gen = sum(1 for c in cfgs if c["code"] != "en") * len(bt.RELATIONS)
    print(f"Generation calls (1 per relation x non-English language): {n_gen}")
    print(f"QC regeneration calls: at most {n_gen * bt.MAX_QC_ROUNDS} (only for (rel, lang) pairs with flagged templates)")
    p = PRICE_PER_MTOK[bt.MODEL]
    base = n_gen * (IN_TOKENS_PER_CALL * p["in"] + OUT_TOKENS_PER_CALL * p["out"]) / 1e6
    print(f"  {bt.MODEL}: ~${base:.2f} for the generation calls, worst case ~${base * 2.5:.2f} with all QC rounds")


def generate_templates(cfgs, out_dir: Path, max_qc_rounds: int):
    llm = bt.Claude()
    qc_log = []
    for cfg in cfgs:
        tm = bt.build_language(cfg, llm, max_qc_rounds=max_qc_rounds, qc_log=qc_log)
        bt.write_templates(cfg["code"], tm)
        print(f"  templates {cfg['code']}: {sum(len(v) for v in tm.values())} over {len(tm)} relations")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "qc_log.jsonl", "w", encoding="utf-8") as f:
        for e in qc_log:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"API: {llm.n_calls} billed calls this run, {llm.n_cached} served from cache, usage {llm.usage}")


def report(recs, cfgs, out_dir: Path, problems: list[str]):
    print("validation:", "OK" if not problems else f"{len(problems)} problems, e.g. {problems[:5]}")
    rows = va.table1(recs, cfgs)
    va.write_csv(rows, out_dir / "table1.csv")
    va.write_csv(va.per_relation(recs), out_dir / "table1_by_relation.csv")
    print(va.format_table(rows))


def stage1(args):
    cfgs = bt.load_languages("stage1")
    langs = [c["code"] for c in cfgs]
    per_rel = {r: len(bt.shared_fact_ids(langs, r)) for r in bt.RELATIONS}
    print(f"Facts shared by all of {langs}: {sum(per_rel.values())} (paper: 7,849)  {per_rel}")
    if args.estimate:
        estimate(cfgs)
        return
    if not args.skip_templates:
        generate_templates(cfgs, bt.TEMPLATES_DIR, args.max_qc_rounds)
    if args.fetch_wikidata:
        pool, log = wf.build_pool(langs)
        wf.write_pool(pool, log)
    pool = wf.read_pool()
    print(f"Wikidata facts: {len(pool)}")

    recs = {c["code"]: fq.build_records(c["code"], langs, wikidata_facts=pool) for c in cfgs}
    recs = ans.attach_answers(recs, s2.fact_table(pool, langs), langs, wf.WikidataClient())
    for l, rs in recs.items():
        fq.write_records(l, rs)
    report(recs, cfgs, fq.RMLLAMA_DIR, va.check(recs) + va.check_answers(recs))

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


def stage2(args):
    new_cfgs = bt.load_languages("stage2")
    if args.estimate:
        estimate(new_cfgs)
        return
    if not args.skip_templates:
        generate_templates(new_cfgs, bt.STAGE2_TEMPLATES_DIR, args.max_qc_rounds)
    pool = wf.read_pool()
    recs, summary = s2.build(pool, wf.WikidataClient(offline=args.offline))
    cfgs = bt.load_languages("stage1") + new_cfgs
    for l, rs in recs.items():
        fq.write_records(l, rs, s2.OUT_DIR)
    (s2.OUT_DIR / "build_log.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"stage-2 facts: {summary['facts']} {summary['facts_by_source']}")
    report(recs, cfgs, s2.OUT_DIR, va.check(recs) + va.check_answers(recs))
    sample = va.review_sample({c["code"]: recs[c["code"]] for c in new_cfgs}, new_cfgs, seed=args.seed)
    va.write_csv(sample, va.REVIEW_DIR / "stage2_sample.csv")
    print(f"stage-2 review sample: {len(sample)} rows (seed {args.seed}) -> data/review/stage2_sample.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--relation", default="P136")
    ap.add_argument("--lang", default="fr")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--max-qc-rounds", type=int, default=bt.MAX_QC_ROUNDS)
    ap.add_argument("--seed", type=int, default=bt.SEED, help="seed for the review samples")
    ap.add_argument("--skip-templates", action="store_true",
                    help="use the template files as they are (no template building, no API)")
    ap.add_argument("--fetch-wikidata", action="store_true",
                    help="stage 1: (re)build data/facts/wikidata_facts.jsonl from Wikidata (cached under data/raw/wikidata/)")
    ap.add_argument("--offline", action="store_true",
                    help="stage 2: fail instead of calling Wikidata for answer labels that are not cached")
    args = ap.parse_args()

    if args.dry_run:
        print(bt.dry_run(args.relation, args.lang))
        return
    if args.stage == 1:
        stage1(args)
    else:
        stage2(args)


if __name__ == "__main__":
    main()
