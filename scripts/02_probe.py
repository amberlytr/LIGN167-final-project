# OWNER: 2 (Attribution + compute)
"""Cloze accuracy per language/model before any attribution (pilot step).

Usage:
    python scripts/02_probe.py                           # probe all languages on all models
    python scripts/02_probe.py --model bert-base-multilingual-cased --lang en --limit 20
    python scripts/02_probe.py --time-one                # time a single attribution to estimate compute
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import yaml
from lakn.attribution import SAIG
from lakn.data.fill_queries import read_records

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("probe")


def load_config():
    cfg_path = REPO / "configs" / "matrice.yaml"
    if cfg_path.exists():
        return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return {}


def load_languages():
    cfg_path = REPO / "configs" / "languages.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return raw.get("stage1", [])


def probe_language(saig, lang, limit=None):
    """Compute cloze accuracy for one language."""
    records = read_records(lang)
    if limit:
        records = records[:limit]

    correct = 0
    total = 0
    skipped = 0

    for rec in records:
        # Use the first query (original mLAMA template).
        query = rec["queries"][0]
        result = saig.answer_probability(query, rec["answer"], lang)
        if result is None:
            skipped += 1
            continue
        total += 1
        if result["correct"]:
            correct += 1

    acc = correct / total if total > 0 else 0.0
    return {"lang": lang, "correct": correct, "total": total, "skipped": skipped,
            "accuracy": acc}


def time_one_attribution(saig, lang="en"):
    """Time a single IG attribution to estimate total compute."""
    records = read_records(lang)
    if not records:
        log.error("No records for %s", lang)
        return

    rec = records[0]
    query = rec["queries"][0]
    log.info("Timing attribution on: %s / %s / %s", lang, rec["fact_id"], query[:60])

    t0 = time.time()
    scores = saig.attribute_query(query, rec["answer"], lang)
    elapsed = time.time() - t0

    if scores is not None:
        log.info("Shape: %s, took %.2f s", scores.shape, elapsed)
        total_queries = sum(len(read_records(l)) for l in ["en"])  # just en for estimate
        n_queries_per_fact = len(rec["queries"])
        log.info("Estimated time for all en queries: %.1f hours",
                 elapsed * len(records) * n_queries_per_fact / 3600)
    else:
        log.info("Query skipped (non-final [Y]?)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="Model name (default: all from config)")
    ap.add_argument("--lang", default=None, help="Language code (default: all stage1)")
    ap.add_argument("--limit", type=int, default=None, help="Max facts per language")
    ap.add_argument("--time-one", action="store_true", help="Time a single attribution")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config()
    models = [args.model] if args.model else cfg.get("models", ["bert-base-multilingual-cased"])
    lang_cfgs = load_languages()
    langs = [args.lang] if args.lang else [c["code"] for c in lang_cfgs]

    for model_name in models:
        log.info("Loading %s ...", model_name)
        saig = SAIG(model_name, device=args.device,
                     steps=cfg.get("matrice", {}).get("ig_steps", 20),
                     batch_size=cfg.get("matrice", {}).get("ig_batch_size", 10))

        if args.time_one:
            time_one_attribution(saig, langs[0])
            return

        results = []
        for lang in langs:
            log.info("Probing %s / %s ...", model_name, lang)
            r = probe_language(saig, lang, limit=args.limit)
            results.append(r)
            log.info("  %s: %d/%d correct (%.1f%%), %d skipped",
                     lang, r["correct"], r["total"], r["accuracy"] * 100, r["skipped"])

        # Save results.
        out_dir = REPO / "results" / "probes"
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = saig.tag
        out_path = out_dir / f"{tag}.json"
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        log.info("Saved probe results to %s", out_path)


if __name__ == "__main__":
    main()
