"""Run Eq. 4 attribution over every fact in each language; resumable across launches.

Usage: python scripts/03_attribute.py [--langs ...] [--stage 2] [--limit N] [--stop-after-min 330]
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch
from lakn.attribution import (ATTR_DIR, SAIG, ensure_run_config, run_attribution, run_config,
                              ThrottledUsage, tree_bytes)
from lakn.data.records import read_records
from lakn.models import MBERT_NAME

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger(__name__)

DEFAULT_LANGS = "de,en,es,et,fi,fr,hi,hu,ja,ko,ru,ur,zh"
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def load_fact_filter(path):
    """Return the set of fact_ids from a JSON (fact_ids key) or one-per-line text file, or None."""
    if path is None:
        return None
    text = Path(path).read_text(encoding="utf-8")
    if path.endswith(".json"):
        return set(json.loads(text)["fact_ids"])
    return {line.strip() for line in text.splitlines() if line.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MBERT_NAME)
    ap.add_argument("--langs", default=DEFAULT_LANGS)
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="facts per language, after md5 sort")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--row-chunk", type=int, default=64)
    ap.add_argument("--baseline", choices=["per_token", "mean"], default="per_token",
                    help="per_token = paper Eq. 3-5; mean = AMIG-style averaged path (saved under <tag>_amig)")
    ap.add_argument("--tag-suffix", default="", help="appended to the run tag, e.g. _b for the 400b extension")
    ap.add_argument("--gpt-target", choices=["mean", "geomean"], default="mean",
                    help="mGPT target: mean = mean over answer tokens (D17); geomean = geometric-mean answer probability (D25/option B)")
    ap.add_argument("--dtype", choices=list(DTYPES), default="fp32")
    ap.add_argument("--device", default=None)
    ap.add_argument("--stop-after-min", type=float, default=330.0)
    ap.add_argument("--facts-file", default=None,
                    help="JSON with a fact_ids list (e.g. results/selection/facts_400.json) or a text file, one id per line")
    args = ap.parse_args()
    langs = [s.strip() for s in args.langs.split(",") if s.strip()]
    fact_filter = load_fact_filter(args.facts_file)

    saig = SAIG(args.model, device=args.device, dtype=DTYPES[args.dtype],
                steps=args.steps, row_chunk=args.row_chunk, baseline=args.baseline,
                gpt_target=args.gpt_target, tag_suffix=args.tag_suffix)
    ensure_run_config(saig.tag, run_config(saig, stage=args.stage))

    log_path = ATTR_DIR / saig.tag / "log.jsonl"
    deadline = time.monotonic() + 60 * args.stop_after_min if args.stop_after_min > 0 else None

    usage_reader = ThrottledUsage(lambda: tree_bytes(REPO.parent))
    for lang in langs:
        records = read_records(lang, stage=args.stage)
        if fact_filter is not None:
            records = [r for r in records if r["fact_id"] in fact_filter]
            log.info("%s: restricted to %d facts from %s", lang, len(records), args.facts_file)
        stats = run_attribution(saig, lang, records, log_path=log_path,
                                deadline=deadline, limit=args.limit,
                                usage_fn=usage_reader)
        log.info("%s: computed=%d skipped_existing=%d no_kept=%d elapsed_s=%.1f",
                 lang, stats.computed, stats.skipped_existing, stats.no_kept, stats.elapsed_s)
        if stats.stopped_early:
            log.info("time limit reached; relaunch this script to resume")
            return

    log.info("all languages done")


if __name__ == "__main__":
    main()
