"""Time mGPT attribution on the exact per-query-token path and the averaged path, same queries, at fixed M.

Usage: python scripts/pilot_gpt_m.py [--langs en,zh,hi,ja] [--n-queries 2] [--steps 10] [--device cuda]
Writes results/pilot_gpt_m.json and logs s/query per path and the 400 x 13 projections.
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch
from lakn.attribution import SAIG
from lakn.data.records import read_records
from lakn.models import GPT_NAME

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pilot_gpt_m")
FACTS_400 = REPO / "results" / "selection" / "facts_400.json"
QUERIES_PER_FACT = 3.48


def pick(saig, lang, n):
    """First n stage-2 queries that attribute without a skip, as (query, answer)."""
    out = []
    for rec in read_records(lang, stage=2):
        for q in rec["queries"]:
            attr, _, reason = saig.attribute_query(q, rec["answer"], lang=lang)
            if reason is None:
                out.append((lang, q, rec["answer"]))
                break
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="en,zh,hi,ja")
    ap.add_argument("--n-queries", type=int, default=2)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    langs = [s.strip() for s in args.langs.split(",") if s.strip()]

    saig = SAIG(GPT_NAME, device=args.device, steps=args.steps, baseline="per_token")
    queries = []
    for lang in langs:
        queries += pick(saig, lang, args.n_queries)
    log.info("timing %d queries (%s), steps=%d", len(queries), args.langs, args.steps)

    timings = {}
    for baseline in ("per_token", "mean"):
        saig.baseline = baseline
        saig.attribute_query(*queries[0][1:], lang=queries[0][0])
        secs = []
        for lang, q, a in queries:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            attr, n_tok, reason = saig.attribute_query(q, a, lang=lang)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            secs.append(time.time() - t0)
            log.info("%s baseline=%s answer_tokens=%s sec=%.2f", lang, baseline, n_tok, secs[-1])
        timings[baseline] = {"sec_per_query": float(np.mean(secs)), "per_query": secs}
        projection_h = timings[baseline]["sec_per_query"] * 400 * 13 * QUERIES_PER_FACT / 3600
        timings[baseline]["projection_gpu_h_400x13"] = projection_h
        log.info("PATH %s: mean sec/query %.2f -> 400x13 projection %.1f GPU-h",
                 baseline, timings[baseline]["sec_per_query"], projection_h)

    out = REPO / "results" / "pilot_gpt_m.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"steps": args.steps, "queries": [q[:2] for q in queries],
                               "timings": timings}, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
