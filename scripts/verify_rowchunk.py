"""Check that a larger row chunk gives the same exact-path attributions (M=10) and is faster.

Usage: python scripts/verify_rowchunk.py [--lang hi] [--n 20] [--chunks 64,256] [--steps 10] [--device cuda]
Writes results/verify_rowchunk_<lang>.json with max abs diff, relative diff, top-1% overlap and seconds per chunk.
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
from lakn.batched_ig import eq4_attribution_per_token_baselines
from lakn.data.records import read_records

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("verify_rowchunk")
TOP_FRAC = 0.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="hi")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--chunks", default="64,256")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    chunks = [int(c) for c in args.chunks.split(",")]

    saig = SAIG(device=args.device, steps=args.steps, baseline="per_token")
    picked = []
    for rec in read_records(args.lang, stage=2):
        for q in rec["queries"]:
            enc, _ = saig.build_inputs(q, rec["answer"])
            if enc is not None:
                picked.append((q, rec["answer"], enc))
                break
        if len(picked) >= args.n:
            break

    k_top = int(TOP_FRAC * saig.spec.n_layers * saig.spec.n_neurons)
    results = {c: {"sec": [], "eq4": []} for c in chunks}
    for q, a, enc in picked:
        for c in chunks:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            res = eq4_attribution_per_token_baselines(
                saig.model, saig.spec, enc.input_ids, enc.attention_mask,
                enc.mask_positions, enc.target_ids, enc.base_positions,
                steps=args.steps, row_chunk=c)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            results[c]["sec"].append(time.time() - t0)
            results[c]["eq4"].append(res.eq4.detach().float().cpu())

    base_c = chunks[0]
    max_abs, max_rel, overlaps = [], [], []
    for i in range(len(picked)):
        ref = results[base_c]["eq4"][i]
        for c in chunks[1:]:
            other = results[c]["eq4"][i]
            diff = float((other - ref).abs().max())
            max_abs.append(diff)
            max_rel.append(diff / max(float(ref.abs().max()), 1e-30))
            top_ref = set(torch.topk(ref.abs().flatten(), k_top).indices.tolist())
            top_oth = set(torch.topk(other.abs().flatten(), k_top).indices.tolist())
            overlaps.append(len(top_ref & top_oth) / k_top)

    timing = {str(c): float(np.mean(results[c]["sec"])) for c in chunks}
    summary = {
        "lang": args.lang, "n_queries": len(picked), "steps": args.steps, "chunks": chunks,
        "max_abs_diff": max(max_abs) if max_abs else None,
        "max_rel_diff": max(max_rel) if max_rel else None,
        "min_top1pct_overlap": min(overlaps) if overlaps else None,
        "mean_sec_per_query": timing,
        "passes": bool(max_abs and max(max_abs) < 1e-4 and min(overlaps) == 1.0),
    }
    out = REPO / "results" / f"verify_rowchunk_{args.lang}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("VERIFY %s", json.dumps(summary))


if __name__ == "__main__":
    main()
