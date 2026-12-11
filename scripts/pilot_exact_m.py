"""Pilot for the exact per-query-token path: seconds per query, completeness, and top-k stability across M.

Usage: python scripts/pilot_exact_m.py [--langs en,zh,hi] [--n-queries 2] [--ms 5,10,20] [--layers 0,6,11]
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
from lakn.batched_ig import eq4_attribution_per_token_baselines, mask_token_probs
from lakn.data.records import read_records

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pilot_exact_m")


def capture_baselines(saig, enc):
    """Per-query-token baseline activations b[q, l, i, :] at the answer mask positions."""
    spec = saig.spec
    n_base = len(enc.base_positions)
    ids = enc.input_ids.repeat(n_base, 1)
    for j, pos in enumerate(enc.base_positions):
        ids[j, pos] = spec.mask_id
    am = enc.attention_mask.repeat(n_base, 1)
    pos_t = torch.tensor(enc.mask_positions, dtype=torch.long, device=ids.device)
    store = {}
    handles = [
        spec.ff_module(saig.model, l).register_forward_hook(
            lambda m, i, o, l=l: store.__setitem__(l, o[:, pos_t, :].detach().clone()))
        for l in range(spec.n_layers)
    ]
    try:
        with torch.no_grad():
            saig.model.bert(input_ids=ids, attention_mask=am)
    finally:
        for h in handles:
            h.remove()
    return torch.stack([store[l] for l in range(spec.n_layers)], dim=0).permute(1, 0, 2, 3)


def probs_with_layer_replaced(saig, enc, layer, position, value):
    """Answer probabilities when the layer's FF output at one mask position is replaced by value."""
    pos_t = torch.tensor([position], dtype=torch.long, device=enc.input_ids.device)

    def hook(module, inputs, output):
        out = output.clone()
        out[0, pos_t] = value.to(out.dtype)
        return out

    handle = saig.spec.ff_module(saig.model, layer).register_forward_hook(hook)
    try:
        return mask_token_probs(saig.model, saig.spec, enc.input_ids, enc.attention_mask,
                                enc.mask_positions, enc.target_ids).probs
    finally:
        handle.remove()


def completeness_ratios(saig, enc, per_token, layers):
    """Per (answer token, layer): sum of attributions over neurons divided by sum over baselines of P(w) - P(b)."""
    base = capture_baselines(saig, enc)
    real = mask_token_probs(saig.model, saig.spec, enc.input_ids, enc.attention_mask,
                            enc.mask_positions, enc.target_ids).probs
    ratios = []
    for layer in layers:
        for i in range(len(enc.target_ids)):
            drop = 0.0
            for q in range(len(enc.base_positions)):
                p_b = probs_with_layer_replaced(saig, enc, layer, enc.mask_positions[i], base[q, layer, i])[i]
                drop += real[i] - p_b
            att = float(per_token[i, layer].sum())
            if abs(drop) > 1e-12:
                ratios.append(att / drop)
    return ratios


def pick_queries(saig, lang, n_queries):
    picked = []
    for rec in read_records(lang, stage=2):
        for query in rec["queries"]:
            enc, _ = saig.build_inputs(query, rec["answer"])
            if enc is not None:
                picked.append((query, rec["answer"], enc))
                break
        if len(picked) >= n_queries:
            break
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="en,zh,hi")
    ap.add_argument("--n-queries", type=int, default=2)
    ap.add_argument("--ms", default="5,10,20")
    ap.add_argument("--layers", default="0,6,11")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    ms = [int(x) for x in args.ms.split(",")]
    layers = [int(x) for x in args.layers.split(",")]
    langs = [s.strip() for s in args.langs.split(",") if s.strip()]
    reference_m = max(ms)

    saig = SAIG(device=args.device, steps=reference_m, baseline="per_token")
    results = {"ms": ms, "rows": []}
    for lang in langs:
        for query, answer, enc in pick_queries(saig, lang, args.n_queries):
            per_m = {}
            for m in ms:
                if args.device != "cpu" and torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.time()
                res = eq4_attribution_per_token_baselines(
                    saig.model, saig.spec, enc.input_ids, enc.attention_mask,
                    enc.mask_positions, enc.target_ids, enc.base_positions,
                    steps=m, row_chunk=saig.row_chunk)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                per_m[m] = {"sec": time.time() - t0, "eq4": res.eq4.detach().float().cpu(),
                            "per_token": res.per_token.detach().float().cpu()}
            ratios = completeness_ratios(saig, enc, per_m[reference_m]["per_token"], layers)
            k_top = int(0.01 * saig.spec.n_layers * saig.spec.n_neurons)
            ref_top = set(torch.topk(per_m[reference_m]["eq4"].abs().flatten(), k_top).indices.tolist())
            row = {"lang": lang, "query": query, "n_answer_tokens": enc.n_answer_tokens,
                   "n_base": len(enc.base_positions), "completeness_median": float(np.median(ratios)) if ratios else None,
                   "completeness_p5": float(np.percentile(ratios, 5)) if ratios else None,
                   "completeness_p95": float(np.percentile(ratios, 95)) if ratios else None,
                   "per_m": {}}
            for m in ms:
                top = set(torch.topk(per_m[m]["eq4"].abs().flatten(), k_top).indices.tolist())
                row["per_m"][m] = {"sec": per_m[m]["sec"], "top_overlap_vs_ref": len(top & ref_top) / k_top}
            results["rows"].append(row)
            log.info("%s n_base=%d k=%d | %s", lang, row["n_base"], row["n_answer_tokens"],
                     " ".join(f"M={m}:{row['per_m'][m]['sec']:.2f}s,ov={row['per_m'][m]['top_overlap_vs_ref']:.3f}"
                              for m in ms))

    out = REPO / "results" / "pilot_exact_m.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    sec_per_m = {m: float(np.mean([r["per_m"][m]["sec"] for r in results["rows"]])) for m in ms}
    log.info("mean sec/query by M: %s", sec_per_m)
    comp = [r["completeness_median"] for r in results["rows"] if r["completeness_median"] is not None]
    log.info("completeness median over queries (M=%d): %s", reference_m, comp)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
