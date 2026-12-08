"""Validation checks for the mBERT attribution pipeline, run on the real model.

Usage: python scripts/05_validate.py [--langs de,en] [--n-facts 3] [--device cpu]
Writes results/validation/mbert_checks.json; exits 0 even when a check fails.
"""
import argparse
import itertools
import json
import logging
import sys
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch
from lakn.attribution import SAIG
from lakn.batched_ig import eq4_attribution, mask_token_probs
from lakn.data.records import read_records
from lakn.models import MBERT_NAME
from lakn.reference_ig import naive_eq4

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger(__name__)

DEFAULT_LANGS = "de,en,es,et,fi,fr,hi,hu,ja,ko,ru,ur,zh"
OUT_PATH = REPO / "results" / "validation" / "mbert_checks.json"
REF_REL_TOL = 1e-3
COMPLETENESS_BAND = (0.85, 1.15)
COMPLETENESS_QUERIES = 5


def _norm(text):
    return text.replace(" ", "").lower()


def _jsonable(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    return str(obj)


def _skipped(name, reason):
    return {"check": name, "passed": None, "details": {"reason": reason}}


def _built_pairs(saig, records):
    for rec in records:
        for query in rec["queries"]:
            enc, _ = saig.build_inputs(query, rec["answer"])
            if enc is not None:
                yield query, rec["answer"], enc


def _eq4(saig, enc):
    return eq4_attribution(saig.model, saig.spec, enc.input_ids, enc.attention_mask,
                           enc.mask_positions, enc.target_ids, enc.base_positions,
                           steps=saig.steps, row_chunk=saig.row_chunk)


def _baseline_bbar(saig, enc, layer):
    n_base = len(enc.base_positions)
    ids = enc.input_ids.repeat(n_base, 1)
    for j, pos in enumerate(enc.base_positions):
        ids[j, pos] = saig.spec.mask_id
    am = enc.attention_mask.repeat(n_base, 1)
    pos_t = torch.tensor(enc.mask_positions, dtype=torch.long, device=ids.device)
    store = {}
    handle = saig.spec.ff_module(saig.model, layer).register_forward_hook(
        lambda m, i, o: store.__setitem__("acts", o[:, pos_t, :].detach().clone()))
    try:
        with torch.no_grad():
            saig.model.bert(input_ids=ids, attention_mask=am)
    finally:
        handle.remove()
    return store["acts"].mean(dim=0)


def _probs_with_ff_replaced(saig, enc, layer, values, positions):
    pos_t = torch.tensor(positions, dtype=torch.long, device=enc.input_ids.device)

    def hook(module, inputs, output):
        output = output.clone()
        output[0, pos_t] = values.to(output.dtype)
        return output

    handle = saig.spec.ff_module(saig.model, layer).register_forward_hook(hook)
    try:
        return mask_token_probs(saig.model, saig.spec, enc.input_ids, enc.attention_mask,
                                enc.mask_positions, enc.target_ids).probs
    finally:
        handle.remove()


@contextmanager
def _planted_column(model, layer, col, direction):
    weight = model.bert.encoder.layer[layer].output.dense.weight
    original = weight.detach().clone()
    try:
        with torch.no_grad():
            weight[:, col] += direction.to(weight.device, weight.dtype)
        yield
    finally:
        with torch.no_grad():
            weight.copy_(original)


@contextmanager
def _zeroed_neurons(saig, enc, neurons):
    by_layer = {}
    for layer, neuron in neurons:
        by_layer.setdefault(layer, []).append(neuron)
    pos_t = torch.tensor(enc.mask_positions, dtype=torch.long, device=enc.input_ids.device)
    handles = []
    try:
        for layer, idxs in by_layer.items():
            n_t = torch.tensor(idxs, dtype=torch.long, device=pos_t.device)

            def hook(module, inputs, output, n_t=n_t):
                output = output.clone()
                output[0, pos_t[:, None], n_t[None, :]] *= 0.0
                return output

            handles.append(saig.spec.ff_module(saig.model, layer).register_forward_hook(hook))
        yield
    finally:
        for h in handles:
            h.remove()


def _answer_prob(saig, enc, neurons):
    with _zeroed_neurons(saig, enc, neurons):
        probs = mask_token_probs(saig.model, saig.spec, enc.input_ids, enc.attention_mask,
                                 enc.mask_positions, enc.target_ids).probs
    return float(np.prod(probs))


def check_targets(saig, records_sample):
    """Check that answer target ids are ordinary tokens and decode back to the answer text."""
    bad_ids = {saig.spec.cls_id, saig.spec.sep_id, saig.spec.pad_id, saig.tokenizer.unk_token_id}
    lang = records_sample[0]["lang"] if records_sample else None
    n_checked = n_skipped = n_mismatch = n_special = n_mask_bad = 0
    skip_reasons = {}
    examples = []
    for rec in records_sample:
        for query in rec["queries"]:
            enc, reason = saig.build_inputs(query, rec["answer"])
            if enc is None:
                n_skipped += 1
                skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                continue
            n_checked += 1
            if any(t in bad_ids for t in enc.target_ids):
                n_special += 1
            if len(enc.mask_positions) != len(enc.target_ids):
                n_mask_bad += 1
            decoded = saig.tokenizer.decode(enc.target_ids)
            if _norm(decoded) != _norm(rec["answer"]):
                n_mismatch += 1
                if len(examples) < 20:
                    examples.append({"lang": rec["lang"], "answer": rec["answer"], "decoded": decoded})
    passed = None if n_checked == 0 else bool(n_mismatch == 0 and n_special == 0 and n_mask_bad == 0)
    return {"check": "targets", "passed": passed, "details": {
        "lang": lang, "n_checked": n_checked, "n_skipped": n_skipped, "skip_reasons": skip_reasons,
        "n_mismatch": n_mismatch, "n_special": n_special, "n_mask_bad": n_mask_bad,
        "examples": examples}}


def check_batched_vs_reference(saig, records_sample):
    """Compare batched eq4_attribution with the naive per-row reference on single-token answers."""
    picked = [(q, a, enc) for q, a, enc in _built_pairs(saig, records_sample)
              if enc.n_answer_tokens == 1][:3]
    if not picked:
        return _skipped("batched_vs_reference", "no single-token answer built")
    rows = []
    for _, _, enc in picked:
        got = _eq4(saig, enc).eq4.detach().float().cpu()
        _, ref_mean = naive_eq4(saig.model, saig.spec, enc.input_ids, enc.attention_mask,
                                enc.mask_positions, enc.target_ids, enc.base_positions,
                                steps=saig.steps)
        ref = ref_mean.detach().float().cpu()
        scale = float(ref.abs().max())
        err = float((got - ref).abs().max())
        rows.append({"scale": scale, "max_abs_err": err,
                     "rel_err": err / scale if scale > 0 else None,
                     "ok": bool(scale > 0 and err <= REF_REL_TOL * scale)})
    return {"check": "batched_vs_reference", "passed": all(r["ok"] for r in rows), "details": {
        "n_queries": len(rows), "rel_tol": REF_REL_TOL, "steps": saig.steps, "queries": rows}}


def check_completeness(saig, records_sample, layers=(0, 6, 11)):
    """Check that per-token eq4 sums match the probability drop when FF outputs are baseline-replaced."""
    ratios = []
    n_skipped_pairs = 0
    queries = list(itertools.islice(_built_pairs(saig, records_sample), COMPLETENESS_QUERIES))
    for _, _, enc in queries:
        per_token = _eq4(saig, enc).per_token.detach().double().cpu().numpy()
        p_w = mask_token_probs(saig.model, saig.spec, enc.input_ids, enc.attention_mask,
                               enc.mask_positions, enc.target_ids).probs
        for layer in layers:
            bbar = _baseline_bbar(saig, enc, layer)
            for i in range(len(enc.target_ids)):
                p_b = _probs_with_ff_replaced(saig, enc, layer, bbar[i:i + 1],
                                              [enc.mask_positions[i]])
                diff = p_w[i] - p_b[i]
                if abs(diff) < 1e-6:
                    n_skipped_pairs += 1
                    continue
                ratios.append(float(per_token[i, layer].sum() / diff))
    details = {"n_queries": len(queries), "layers": list(layers), "n_ratios": len(ratios),
               "n_skipped_pairs": n_skipped_pairs, "band": list(COMPLETENESS_BAND),
               "steps": saig.steps,
               "band_note": "" if saig.steps == 20 else "steps != 20; same band applied"}
    if not ratios:
        return {"check": "completeness", "passed": None,
                "details": {**details, "reason": "no ratios computed"}}
    arr = np.array(ratios)
    median = float(np.median(arr))
    details.update({"median": median, "p5": float(np.percentile(arr, 5)),
                    "p95": float(np.percentile(arr, 95))})
    passed = bool(COMPLETENESS_BAND[0] <= median <= COMPLETENESS_BAND[1])
    return {"check": "completeness", "passed": passed, "details": details}


def check_determinism(saig, record):
    """Check that two eq4 runs on one query are identical, finite and not all zeros."""
    pair = next(_built_pairs(saig, [record]), None)
    if pair is None:
        return _skipped("determinism", "no query built")
    _, _, enc = pair
    torch.use_deterministic_algorithms(True)
    try:
        a = _eq4(saig, enc).eq4
        b = _eq4(saig, enc).eq4
    finally:
        torch.use_deterministic_algorithms(False)
    equal = bool(torch.equal(a, b))
    finite = bool(torch.isfinite(a).all())
    abs_max = float(a.abs().max())
    return {"check": "determinism", "passed": bool(equal and finite and abs_max > 0), "details": {
        "equal": equal, "finite": finite, "abs_max": abs_max}}


def check_shapes_and_storage(saig, records_sample):
    """Check that each kept query's attribution row has shape (n_layers, n_neurons) and is finite."""
    want = (saig.spec.n_layers, saig.spec.n_neurons)
    for rec in records_sample:
        shapes = []
        all_finite = True
        for query in rec["queries"]:
            attr, _, _ = saig.attribute_query(query, rec["answer"])
            if attr is None:
                continue
            shapes.append(tuple(attr.shape))
            all_finite = all_finite and bool(np.isfinite(attr).all())
        if shapes:
            shapes_ok = all(s == want for s in shapes)
            return {"check": "shapes_and_storage", "passed": bool(shapes_ok and all_finite),
                    "details": {"fact_id": rec.get("fact_id"), "n_kept": len(shapes),
                                "expected_shape": list(want), "shapes_ok": shapes_ok,
                                "all_finite": all_finite}}
    return _skipped("shapes_and_storage", "no kept query in sample")


def check_planted_neuron(saig, query, answer):
    """Check that eq4 ranks a neuron whose output column is planted to write the target direction."""
    enc, _ = saig.build_inputs(query, answer)
    if enc is None:
        return _skipped("planted_neuron", "query did not build")
    n_neurons = saig.spec.n_neurons
    last = saig.spec.n_layers - 1
    clean = _eq4(saig, enc).per_token[0].detach().float().cpu()
    col = int(clean[last].abs().argmax())
    decoder = saig.model.cls.predictions.decoder.weight[enc.target_ids[0]].detach()
    direction = 50.0 * decoder / decoder.norm()
    with _planted_column(saig.model, last, col, direction):
        scores = _eq4(saig, enc).per_token[0].detach().float().cpu().flatten()
    target_flat = last * n_neurons + col
    magnitude = scores.abs()
    order = torch.argsort(magnitude, descending=True)
    rank = int(torch.nonzero(order == target_flat).item()) + 1
    top5 = [{"layer": int(i) // n_neurons, "neuron": int(i) % n_neurons, "score": float(scores[i])}
            for i in order[:5].tolist()]
    argmax_flat = int(magnitude.argmax())
    passed = bool(argmax_flat == target_flat or rank <= 5)
    return {"check": "planted_neuron", "passed": passed, "details": {
        "planted": {"layer": last, "neuron": col}, "rank": rank,
        "argmax": {"layer": argmax_flat // n_neurons, "neuron": argmax_flat % n_neurons},
        "top5": top5}}


def check_zero_top_vs_random(saig, query, answer, k=10):
    """Check that zeroing the top-k eq4 neurons lowers the answer probability more than k random ones."""
    enc, _ = saig.build_inputs(query, answer)
    if enc is None:
        return _skipped("zero_top_vs_random", "query did not build")
    scores = _eq4(saig, enc).eq4.detach().float().cpu()
    n_neurons = scores.shape[1]
    flat = scores.flatten()
    top_flat = torch.argsort(flat, descending=True)[:k].tolist()
    top = [(i // n_neurons, i % n_neurons) for i in top_flat]
    rng = np.random.default_rng(0)
    rand = [(int(i) // n_neurons, int(i) % n_neurons)
            for i in rng.choice(flat.numel(), size=k, replace=False)]
    p_before = _answer_prob(saig, enc, [])
    p_top = _answer_prob(saig, enc, top)
    p_random = _answer_prob(saig, enc, rand)
    return {"check": "zero_top_vs_random", "passed": bool(p_top < p_random), "details": {
        "k": k, "p_before": p_before, "p_after_top": p_top, "p_after_random": p_random,
        "random_seed": 0, "top": [list(t) for t in top], "random": [list(r) for r in rand]}}


def _run(name, fn, *args):
    try:
        result = fn(*args)
    except Exception as exc:
        log.warning("check %s raised: %s: %s", name, type(exc).__name__, exc)
        result = {"check": name, "passed": False,
                  "details": {"error": f"{type(exc).__name__}: {exc}"}}
    log.info("check %s passed=%s details=%s", result["check"], result["passed"],
             json.dumps(result["details"], default=_jsonable)[:300])
    return result


def main():
    ap = argparse.ArgumentParser(description="Validate the mBERT attribution pipeline.")
    ap.add_argument("--langs", default=DEFAULT_LANGS)
    ap.add_argument("--n-facts", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    langs = [s.strip() for s in args.langs.split(",") if s.strip()]

    saig = SAIG(MBERT_NAME, device=args.device, steps=20, row_chunk=64)
    results = []
    lang_samples = []
    for lang in langs:
        try:
            records = read_records(lang, stage=2)[:args.n_facts]
        except Exception as exc:
            results.append({"check": f"load_records:{lang}", "passed": False,
                            "details": {"error": f"{type(exc).__name__}: {exc}"}})
            log.warning("could not load %s: %s", lang, exc)
            continue
        lang_samples.append(records)
        results.append(_run("targets", check_targets, saig, records))

    if lang_samples and lang_samples[0]:
        sample = lang_samples[0]
        all_sample = [rec for records in lang_samples for rec in records]
        results.append(_run("batched_vs_reference", check_batched_vs_reference, saig, all_sample))
        results.append(_run("completeness", check_completeness, saig, sample))
        results.append(_run("shapes_and_storage", check_shapes_and_storage, saig, sample))
        results.append(_run("determinism", check_determinism, saig, sample[0]))
        pair = next(_built_pairs(saig, sample[:1]), None)
        if pair is not None:
            query, answer, _ = pair
            results.append(_run("planted_neuron", check_planted_neuron, saig, query, answer))
            results.append(_run("zero_top_vs_random", check_zero_top_vs_random, saig, query, answer))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=_jsonable),
                        encoding="utf-8")
    n_passed = sum(1 for r in results if r["passed"] is True)
    n_failed = sum(1 for r in results if r["passed"] is False)
    log.info("wrote %s: %d passed, %d failed, %d skipped",
             OUT_PATH, n_passed, n_failed, len(results) - n_passed - n_failed)


if __name__ == "__main__":
    main()
