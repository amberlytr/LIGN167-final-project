"""Suppress / enhance knowledge neurons in mBERT and measure the effect on the gold answer.

Forward passes only (no gradients). A neuron is (layer, index) in the FF intermediate output
(post-GELU), the same units the attribution scores. As in Dai et al. and AMIG, the activation is
changed only at the answer [MASK] positions:
    suppress   activation * 0
    enhance    activation * 2
The answer probability is the product of the per-token probabilities at the [MASK] positions, and
"correct" means every answer token is the argmax, matching SAIG.answer_probability.

Used by scripts/09_manipulate.py (Fig 5, Fig 6 and the cross-language suppression tests).
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import torch

from .batched_ig import mask_token_probs

FACTORS = {"suppress": 0.0, "enhance": 2.0}


@contextmanager
def modified_neurons(model, spec, neurons, positions: list[int], factor: float):
    """Inside the block, multiply the given neurons' activations by `factor` at `positions`."""
    by_layer: dict[int, list[int]] = defaultdict(list)
    for layer, idx in neurons:
        by_layer[int(layer)].append(int(idx))
    handles = []
    try:
        for layer, idx in by_layer.items():
            def hook(module, inputs, output, idx=idx):
                out = output.clone()
                p = torch.tensor(positions, device=out.device)[:, None]
                i = torch.tensor(idx, device=out.device)[None, :]
                out[:, p, i] = out[:, p, i] * factor
                return out
            handles.append(spec.ff_module(model, layer).register_forward_hook(hook))
        yield
    finally:
        for h in handles:
            h.remove()


def answer_prob(model, spec, enc, neurons=(), factor: float = 1.0) -> tuple[float, bool]:
    """(P(gold answer), all answer tokens are the argmax) for an encoded query, optionally with
    `neurons` scaled by `factor` at the answer positions."""
    with modified_neurons(model, spec, neurons, enc.mask_positions, factor):
        tp = mask_token_probs(model, spec, enc.input_ids, enc.attention_mask,
                              enc.mask_positions, enc.target_ids)
    return float(np.prod(tp.probs)), tp.argmax_ids == list(enc.target_ids)


def change_rate(before: float, after: float) -> float:
    """Relative change in answer probability, (after - before) / before (Cao et al. Fig 5)."""
    return (after - before) / before if before > 0 else float("nan")


def random_layer_matched(neurons, n_neurons: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Same count and same layers as `neurons`, random indices (never one of the originals)."""
    taken = {(int(l), int(i)) for l, i in neurons}
    out = []
    for layer, _ in neurons:
        while True:
            cand = (int(layer), int(rng.integers(0, n_neurons)))
            if cand not in taken:
                taken.add(cand)
                out.append(cand)
                break
    return out


def make_encoder(model, tokenizer, spec):
    """The attribution pipeline's own query formatting (SAIG.build_inputs: one [MASK] per answer
    token), without loading a second copy of the model."""
    from .attribution import SAIG

    saig = SAIG.__new__(SAIG)
    saig.family, saig.tokenizer, saig.spec = "bert", tokenizer, spec
    saig.device = next(model.parameters()).device
    return saig.build_inputs


def first_usable(encode, record: dict):
    """(query index, encoded) for the first query that can be formatted, else (None, None).
    Query 0 is the mLAMA template, so it is used whenever it works."""
    for i, q in enumerate(record["queries"]):
        enc, _ = encode(q, record["answer"])
        if enc is not None:
            return i, enc
    return None, None
