import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lakn.gpt_ig import gpt_eq4_attribution, gpt_mask_free_prob  # noqa: E402

PREFIX = [5, 7, 9, 11, 13]
ANSWERS = {1: [17], 2: [17, 23]}


class TinySpec:
    n_layers = 2
    n_neurons = 32
    eos_id = 0
    pad_id = 0

    def ff_module(self, model, layer):
        return model.transformer.h[layer].mlp.act


@pytest.fixture(scope="module")
def tiny():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=50, n_embd=16, n_layer=2, n_head=2, n_inner=32,
                     n_positions=64, initializer_range=0.5)
    model = GPT2LMHeadModel(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, TinySpec()


def naive_gpt(model, spec, prefix_ids, answer_ids, steps, baseline):
    """Full-forward reference. Returns (per_token (k,L,N), eq4 (L,N))."""
    p, k, n_layers = len(prefix_ids), len(answer_ids), spec.n_layers
    joint = list(prefix_ids) + list(answer_ids)
    positions = [p - 1 + i for i in range(k)]

    def run_acts(ids):
        acts = {}
        handles = [
            spec.ff_module(model, l).register_forward_hook(
                lambda mod, inp, out, l=l: acts.__setitem__(l, out.detach().clone()))
            for l in range(n_layers)
        ]
        try:
            with torch.no_grad():
                model(input_ids=torch.tensor([ids]))
        finally:
            for h in handles:
                h.remove()
        return torch.stack([acts[l][0, positions] for l in range(n_layers)])

    def grad_prob(l, i, base_val, alpha, w):
        z = (base_val + alpha * (w[l, i] - base_val)).detach().clone().requires_grad_(True)

        def hook(mod, inp, out):
            out = out.clone()
            out[0, positions[i]] = z
            return out

        h = spec.ff_module(model, l).register_forward_hook(hook)
        try:
            logits = model(input_ids=torch.tensor([joint])).logits[0, positions[i]]
        finally:
            h.remove()
        prob = torch.softmax(logits, dim=-1)[answer_ids[i]]
        return torch.autograd.grad(prob, z)[0]

    w = run_acts(joint)
    b = []
    for j in range(p):
        ids = list(joint)
        ids[j] = spec.eos_id
        b.append(run_acts(ids))
    b = torch.stack(b)
    bbar = b.mean(dim=0)

    per_token = torch.zeros(k, n_layers, spec.n_neurons)
    for i in range(k):
        for l in range(n_layers):
            if baseline == "per_token":
                for j in range(p):
                    G = sum(grad_prob(l, i, b[j, l, i], m / steps, w) for m in range(1, steps + 1))
                    per_token[i, l] += (w[l, i] - b[j, l, i]) * G / steps
            else:
                G = sum(grad_prob(l, i, bbar[l, i], m / steps, w) for m in range(1, steps + 1))
                per_token[i, l] = (w[l, i] - bbar[l, i]) * G / steps
    return per_token, per_token.mean(dim=0)


def assert_close_scaled(actual, expected, rel):
    scale = expected.abs().max().item()
    assert scale > 0, "reference is all zeros"
    err = (actual - expected).abs().max().item()
    assert err <= rel * scale, f"max abs err {err:.3e} exceeds {rel} * {scale:.3e}"


@pytest.mark.parametrize("n_answer", [1, 2])
def test_per_token_matches_naive(tiny, n_answer):
    model, spec = tiny
    answer = ANSWERS[n_answer]
    res = gpt_eq4_attribution(model, spec, PREFIX, answer, steps=4, row_chunk=3,
                              baseline="per_token")
    ref_tok, ref_eq4 = naive_gpt(model, spec, PREFIX, answer, steps=4, baseline="per_token")
    assert_close_scaled(res.eq4, ref_eq4, 1e-3)
    assert_close_scaled(res.per_token, ref_tok, 1e-3)


@pytest.mark.parametrize("n_answer", [1, 2])
def test_mean_matches_naive(tiny, n_answer):
    model, spec = tiny
    answer = ANSWERS[n_answer]
    res = gpt_eq4_attribution(model, spec, PREFIX, answer, steps=4, row_chunk=3, baseline="mean")
    ref_tok, ref_eq4 = naive_gpt(model, spec, PREFIX, answer, steps=4, baseline="mean")
    assert_close_scaled(res.eq4, ref_eq4, 1e-3)
    assert_close_scaled(res.per_token, ref_tok, 1e-3)


@pytest.mark.parametrize("baseline", ["per_token", "mean"])
def test_chunk_invariance(tiny, baseline):
    model, spec = tiny
    small = gpt_eq4_attribution(model, spec, PREFIX, ANSWERS[2], steps=4, row_chunk=1,
                                baseline=baseline)
    large = gpt_eq4_attribution(model, spec, PREFIX, ANSWERS[2], steps=4, row_chunk=1000,
                                baseline=baseline)
    assert_close_scaled(small.eq4, large.eq4, 1e-5)
    assert_close_scaled(small.per_token, large.per_token, 1e-5)


def test_per_token_differs_from_mean(tiny):
    model, spec = tiny
    exact = gpt_eq4_attribution(model, spec, PREFIX, ANSWERS[1], steps=4, baseline="per_token")
    mean = gpt_eq4_attribution(model, spec, PREFIX, ANSWERS[1], steps=4, baseline="mean")
    scale = exact.eq4.abs().max().item()
    assert scale > 0
    assert (exact.eq4 - mean.eq4).abs().max().item() > 1e-3 * scale


def test_two_token_eq4_is_mean_of_per_token(tiny):
    model, spec = tiny
    res = gpt_eq4_attribution(model, spec, PREFIX, ANSWERS[2], steps=4, baseline="per_token")
    assert res.eq4.shape == (2, 32)
    assert res.per_token.shape == (2, 2, 32)
    assert_close_scaled(res.eq4, res.per_token.mean(dim=0), 1e-5)


def test_shapes(tiny):
    model, spec = tiny
    res = gpt_eq4_attribution(model, spec, PREFIX, ANSWERS[1], steps=2)
    assert res.eq4.shape == (2, 32)
    assert res.per_token.shape == (1, 2, 32)
    assert res.eq4.dtype == torch.float32


def test_validation(tiny):
    model, spec = tiny
    with pytest.raises(ValueError):
        gpt_eq4_attribution(model, spec, PREFIX, ANSWERS[1], steps=0)
    with pytest.raises(ValueError):
        gpt_eq4_attribution(model, spec, PREFIX, ANSWERS[1], baseline="bogus")


def test_gpt_prob_matches_softmax(tiny):
    model, spec = tiny
    prob, argmax = gpt_mask_free_prob(model, spec, PREFIX, 17)
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([PREFIX])).logits[0, len(PREFIX) - 1]
    expected = torch.softmax(logits, dim=-1)
    assert abs(prob - expected[17].item()) <= 1e-5 * expected[17].item()
    assert argmax == int(expected.argmax())
