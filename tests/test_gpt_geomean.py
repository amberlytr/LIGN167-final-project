import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lakn.gpt_ig import gpt_eq4_attribution, gpt_eq4_geomean_attribution  # noqa: E402

PREFIX = [5, 7, 9, 11, 13]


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


def max_abs_diff(a, b):
    return (a - b).abs().max().item()


def test_one_token_matches_current_path(tiny):
    model, spec = tiny
    geo = gpt_eq4_geomean_attribution(model, spec, PREFIX, [17], steps=4, row_chunk=3)
    ref = gpt_eq4_attribution(model, spec, PREFIX, [17], steps=4, row_chunk=3, baseline="mean").eq4
    scale = ref.abs().max().item()
    assert scale > 0, "reference is all zeros"
    assert max_abs_diff(geo.eq4, ref) < 1e-5 * scale


def test_shapes(tiny):
    model, spec = tiny
    res = gpt_eq4_geomean_attribution(model, spec, PREFIX, [17, 23], steps=2)
    assert res.eq4.shape == (2, 32)
    assert res.per_token.shape == (1, 2, 32)
    assert res.eq4.dtype == torch.float32


def test_rows_independent_of_answer_length(tiny):
    model, spec = tiny
    totals = {}
    for answer in ([17], [17, 23], [17, 23, 31]):
        batch_sizes = []
        handle = model.transformer.register_forward_pre_hook(
            lambda mod, args, kwargs: batch_sizes.append(kwargs["input_ids"].shape[0]), with_kwargs=True)
        try:
            res = gpt_eq4_geomean_attribution(model, spec, PREFIX, answer, steps=3, row_chunk=1000)
        finally:
            handle.remove()
        assert res.eq4.shape == (2, 32)
        totals[len(answer)] = sum(batch_sizes)
    assert totals[1] == totals[2] == totals[3]
    assert totals[1] == 1 + len(PREFIX) + 2 * 3


def test_chunk_invariance(tiny):
    model, spec = tiny
    small = gpt_eq4_geomean_attribution(model, spec, PREFIX, [17, 23], steps=4, row_chunk=1)
    large = gpt_eq4_geomean_attribution(model, spec, PREFIX, [17, 23], steps=4, row_chunk=1000)
    scale = large.eq4.abs().max().item()
    assert scale > 0, "reference is all zeros"
    assert max_abs_diff(small.eq4, large.eq4) <= 1e-5 * scale


def test_validation(tiny):
    model, spec = tiny
    with pytest.raises(ValueError):
        gpt_eq4_geomean_attribution(model, spec, PREFIX, [17], steps=0)
