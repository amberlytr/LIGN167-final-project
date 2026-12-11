import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lakn.batched_ig import (  # noqa: E402
    eq4_attribution,
    eq4_attribution_per_token_baselines,
    mask_token_probs,
)
from lakn.reference_ig import naive_eq4, naive_eq4_per_token_baselines  # noqa: E402

MASK_ID = 4


class TinySpec:
    def __init__(self, model):
        self.n_layers = len(model.bert.encoder.layer)
        self.mask_id = MASK_ID

    def ff_module(self, model, layer):
        return model.bert.encoder.layer[layer].intermediate


@pytest.fixture(scope="module")
def tiny():
    from transformers import BertConfig, BertForMaskedLM

    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=2,
                     num_attention_heads=2, intermediate_size=32,
                     max_position_embeddings=32, initializer_range=0.5)
    model = BertForMaskedLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ids = torch.tensor([[1, 7, 4, 4, 9, 12, 2]])
    attn = torch.ones_like(ids)
    return model, TinySpec(model), ids, attn


MASK_POSITIONS = [2, 3]
TARGET_IDS = [5, 6]
BASE_POSITIONS = [1, 4, 5]


def assert_close_scaled(actual, expected, rel=1e-3):
    scale = float(expected.abs().max())
    assert scale > 0, "reference is all zeros; test would be vacuous"
    torch.testing.assert_close(actual, expected, rtol=0, atol=rel * scale)


def test_eq4_matches_naive_reference(tiny):
    model, spec, ids, attn = tiny
    res = eq4_attribution(model, spec, ids, attn, MASK_POSITIONS, TARGET_IDS,
                          BASE_POSITIONS, steps=4, row_chunk=3)
    ref_tok, ref_mean = naive_eq4(model, spec, ids, attn, MASK_POSITIONS, TARGET_IDS,
                                  BASE_POSITIONS, steps=4)
    assert res.per_token.shape == (2, 2, 32)
    assert res.eq4.shape == (2, 32)
    assert_close_scaled(res.per_token, ref_tok)
    assert_close_scaled(res.eq4, ref_mean)


def test_eq4_independent_of_row_chunk(tiny):
    model, spec, ids, attn = tiny
    small = eq4_attribution(model, spec, ids, attn, MASK_POSITIONS, TARGET_IDS,
                            BASE_POSITIONS, steps=4, row_chunk=1)
    big = eq4_attribution(model, spec, ids, attn, MASK_POSITIONS, TARGET_IDS,
                          BASE_POSITIONS, steps=4, row_chunk=1000)
    assert_close_scaled(small.eq4, big.eq4, rel=1e-5)


def test_per_token_matches_naive_reference(tiny):
    model, spec, ids, attn = tiny
    res = eq4_attribution_per_token_baselines(model, spec, ids, attn, MASK_POSITIONS, TARGET_IDS,
                                              BASE_POSITIONS, steps=4, row_chunk=3)
    ref_tok, ref_mean = naive_eq4_per_token_baselines(model, spec, ids, attn, MASK_POSITIONS,
                                                      TARGET_IDS, BASE_POSITIONS, steps=4)
    assert_close_scaled(res.per_token, ref_tok)
    assert_close_scaled(res.eq4, ref_mean)


def test_per_token_independent_of_row_chunk(tiny):
    model, spec, ids, attn = tiny
    small = eq4_attribution_per_token_baselines(model, spec, ids, attn, MASK_POSITIONS,
                                                TARGET_IDS, BASE_POSITIONS, steps=4, row_chunk=1)
    big = eq4_attribution_per_token_baselines(model, spec, ids, attn, MASK_POSITIONS,
                                              TARGET_IDS, BASE_POSITIONS, steps=4, row_chunk=1000)
    assert_close_scaled(small.eq4, big.eq4, rel=1e-5)
    assert_close_scaled(small.per_token, big.per_token, rel=1e-5)


def test_per_token_differs_from_mean_baseline(tiny):
    model, spec, ids, attn = tiny
    exact = eq4_attribution_per_token_baselines(model, spec, ids, attn, MASK_POSITIONS,
                                                TARGET_IDS, BASE_POSITIONS, steps=4)
    mean_bl = eq4_attribution(model, spec, ids, attn, MASK_POSITIONS, TARGET_IDS,
                              BASE_POSITIONS, steps=4)
    scale = float(exact.eq4.abs().max())
    assert scale > 0
    assert float((exact.eq4 - mean_bl.eq4).abs().max()) > 1e-3 * scale


def test_per_token_shapes(tiny):
    model, spec, ids, attn = tiny
    res = eq4_attribution_per_token_baselines(model, spec, ids, attn, MASK_POSITIONS, TARGET_IDS,
                                              BASE_POSITIONS, steps=4)
    assert res.per_token.shape == (2, 2, 32)
    assert res.eq4.shape == (2, 32)


def test_mask_token_probs_matches_full_logits(tiny):
    model, spec, ids, attn = tiny
    res = mask_token_probs(model, spec, ids, attn, MASK_POSITIONS, TARGET_IDS)
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=attn).logits[0]
    probs = torch.softmax(logits, dim=-1)
    for i, (pos, tgt) in enumerate(zip(MASK_POSITIONS, TARGET_IDS)):
        assert res.probs[i] == pytest.approx(float(probs[pos, tgt]), rel=1e-5)
        assert res.argmax_ids[i] == int(probs[pos].argmax())


@pytest.mark.parametrize("bad", [
    dict(mask_positions=[2], target_ids=[5, 6]),
    dict(base_positions=[]),
    dict(steps=0),
])
def test_rejects_bad_inputs(tiny, bad):
    model, spec, ids, attn = tiny
    kwargs = dict(mask_positions=MASK_POSITIONS, target_ids=TARGET_IDS,
                  base_positions=BASE_POSITIONS, steps=4)
    kwargs.update(bad)
    with pytest.raises(ValueError):
        eq4_attribution(model, spec, ids, attn, **kwargs)
