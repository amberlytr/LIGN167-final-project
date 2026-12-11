"""Tests for src/lakn/manipulate.py and scripts/09_manipulate.py on a tiny random BERT (no download)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn import manipulate as M  # noqa: E402
from lakn.models import ModelSpec  # noqa: E402

WORDS = ["paris", "is", "the", "capital", "of", "france", "berlin", "germany", "city", "a", "."]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    vocab = tmp_path_factory.mktemp("tok") / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS))
    tok = transformers.BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    cfg = transformers.BertConfig(vocab_size=len(WORDS) + 5, hidden_size=32, num_hidden_layers=3,
                                  num_attention_heads=2, intermediate_size=16,
                                  max_position_embeddings=64)
    torch.manual_seed(0)
    model = transformers.BertForMaskedLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    spec = ModelSpec(name="tiny", tag="mbert", n_layers=3, n_neurons=16, pad_id=tok.pad_token_id,
                     mask_id=tok.mask_token_id, cls_id=tok.cls_token_id, sep_id=tok.sep_token_id)
    return model, tok, spec


def _encode(tiny, query="[Y] is the capital of france .", answer="paris"):
    model, tok, spec = tiny
    enc, reason = M.make_encoder(model, tok, spec)(query, answer)
    assert reason is None
    return enc


def test_encoder_uses_one_mask_per_answer_token(tiny):
    enc = _encode(tiny, answer="paris berlin")
    assert len(enc.mask_positions) == 2 == len(enc.target_ids)


def test_identity_and_empty_sets_do_not_change_probability(tiny):
    model, _, spec = tiny
    enc = _encode(tiny)
    p0, _ = M.answer_prob(model, spec, enc)
    assert np.isclose(M.answer_prob(model, spec, enc, [(1, 3), (2, 5)], 1.0)[0], p0)
    assert np.isclose(M.answer_prob(model, spec, enc, [], 0.0)[0], p0)
    assert not np.isclose(M.answer_prob(model, spec, enc, [(0, i) for i in range(16)], 0.0)[0], p0)


def test_only_chosen_neurons_at_answer_positions_change(tiny):
    model, _, spec = tiny
    enc = _encode(tiny)
    seen = {}

    def capture(module, inputs):   # what the next sublayer actually receives
        seen["out"] = inputs[0].detach().clone()

    def run(neurons, factor):
        h = model.bert.encoder.layer[1].output.dense.register_forward_pre_hook(capture)
        try:
            M.answer_prob(model, spec, enc, neurons, factor)
        finally:
            h.remove()
        return seen["out"][0]

    before = run([], 1.0)
    after = run([(1, 3), (1, 7)], 0.0)
    pos = enc.mask_positions[0]
    assert torch.all(after[pos, [3, 7]] == 0)
    changed = (after != before)
    changed[pos, [3, 7]] = False
    assert not changed.any()            # nothing else in layer 1 moved
    doubled = run([(1, 3)], 2.0)
    assert torch.isclose(doubled[pos, 3], 2 * before[pos, 3])


def test_hooks_are_removed_even_after_an_error(tiny):
    model, _, spec = tiny
    with pytest.raises(RuntimeError):
        with M.modified_neurons(model, spec, [(0, 1)], [1], 0.0):
            raise RuntimeError
    assert all(len(spec.ff_module(model, l)._forward_hooks) == 0 for l in range(3))


def test_random_layer_matched():
    rng = np.random.default_rng(0)
    src = [(0, 1), (0, 2), (5, 9)]
    r = M.random_layer_matched(src, 3072, rng)
    assert [l for l, _ in r] == [0, 0, 5] and not set(r) & set(src) and len(set(r)) == 3


def test_script_runs_end_to_end_on_real_facts(tiny):
    spec_ = importlib.util.spec_from_file_location("m09", REPO / "scripts" / "09_manipulate.py")
    m09 = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(m09)
    model, tok, spec = tiny
    from lakn.data.records import read_records

    ids = [r["fact_id"] for r in read_records("en", 2)[:3]]
    ours = {f: [(0, 1), (2, 4)] for f in ids}
    own = {f: {l: [(1, 2)] for l in ["en", "hi", "ur", "zh", "ja"]} for f in ids}
    df = m09.run(model, tok, spec, ids, ours, own, ["en", "hi", "ur", "zh", "ja", "fi"], seed=0)
    assert set(df.experiment) >= {"fig5", "cross"}
    f5, f5_paired, f6, cr = m09.summarize(df, seed=0)
    assert set(f5.method) == {"ours", "en_only", "en_only_topk", "random"} and len(cr) == 8
    assert {"all"} <= set(f5_paired.lang)
    assert (df[df.experiment == "fig5"].groupby(["lang", "method", "mode"]).size() == 3).all()
