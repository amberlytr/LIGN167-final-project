import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lakn.matrice import (MatriceConfig, across_languages, across_queries, load_fact_attributions,
                          matrice_one_fact, normalize_across_languages, plain_sum_normalize,
                          run_lakn, run_perlang, select_neurons, summarize_sets)

CFG = MatriceConfig(alpha1=1, alpha2=1, beta1=1, beta2=1, tau=0.3, norm_mode="per_language")


def test_config_yaml_matches_confirmed_values():
    cfg = MatriceConfig.from_yaml()
    assert (cfg.alpha1, cfg.alpha2, cfg.beta1, cfg.beta2, cfg.tau, cfg.norm_mode) == \
        (1.0, 1.0, 1.0, 1.0, 0.3, "per_language")


def test_eq5_plain_sum_divides_by_signed_layer_sum():
    arr = np.array([[[1.0, 3.0], [2.0, -1.0]]])
    out, stats = plain_sum_normalize(arr)
    np.testing.assert_allclose(out, [[[0.25, 0.75], [2.0, -1.0]]])
    assert stats.n_rows == 2 and stats.n_nonpositive == 0


def test_eq5_counts_negative_zero_and_near_zero_denominators():
    arr = np.array([[[1.0, -3.0], [2.0, -2.0], [5.0, -4.99], [1.0, 1.0]]])
    out, stats = plain_sum_normalize(arr)
    np.testing.assert_allclose(out[0, 0], [-0.5, 1.5])
    np.testing.assert_array_equal(out[0, 1], [0.0, 0.0])
    assert stats.as_dict() == {"n_rows": 4, "n_nonpositive": 2, "n_negative": 1, "n_zero": 1,
                               "n_near_zero": 2}


def test_eq5_is_invariant_to_positive_query_scale():
    rng = np.random.default_rng(0)
    arr = rng.random((3, 2, 5))
    a, _ = plain_sum_normalize(arr)
    b, _ = plain_sum_normalize(arr * np.array([2.0, 0.01, 7.0])[:, None, None])
    np.testing.assert_allclose(a, b)


def test_eq6_to_8_population_variance():
    attrs = np.array([[[1.0]], [[3.0]]])
    s = across_queries(attrs, MatriceConfig(alpha1=2, alpha2=0.5))
    assert s[0, 0] == pytest.approx(2 * 2.0 - 0.5 * 1.0)


def test_eq8_single_query_has_zero_variance():
    s = across_queries(np.array([[[4.0, -1.0]]]), CFG)
    np.testing.assert_allclose(s, [[4.0, -1.0]])


def test_eq9_per_neuron_minmax_over_languages():
    s_stack = np.array([[[1.0, 5.0]], [[3.0, 5.0]], [[2.0, 5.0]]])
    s_bar = normalize_across_languages(s_stack, mode="per_neuron")
    np.testing.assert_allclose(s_bar[:, 0, 0], [0.0, 1.0, 0.5])
    np.testing.assert_allclose(s_bar[:, 0, 1], [0.0, 0.0, 0.0])


def test_eq10_11_mean_minus_population_std():
    s_bar = np.array([[[0.0]], [[1.0]], [[1.0]], [[1.0]]])
    S = across_languages(s_bar, MatriceConfig(beta1=1, beta2=1))
    assert S[0, 0] == pytest.approx(0.75 - np.sqrt(0.1875))


def test_eq12_13_strict_threshold():
    S = np.array([[1.0, 0.3, 0.31], [0.0, -2.0, 0.9]])
    sel = select_neurons(S, CFG)
    assert sel.threshold == pytest.approx(0.3)
    assert sel.neurons == [(0, 0), (1, 2), (0, 2)]
    assert sel.empty_reason == ""


@pytest.mark.parametrize("max_s", [0.0, -0.1])
def test_eq13_nonpositive_max_selects_nothing(max_s):
    S = np.array([[max_s, max_s - 1.0]])
    sel = select_neurons(S, CFG)
    assert sel.neurons == []
    assert sel.threshold == pytest.approx(0.3 * max_s)
    assert sel.empty_reason.startswith("max(S)<=0")


def test_matrice_selects_planted_language_agnostic_neuron():
    rng = np.random.default_rng(1)
    attrs = {}
    for lang in ["en", "fr", "zh"]:
        a = rng.normal(0, 0.01, size=(4, 3, 10))
        a[:, 2, 7] += 1.0
        attrs[lang] = a
    attrs["zh"][:, 0, 1] += 1.0
    sel, _, _ = matrice_one_fact(attrs, CFG)
    assert (2, 7) in sel.neurons
    assert (0, 1) not in sel.neurons


def test_matrice_hand_computed_two_languages():
    attrs = {"a": np.array([[[1.0, 0.0]], [[1.0, 0.0]]]),
             "b": np.array([[[2.0, 0.0]], [[0.0, 0.0]]])}
    sel, s_stack, S = matrice_one_fact(attrs, CFG)
    np.testing.assert_allclose(s_stack[:, 0, :], [[1.0, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(S[0], [0.0, 0.0])
    assert sel.neurons == []


def test_summarize_sets_layer_hist_and_median():
    summary = summarize_sets([[[0, 1], [2, 5]], [], [[2, 3]]], n_layers=3)
    assert summary["layer_hist"] == [1, 0, 2]
    assert summary["median_neurons"] == 1.0
    assert (summary["n_nonempty"], summary["n_empty"]) == (2, 1)


def _write_fact(root, lang, fid, arr, scales):
    (root / lang).mkdir(parents=True, exist_ok=True)
    (root / "probabilities" / lang).mkdir(parents=True, exist_ok=True)
    np.save(root / lang / f"{fid}.eq4.npy", arr.astype(np.float16))
    queries = [{"idx": i, "kept": True, "row": i, "scale": s} for i, s in enumerate(scales)]
    (root / "probabilities" / lang / f"{fid}.json").write_text(json.dumps({"queries": queries}))


def test_loader_restores_scale_normalizes_and_marks_missing(tmp_path):
    arr = np.array([[[1.0, 3.0]], [[2.0, 2.0]]])
    _write_fact(tmp_path, "en", "f1", arr, [2.0, 0.5])
    attrs, missing, stats = load_fact_attributions("x", "f1", ["en", "ja"], tag_root=tmp_path)
    assert missing == ["ja"]
    np.testing.assert_allclose(attrs["en"], [[[0.25, 0.75]], [[0.5, 0.5]]])
    assert stats.n_rows == 2


def test_run_lakn_and_perlang_with_a_missing_language(tmp_path):
    rng = np.random.default_rng(2)
    for lang in ["en", "fr", "ja"]:
        for fid in ["f1", "f2"]:
            if lang == "ja" and fid == "f2":
                continue
            a = rng.random((3, 2, 6)) * 0.01
            a[:, 1, 4] += 1.0
            _write_fact(tmp_path, lang, fid, a, [1.0, 1.0, 1.0])
    out = run_lakn("x", ["f1", "f2"], ["en", "fr", "ja"], CFG, tag_root=tmp_path)
    f2 = out["facts"][1]
    assert f2["langs_used"] == ["en", "fr"] and f2["langs_missing"] == ["ja"]
    assert all([1, 4] in f["neurons"] for f in out["facts"])
    assert out["summary"]["n_facts_with_missing_lang"] == 1
    per = run_perlang("x", ["f1", "f2"], ["en", "fr", "ja"], CFG, tag_root=tmp_path)
    assert "ja" not in per["facts"][1]["langs"]
    assert per["summary"]["per_lang"]["ja"]["n_facts"] == 1


def test_eq9_per_language_minmax_within_each_language():
    s_stack = np.array([[[1.0, 3.0], [5.0, 2.0]], [[10.0, 10.0], [10.0, 10.0]]])
    s_bar = normalize_across_languages(s_stack, mode="per_language")
    np.testing.assert_allclose(s_bar[0], [[0.0, 0.5], [1.0, 0.25]])
    np.testing.assert_allclose(s_bar[1], np.zeros((2, 2)))


def test_loader_clips_negative_attributions_before_eq5(tmp_path):
    arr = np.array([[[2.0, -1.0, 2.0]]])
    _write_fact(tmp_path, "en", "f1", arr, [1.0])
    clipped, _, _ = load_fact_attributions("x", "f1", ["en"], tag_root=tmp_path)
    np.testing.assert_allclose(clipped["en"], [[[0.5, 0.0, 0.5]]])
    raw, _, _ = load_fact_attributions("x", "f1", ["en"], tag_root=tmp_path, clip_negative=False)
    np.testing.assert_allclose(raw["en"], [[[2 / 3, -1 / 3, 2 / 3]]])


def test_config_clips_negatives():
    assert MatriceConfig.from_yaml().clip_negative_attr is True


def test_negative_s_clipped_before_eq9():
    from lakn.matrice import matrice_one_fact
    rng = np.random.default_rng(0)
    attrs = {lang: rng.random((3, 2, 4)) for lang in ["en", "fr"]}
    _, s_stack, _ = matrice_one_fact(attrs, MatriceConfig(clip_negative_s=True))
    assert (s_stack >= 0).all()
    _, s_raw, _ = matrice_one_fact(attrs, MatriceConfig(clip_negative_s=False))
    assert (s_raw < 0).any()


def test_config_clips_negative_s():
    assert MatriceConfig.from_yaml().clip_negative_s is True


def test_loader_finds_facts_in_second_half_of_split_tag(tmp_path, monkeypatch):
    import lakn.matrice as m
    monkeypatch.setattr(m, "OFFLOAD_DIR", tmp_path)
    _write_fact(tmp_path / "mgpt_amig_geo", "en", "a", np.array([[[1.0, 1.0]]]), [1.0])
    _write_fact(tmp_path / "mgpt_amig_geo_b", "en", "b", np.array([[[3.0, 1.0]]]), [1.0])
    got_a, missing_a, _ = load_fact_attributions("mgpt_amig_geo", "a", ["en"])
    got_b, missing_b, _ = load_fact_attributions("mgpt_amig_geo", "b", ["en"])
    assert not missing_a and not missing_b
    np.testing.assert_allclose(got_b["en"], [[[0.75, 0.25]]])
