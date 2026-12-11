import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lakn.analysis import clustering as C  # noqa: E402
from lakn.analysis import distances as D  # noqa: E402
from lakn.analysis import significance as S  # noqa: E402
from lakn.analysis import tree_compare as T  # noqa: E402

LANGS = ["en", "de", "fr", "es", "hi", "ur", "ru", "fi", "et", "hu", "zh", "ja", "ko"]



def make_fake_profiles(langs: list[str], lineages: dict[str, list[str]], dim: int = 200,
                       seed: int = 0, noise: float = 0.5) -> "np.ndarray":
    """(L, D) profiles whose similarity follows the language tree: each node of a language's
    lineage contributes a shared random vector, plus language-specific noise."""
    rng = np.random.default_rng(seed)
    node_vec: dict[tuple, np.ndarray] = {}
    out = np.zeros((len(langs), dim))
    for i, l in enumerate(langs):
        lin = lineages[l]
        for k in range(1, len(lin) + 1):
            key = tuple(lin[:k])
            if key not in node_vec:
                node_vec[key] = rng.normal(size=dim)
            out[i] += node_vec[key]
        out[i] += rng.normal(scale=noise * len(lin), size=dim)
    return out

def test_genealogical_distance_properties():
    g = D.check_distance_matrix(D.genealogical_distance(LANGS))
    assert g.loc["en", "de"] < g.loc["en", "fr"] < g.loc["en", "fi"]
    assert g.loc["fi", "et"] < g.loc["fi", "hu"] < g.loc["fi", "zh"]
    assert g.loc["en", "fi"] == 1.0 and g.loc["en", "zh"] == 1.0


def test_typological_distance_uses_pairwise_known_features():
    feats = pd.DataFrame({"f1": [0, 0, 1], "f2": [1, np.nan, 0], "f3": [0, 1, 1]},
                         index=["a", "b", "c"], dtype=float)
    d = D.typological_distance(["a", "b", "c"], feats)
    assert d.loc["a", "b"] == 0.5          # f1 same, f3 differs; f2 unknown for b
    assert d.loc["a", "c"] == 1.0 and d.loc["b", "c"] == 0.5


def test_script_distance_reads_token_overlap_table():
    d = D.script_distance(["en", "fr", "zh"], "mGPT")
    D.check_distance_matrix(d)
    assert d.loc["en", "fr"] < d.loc["en", "zh"]


def test_script_label_distance():
    d = D.script_label_distance(["en", "fr", "zh"])
    assert d.loc["en", "fr"] == 0 and d.loc["en", "zh"] == 1


def test_tree_structured_profiles_recover_the_tree():
    lin = D.lineages(LANGS)
    prof = make_fake_profiles(LANGS, lin, seed=1, noise=0.2)
    dist = C.profile_distance(prof, LANGS)
    z = C.cluster(dist)
    gen = D.genealogical_distance(LANGS)
    assert T.cophenetic_correlation(z, gen) > 0.7
    rf = T.robinson_foulds(z, LANGS, lin)
    assert rf["shared"] >= 4 and rf["normalized"] < 0.6
    m = T.mantel(dist, gen, n_perm=499, seed=0)
    assert m["r"] > 0.7 and m["p"] < 0.05


def test_random_profiles_do_not_match_the_tree():
    rng = np.random.default_rng(0)
    dist = C.profile_distance(rng.normal(size=(13, 200)), LANGS)
    m = T.mantel(dist, D.genealogical_distance(LANGS), n_perm=499, seed=0)
    assert abs(m["r"]) < 0.5 and m["p"] > 0.01


def test_partial_mantel_removes_a_confound():
    lin = D.lineages(LANGS)
    gen = D.genealogical_distance(LANGS)
    dist = C.profile_distance(make_fake_profiles(LANGS, lin, seed=2), LANGS)
    out = T.partial_mantel(dist, gen, [D.script_label_distance(LANGS)], n_perm=199, seed=0)
    assert out["r"] > 0.3 and 0 < out["p"] <= 1


def test_rf_identical_trees_is_zero_for_binary_reference():
    lin = {"a": ["X", "a"], "b": ["X", "b"], "c": ["Y", "c"], "d": ["Y", "d"]}
    labels = ["a", "b", "c", "d"]
    dist = pd.DataFrame(np.array([[0, 1, 4, 4], [1, 0, 4, 4], [4, 4, 0, 1], [4, 4, 1, 0]], float),
                        index=labels, columns=labels)
    z = C.cluster(dist)
    assert T.robinson_foulds(z, labels, lin)["rf"] == 0
    assert T.robinson_foulds(z, labels, lin, rooted=True)["rf"] == 0


def test_newick_and_groups():
    labels = ["a", "b", "c"]
    dist = pd.DataFrame([[0, 1, 5], [1, 0, 5], [5, 5, 0]], index=labels, columns=labels, dtype=float)
    z = C.cluster(dist)
    assert C.to_newick(z, labels).endswith(";") and "a" in C.to_newick(z, labels)
    g = C.cut_into_groups(z, labels, 2)
    assert g["a"] == g["b"] != g["c"]


def test_permutation_helpers():
    assert S.perm_pvalue(1.0, np.zeros(9)) == 0.1
    d = np.arange(16.0).reshape(4, 4)
    d = d + d.T
    assert np.allclose(S.permute_matrix(d, np.arange(4)), d)
    res = S.label_shuffle_test(lambda m: m[0, 1], d, n_perm=99)
    assert 0 < res["p"] <= 1


def test_bootstrap_statistic_is_reproducible():
    rng = np.random.default_rng(0)
    fp = rng.normal(size=(30, 5, 20))
    stat = lambda p: float(p.mean())
    a = S.bootstrap_statistic(fp, stat, n_boot=50, seed=1)
    b = S.bootstrap_statistic(fp, stat, n_boot=50, seed=1)
    assert a["ci"] == b["ci"] and a["ci"][0] <= a["observed"] <= a["ci"][1]


# ------------------------------------------------------------------ sharing.py
from lakn.analysis import sharing as SH  # noqa: E402


def test_fact_jaccard_and_distance():
    facts = [{"a": {(0, 1), (0, 2)}, "b": {(0, 1)}, "c": {(1, 5)}},
             {"a": {(0, 1)}, "b": {(0, 1)}}]          # c missing for fact 2
    per = SH.fact_jaccard(facts, ["a", "b", "c"])
    assert per.shape == (2, 3, 3)
    assert per[0, 0, 1] == 0.5 and per[1, 0, 1] == 1.0
    assert np.isnan(per[1, 0, 2])
    d = SH.sharing_distance(per, ["a", "b", "c"])
    assert np.isclose(d.loc["a", "b"], 1 - 0.75)       # mean over the 2 facts
    assert np.isclose(d.loc["a", "c"], 1.0)            # only fact 1 counts
    D.check_distance_matrix(d)


def test_chance_jaccard_is_near_zero_for_small_sets():
    facts = [{"a": {(0, i) for i in range(5)}, "b": {(0, i) for i in range(5)}}] * 20
    assert SH.chance_jaccard(facts, ["a", "b"], n_layers=12, n_neurons=3072) < 0.01


def test_saved_perlang_files_load():
    for tag in SH.MODELS:
        if SH.perlang_path(tag).exists():
            facts, langs = SH.load_perlang(tag)
            assert len(langs) == 13 and len(facts) == 800


# ------------------------------------------------------------------- pairs.py
from lakn.analysis import pairs as P  # noqa: E402


def test_rq1_identical_and_disjoint_sets():
    l7 = {"f1": {(0, 1), (0, 2)}, "f2": {(1, 1)}, "f3": {(2, 2)}}
    same = P.rq1_robustness(l7, dict(l7), n_boot=50)
    assert same["jaccard_mean"] == 1.0 and same["retention_7in13_mean"] == 1.0
    assert same["share_identical"] == 1.0 and same["baseline_jaccard_mean"] == 0.0
    l13 = {"f1": {(0, 1)}, "f2": {(5, 5)}, "f3": set()}
    res = P.rq1_robustness(l7, l13, n_boot=50)
    assert res["n_both_nonempty"] == 2 and res["n_empty_l13"] == 1
    assert np.isclose(res["jaccard_mean"], (0.5 + 0.0) / 2)
    assert np.isclose(res["retention_7in13_mean"], (0.5 + 0.0) / 2)
    assert np.isclose(res["kept_13from7_mean"], (1.0 + 0.0) / 2)


def test_pair_table_ranks_and_controls():
    langs = ["en", "de", "fi"]
    per = np.full((2, 3, 3), np.nan)
    per[:, 0, 1] = per[:, 1, 0] = [0.4, 0.6]   # en-de 0.5
    per[:, 0, 2] = per[:, 2, 0] = [0.1, 0.1]   # en-fi 0.1
    per[:, 1, 2] = per[:, 2, 1] = [0.2, np.nan]  # de-fi 0.2 on one fact
    t = P.pair_table(per, langs, n_boot=50)
    assert list(t["pair"]) == ["en-de", "de-fi", "en-fi"]
    assert P.find_pair(t, "fi", "de")["n_facts"] == 1
    c = P.controls_table(t, {("related", "same script"): [("en", "de")]})
    assert c.iloc[0]["rank_of_78"] == 1


def test_spelling_split_detects_higher_overlap_for_same_spelling():
    langs = ["en", "de"]
    ids = [f"f{i}" for i in range(20)]
    answers = {"en": {f: ("Paris" if i % 2 else "Germany") for i, f in enumerate(ids)},
               "de": {f: ("paris" if i % 2 else "Deutschland") for i, f in enumerate(ids)}}
    per = np.full((20, 2, 2), np.nan)
    per[:, 0, 1] = per[:, 1, 0] = [0.5 if i % 2 else 0.1 for i in range(20)]
    table, summ = P.spelling_split(per, langs, answers, ids, pairs_langs=["en", "de"], n_boot=50)
    assert table.iloc[0]["n_same"] == 10 and np.isclose(summ["mean_difference"], 0.4)
