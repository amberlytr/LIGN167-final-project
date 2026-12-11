"""RQ1 robustness (7 vs 13 languages) and pair-level RQ2 checks, from saved neuron sets only.

RQ1   per-fact Jaccard between the 7-language and 13-language LAKN sets of the same fact
      (results/neurons/{tag}_L7_800.json vs {tag}_L13_800.json), retention in both directions,
      a mismatched-fact baseline, and bootstrap 95% CIs over facts.
pairs where each language pair ranks among the 78 pairs by mean per-fact Jaccard of the
      per-language neuron sets (sharing.py), with a bootstrap CI per pair.
2x2   the paper's control pairs (Table 1), one row per pair, grouped by related/script cell.
spell same vs different answer spelling within Latin-script pairs: is a pair's per-fact
      overlap higher on facts whose gold answer is written identically in both languages?
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .sharing import NEURON_DIR, jaccard

# The paper's 2x2 control pairs (Table 1). The script column follows the paper; note that the
# repo's script labels treat zh (Hans) and ja (Jpan) as different scripts.
CONTROL_PAIRS = {
    ("related", "same script"): [("en", "de"), ("fi", "et"), ("fr", "es")],
    ("related", "different script"): [("hi", "ur"), ("en", "ru")],
    ("unrelated", "same script"): [("en", "fi"), ("fr", "hu"), ("zh", "ja")],
    ("unrelated", "different script"): [("en", "zh"), ("hi", "ko")],
}
LATIN = ["en", "fr", "fi", "hu", "de", "es", "et"]


def bootstrap_mean(x: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Percentile 95% CI of the mean of x (NaNs dropped), resampling its entries."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


# ======================================================================== RQ1
def load_lakn_sets(path: Path) -> dict[str, set]:
    """fact_id -> set of (layer, index) LAKNs (empty set when Eq. 13 selected none)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {f["fact_id"]: {tuple(n) for n in (f.get("neurons") or [])} for f in d["facts"]}


def rq1_robustness(l7: dict[str, set], l13: dict[str, set], n_boot: int = 1000, seed: int = 0) -> dict:
    """Compare each fact's 7-language LAKN set with its 13-language set.

    jaccard         |A&B| / |A|B| per fact, over facts where both sets are non-empty
    retention_7in13 share of the 7-language LAKNs still selected with 13 languages
    kept_13from7    share of the 13-language LAKNs that were already selected with 7
    baseline        the same Jaccard with each fact's L7 set paired with a different fact's
                    L13 set (a random derangement): what unrelated facts share by default
    """
    ids = [f for f in l7 if f in l13]
    both = [f for f in ids if l7[f] and l13[f]]
    jac = np.array([jaccard(l7[f], l13[f]) for f in both])
    ret = np.array([len(l7[f] & l13[f]) / len(l7[f]) for f in both])
    kept = np.array([len(l7[f] & l13[f]) / len(l13[f]) for f in both])
    identical = np.mean([l7[f] == l13[f] for f in both]) if both else float("nan")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(both))
    while len(both) > 1 and np.any(perm == np.arange(len(both))):   # no fact paired with itself
        perm = rng.permutation(len(both))
    base = np.array([jaccard(l7[both[i]], l13[both[j]]) for i, j in enumerate(perm)])

    out = {"n_facts": len(ids), "n_both_nonempty": len(both),
           "n_empty_l7": sum(not l7[f] for f in ids), "n_empty_l13": sum(not l13[f] for f in ids),
           "share_identical": float(identical)}
    for name, x in (("jaccard", jac), ("retention_7in13", ret), ("kept_13from7", kept),
                    ("baseline_jaccard", base)):
        lo, hi = bootstrap_mean(x, n_boot, seed)
        out[f"{name}_mean"] = float(x.mean()) if len(x) else float("nan")
        out[f"{name}_ci_low"], out[f"{name}_ci_high"] = lo, hi
    out["jaccard_median"] = float(np.median(jac)) if len(jac) else float("nan")
    return out


# ===================================================================== pairs
def pair_table(per_fact: np.ndarray, langs: list[str], n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """One row per language pair: mean per-fact Jaccard, bootstrap CI over facts, rank (1 = most
    shared of the 78), percentile, and number of facts where both languages had a set."""
    rows = []
    for i, j in combinations(range(len(langs)), 2):
        x = per_fact[:, i, j]
        lo, hi = bootstrap_mean(x, n_boot, seed)
        rows.append({"pair": f"{langs[i]}-{langs[j]}", "a": langs[i], "b": langs[j],
                     "mean_jaccard": float(np.nanmean(x)), "ci_low": lo, "ci_high": hi,
                     "n_facts": int(np.sum(~np.isnan(x)))})
    df = pd.DataFrame(rows)
    df["rank"] = df["mean_jaccard"].rank(ascending=False, method="min").astype(int)
    df["percentile"] = 100 * (1 - (df["rank"] - 1) / len(df))
    return df.sort_values("rank").reset_index(drop=True)


def find_pair(table: pd.DataFrame, a: str, b: str) -> pd.Series:
    m = ((table["a"] == a) & (table["b"] == b)) | ((table["a"] == b) & (table["b"] == a))
    return table[m].iloc[0]


def controls_table(table: pd.DataFrame, controls: dict = CONTROL_PAIRS) -> pd.DataFrame:
    rows = []
    for (rel, script), pairs in controls.items():
        for a, b in pairs:
            r = find_pair(table, a, b)
            rows.append({"relatedness": rel, "script": script, "pair": f"{a}-{b}",
                         "mean_jaccard": r["mean_jaccard"], "ci_low": r["ci_low"],
                         "ci_high": r["ci_high"], "rank_of_78": int(r["rank"])})
    return pd.DataFrame(rows)


# ================================================================== spelling
def normalize_answer(s: str) -> str:
    return " ".join(s.casefold().split())


def spelling_split(per_fact: np.ndarray, langs: list[str], answers: dict[str, dict[str, str]],
                   fact_ids: list[str], pairs_langs: list[str] = LATIN, n_boot: int = 1000,
                   seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Within pairs of `pairs_langs`, split facts by whether the gold answer is spelled the same
    (case-insensitive) in both languages. Returns a per-pair table and a pooled summary.

    The pooled difference is the mean over pairs of (same - different), with a bootstrap CI that
    resamples facts (keeping each fact's observations in all pairs together).
    answers: {lang: {fact_id: answer}}.
    """
    idx = {l: langs.index(l) for l in pairs_langs}
    pairs = list(combinations(pairs_langs, 2))
    same = np.zeros((len(fact_ids), len(pairs)), dtype=bool)
    jac = np.full((len(fact_ids), len(pairs)), np.nan)
    for k, fid in enumerate(fact_ids):
        for p, (a, b) in enumerate(pairs):
            jac[k, p] = per_fact[k, idx[a], idx[b]]
            same[k, p] = normalize_answer(answers[a][fid]) == normalize_answer(answers[b][fid])

    def diff_over_pairs(rows: np.ndarray) -> float:
        d = []
        for p in range(len(pairs)):
            j, s = jac[rows, p], same[rows, p]
            ok = ~np.isnan(j)
            if (ok & s).any() and (ok & ~s).any():
                d.append(j[ok & s].mean() - j[ok & ~s].mean())
        return float(np.mean(d)) if d else float("nan")

    table = []
    for p, (a, b) in enumerate(pairs):
        j, s = jac[:, p], same[:, p]
        ok = ~np.isnan(j)
        table.append({"pair": f"{a}-{b}", "n_same": int((ok & s).sum()), "n_diff": int((ok & ~s).sum()),
                      "jaccard_same": float(j[ok & s].mean()) if (ok & s).any() else float("nan"),
                      "jaccard_diff": float(j[ok & ~s].mean()) if (ok & ~s).any() else float("nan")})
    table = pd.DataFrame(table)
    table["difference"] = table["jaccard_same"] - table["jaccard_diff"]

    rng = np.random.default_rng(seed)
    n = len(fact_ids)
    reps = np.array([diff_over_pairs(rng.integers(0, n, size=n)) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    summary = {"n_pairs": len(pairs), "mean_difference": diff_over_pairs(np.arange(n)),
               "ci_low": float(lo), "ci_high": float(hi),
               "pairs_same_higher": int((table["difference"] > 0).sum()),
               "share_same_spelling": float(same.mean())}
    return table, summary
