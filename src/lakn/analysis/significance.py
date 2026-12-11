"""Chance baselines: permutation tests and bootstrap over facts."""
from __future__ import annotations

from typing import Callable

import numpy as np


# ------------------------------------------------------------- permutation
def permute_matrix(d: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Relabel the languages of a square matrix: rows and columns permuted together."""
    return d[np.ix_(perm, perm)]


def perm_pvalue(observed: float, null: np.ndarray, alternative: str = "greater") -> float:
    """Permutation p-value with the +1 correction (never exactly 0)."""
    null = np.asarray(null, dtype=float)
    if alternative == "greater":
        hits = np.sum(null >= observed)
    elif alternative == "less":
        hits = np.sum(null <= observed)
    elif alternative == "two-sided":
        hits = np.sum(np.abs(null) >= abs(observed))
    else:
        raise ValueError(f"unknown alternative {alternative!r}")
    return float((hits + 1) / (len(null) + 1))


def label_shuffle_null(stat: Callable[[np.ndarray], float], d: np.ndarray, n_perm: int = 9999,
                       seed: int = 0) -> np.ndarray:
    """Null distribution of stat(D') where D' is D with the language labels shuffled."""
    rng = np.random.default_rng(seed)
    n = d.shape[0]
    return np.array([stat(permute_matrix(d, rng.permutation(n))) for _ in range(n_perm)])


def label_shuffle_test(stat: Callable[[np.ndarray], float], d: np.ndarray, n_perm: int = 9999,
                       seed: int = 0, alternative: str = "greater") -> dict:
    """Shuffle language labels n_perm times and compare the observed statistic with the null."""
    obs = float(stat(d))
    null = label_shuffle_null(stat, d, n_perm, seed)
    return {"observed": obs, "p": perm_pvalue(obs, null, alternative), "null_mean": float(null.mean()),
            "null_sd": float(null.std()), "n_perm": n_perm}


# --------------------------------------------------------------- bootstrap
def bootstrap_statistic(fact_profiles: np.ndarray, stat: Callable[[np.ndarray], float],
                        n_boot: int = 1000, seed: int = 0, ci: float = 0.95) -> dict:
    """Bootstrap over facts.

    fact_profiles: (F, L, D), one language-profile matrix per fact. Each replicate resamples the
    F facts with replacement, averages them into an (L, D) profile and computes stat(profile).
    Returns the observed value, the replicates, mean, sd and a percentile interval.
    """
    rng = np.random.default_rng(seed)
    f = fact_profiles.shape[0]
    obs = float(stat(fact_profiles.mean(axis=0)))
    reps = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, f, size=f)
        reps[b] = stat(fact_profiles[idx].mean(axis=0))
    lo, hi = np.percentile(reps, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return {"observed": obs, "mean": float(reps.mean()), "sd": float(reps.std()),
            "ci": (float(lo), float(hi)), "replicates": reps}
