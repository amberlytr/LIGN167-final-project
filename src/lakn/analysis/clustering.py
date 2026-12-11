"""Hierarchical clustering of languages on their knowledge-sharing profiles.

The main analysis (scripts/06_phylogeny.py) clusters on neuron-set overlap distances from
sharing.py; `profile_distance` is kept for profile vectors (L, D) if raw arrays are available.

Choices (justify in the paper):
  metric   "correlation" (1 - Pearson r of the flattened profiles; ignores a language's overall
           score scale, which differs with how well the model knows the language),
           "cosine", or "euclidean".
  linkage  "average" (UPGMA), the standard choice for trees from distance matrices; it assumes
           roughly equal rates, which is also what Glottolog-style distances assume. "complete"
           and "single" are available for a robustness check. Ward is not offered: it needs
           Euclidean distances and would not be comparable across metrics.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist, squareform

REPO_ROOT = Path(__file__).resolve().parents[3]
NEURON_DIR = REPO_ROOT / "results" / "neurons"

METRICS = ("correlation", "cosine", "euclidean")
LINKAGES = ("average", "complete", "single")


# ------------------------------------------------------------------ profiles
def flatten_profiles(profiles: np.ndarray) -> np.ndarray:
    return profiles.reshape(profiles.shape[0], -1).astype(np.float64)


def profile_distance(profiles: np.ndarray, langs: list[str], metric: str = "correlation") -> pd.DataFrame:
    """Square distance matrix between language profiles (L, Ly, N) or (L, D)."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    x = flatten_profiles(profiles) if profiles.ndim > 2 else profiles.astype(np.float64)
    if x.shape[0] != len(langs):
        raise ValueError("number of profiles != number of languages")
    d = squareform(pdist(x, metric=metric))
    d = np.nan_to_num(d, nan=0.0)  # a constant profile has undefined correlation
    np.fill_diagonal(d, 0.0)
    return pd.DataFrame(d, index=langs, columns=langs)


# ---------------------------------------------------------------- clustering
def cluster(dist: pd.DataFrame, method: str = "average") -> np.ndarray:
    """scipy linkage matrix for a square distance DataFrame."""
    if method not in LINKAGES:
        raise ValueError(f"method must be one of {LINKAGES}")
    a = dist.to_numpy(dtype=float)
    return linkage(a[np.triu_indices_from(a, k=1)], method=method)


def leaf_order(z: np.ndarray) -> list[int]:
    return [int(i) for i in leaves_list(z)]


def to_newick(z: np.ndarray, labels: list[str]) -> str:
    """Newick string of a scipy linkage matrix (branch lengths = height differences)."""
    n = len(labels)
    height = {i: 0.0 for i in range(n)}
    text = {i: labels[i] for i in range(n)}
    for k, (a, b, h, _) in enumerate(z):
        a, b = int(a), int(b)
        text[n + k] = f"({text[a]}:{h - height[a]:.6g},{text[b]}:{h - height[b]:.6g})"
        height[n + k] = float(h)
    return text[n + len(z) - 1] + ";"


def cut_into_groups(z: np.ndarray, labels: list[str], k: int) -> dict[str, int]:
    """Assign each language to one of k flat clusters."""
    from scipy.cluster.hierarchy import fcluster

    ids = fcluster(z, t=k, criterion="maxclust")
    return {l: int(c) for l, c in zip(labels, ids)}
