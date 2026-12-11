"""Compare the model-derived language tree to the reference trees.

  cophenetic_correlation   model tree vs a reference distance (or reference tree)
  robinson_foulds          model tree vs the Glottolog tree (clades / splits)
  mantel, partial_mantel   model distance matrix vs genealogical / typological / script distances
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet
from scipy.spatial.distance import squareform
from scipy.stats import pearsonr, rankdata, spearmanr

from .significance import perm_pvalue, permute_matrix


# ------------------------------------------------------ cophenetic correlation
def cophenetic_matrix(z: np.ndarray) -> np.ndarray:
    """Square matrix of tree distances (height of the lowest common ancestor)."""
    return squareform(cophenet(z))


def _upper(a: np.ndarray) -> np.ndarray:
    return a[np.triu_indices_from(a, k=1)]


def cophenetic_correlation(z: np.ndarray, reference: pd.DataFrame | np.ndarray,
                           method: str = "pearson") -> float:
    """Correlation between the model tree's cophenetic distances and a reference distance matrix
    in the same language order (e.g. genealogical distance from the Glottolog tree)."""
    ref = reference.to_numpy(dtype=float) if isinstance(reference, pd.DataFrame) else np.asarray(reference)
    a, b = _upper(cophenetic_matrix(z)), _upper(ref)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(pearsonr(a, b)[0] if method == "pearson" else spearmanr(a, b)[0])


# ----------------------------------------------------------- Robinson-Foulds
def linkage_clades(z: np.ndarray, labels: list[str]) -> set[frozenset]:
    """Non-trivial clades (2..n-1 leaves) of a rooted scipy linkage tree."""
    n = len(labels)
    members = {i: frozenset([labels[i]]) for i in range(n)}
    clades = set()
    for k, (a, b, _, _) in enumerate(z):
        m = members[int(a)] | members[int(b)]
        members[n + k] = m
        if 2 <= len(m) < n:
            clades.add(m)
    return clades


def lineage_clades(lineages: dict[str, list[str]]) -> set[frozenset]:
    """Non-trivial clades of the (multifurcating) Glottolog tree: every internal node of the
    lineages, excluding the virtual root and single-leaf nodes."""
    langs = list(lineages)
    nodes: dict[tuple, set] = {}
    for l, lin in lineages.items():
        for k in range(1, len(lin)):          # internal prefixes; the last element is the leaf
            nodes.setdefault(tuple(lin[:k]), set()).add(l)
    n = len(langs)
    return {frozenset(m) for m in nodes.values() if 2 <= len(m) < n}


def _splits(clades: set[frozenset], labels: list[str]) -> set[frozenset]:
    """Unrooted splits: each clade is stored as the side that does not contain labels[0]."""
    ref = labels[0]
    allset = frozenset(labels)
    out = set()
    for c in clades:
        side = allset - c if ref in c else c
        if 2 <= len(side) <= len(labels) - 2:
            out.add(frozenset(side))
    return out


def robinson_foulds(z: np.ndarray, labels: list[str], reference_lineages: dict[str, list[str]],
                    rooted: bool = False) -> dict:
    """Robinson-Foulds distance between the model tree and the Glottolog tree.

    rooted=False compares unrooted splits (standard RF); rooted=True compares rooted clades.
    The model tree is binary and Glottolog is multifurcating, so the minimum achievable value is
    above 0. `normalized` is rf / (n_model + n_reference), 0 = same, 1 = no shared clade; report
    it together with the two tree sizes.
    """
    ref = {l: reference_lineages[l] for l in labels}
    a, b = linkage_clades(z, labels), lineage_clades(ref)
    if not rooted:
        a, b = _splits(a, labels), _splits(b, labels)
    rf = len(a ^ b)
    denom = len(a) + len(b)
    return {"rf": rf, "normalized": rf / denom if denom else 0.0, "n_model": len(a),
            "n_reference": len(b), "shared": len(a & b), "rooted": rooted}


# ------------------------------------------------------------ Mantel tests
def _corr(x: np.ndarray, y: np.ndarray, method: str) -> float:
    if method == "spearman":
        x, y = rankdata(x), rankdata(y)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _as_array(d) -> np.ndarray:
    return d.to_numpy(dtype=float) if isinstance(d, pd.DataFrame) else np.asarray(d, dtype=float)


def mantel(x, y, n_perm: int = 9999, method: str = "spearman", alternative: str = "greater",
           seed: int = 0) -> dict:
    """Mantel test: correlation of the upper triangles of two distance matrices, with a p-value
    from permuting the language labels of x."""
    xa, ya = _as_array(x), _as_array(y)
    if xa.shape != ya.shape:
        raise ValueError("matrices must have the same shape (same languages, same order)")
    obs = _corr(_upper(xa), _upper(ya), method)
    rng = np.random.default_rng(seed)
    yu = _upper(ya)
    null = np.array([_corr(_upper(permute_matrix(xa, rng.permutation(xa.shape[0]))), yu, method)
                     for _ in range(n_perm)])
    null = null[~np.isnan(null)]
    return {"r": obs, "p": perm_pvalue(obs, null, alternative), "n_perm": n_perm, "method": method}


def _residual(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Residuals of y after least-squares regression on the columns of z (plus intercept)."""
    design = np.column_stack([np.ones(len(y)), z])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta


def partial_mantel(x, y, controls, n_perm: int = 9999, method: str = "spearman",
                   alternative: str = "greater", seed: int = 0) -> dict:
    """Partial Mantel test: correlation of x and y after removing the linear effect of one or more
    control matrices (a single matrix or a list), p-value from permuting the labels of x
    (permutation of raw data, recomputing the residuals each time)."""
    xa, ya = _as_array(x), _as_array(y)
    ctrls = [_as_array(c) for c in (controls if isinstance(controls, (list, tuple)) else [controls])]
    yu = _upper(ya)
    zu = np.column_stack([_upper(c) for c in ctrls])
    if method == "spearman":
        yu, zu = rankdata(yu), np.column_stack([rankdata(c) for c in zu.T])
    ry = _residual(yu, zu)

    def stat(xmat: np.ndarray) -> float:
        xu = _upper(xmat)
        if method == "spearman":
            xu = rankdata(xu)
        rx = _residual(xu, zu)
        if np.ptp(rx) == 0 or np.ptp(ry) == 0:
            return float("nan")
        return float(np.corrcoef(rx, ry)[0, 1])

    obs = stat(xa)
    rng = np.random.default_rng(seed)
    null = np.array([stat(permute_matrix(xa, rng.permutation(xa.shape[0]))) for _ in range(n_perm)])
    null = null[~np.isnan(null)]
    return {"r": obs, "p": perm_pvalue(obs, null, alternative), "n_perm": n_perm, "method": method,
            "n_controls": zu.shape[1]}
