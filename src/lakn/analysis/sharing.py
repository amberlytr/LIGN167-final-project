"""Cross-language neuron sharing from the saved per-language neuron sets (no GPU, no raw arrays).

Input: results/neurons/{tag}_perlang_800.json (written by scripts/04_select.py --mode perlang).
For each fact, every language has its own selected set of [layer, index] neurons. Two languages
"share knowledge" for a fact to the extent their sets overlap, measured by Jaccard overlap.

    sharing distance d(a, b) = 1 - mean over facts of Jaccard(set_a, set_b)

using only facts where both languages have a non-empty set. This is the model-side distance matrix
that scripts/06_phylogeny.py clusters and compares to the reference distances.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
NEURON_DIR = REPO_ROOT / "results" / "neurons"

# main runs (results/replication_choices.md): tag -> display name, number of layers
MODELS = {"mbert_amig": ("mBERT", 12), "mgpt_amig_geo": ("mGPT", 24)}
FACT_SET = "800"


def perlang_path(tag: str, neuron_dir: Path = NEURON_DIR) -> Path:
    return Path(neuron_dir) / f"{tag}_perlang_{FACT_SET}.json"


def lakn_path(tag: str, langs: str = "L13", neuron_dir: Path = NEURON_DIR) -> Path:
    return Path(neuron_dir) / f"{tag}_{langs}_{FACT_SET}.json"


def load_perlang(tag: str, neuron_dir: Path = NEURON_DIR) -> tuple[list[dict[str, set]], list[str]]:
    """Per fact, {lang: set of (layer, index)}; languages missing or empty for a fact are absent."""
    d = json.loads(perlang_path(tag, neuron_dir).read_text(encoding="utf-8"))
    langs = list(d["meta"]["langs"])
    facts = []
    for f in d["facts"]:
        sets = {}
        for l, v in f.get("langs", {}).items():
            ns = v.get("neurons") or []
            if ns:
                sets[l] = {tuple(n) for n in ns}
        facts.append(sets)
    return facts, langs


def jaccard(a: set, b: set) -> float:
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def fact_jaccard(facts: list[dict[str, set]], langs: list[str]) -> np.ndarray:
    """(F, L, L) Jaccard overlap per fact; NaN where either language has no set for that fact."""
    n = len(langs)
    out = np.full((len(facts), n, n), np.nan)
    for k, sets in enumerate(facts):
        for i, a in enumerate(langs):
            if a not in sets:
                continue
            out[k, i, i] = 1.0
            for j in range(i + 1, n):
                b = langs[j]
                if b in sets:
                    out[k, i, j] = out[k, j, i] = jaccard(sets[a], sets[b])
    return out


def sharing_distance(per_fact: np.ndarray, langs: list[str], idx: np.ndarray | None = None) -> pd.DataFrame:
    """1 - mean Jaccard over facts (optionally over the fact indices `idx`, for the bootstrap)."""
    x = per_fact if idx is None else per_fact[idx]
    with np.errstate(invalid="ignore"):
        sim = np.nanmean(x, axis=0)
    d = 1.0 - np.nan_to_num(sim, nan=0.0)
    np.fill_diagonal(d, 0.0)
    return pd.DataFrame(d, index=langs, columns=langs)


def chance_jaccard(facts: list[dict[str, set]], langs: list[str], n_layers: int, n_neurons: int,
                   seed: int = 0) -> float:
    """Mean pairwise Jaccard if each language's set were the same size but drawn at random:
    the floor that the observed overlaps should be read against."""
    rng = np.random.default_rng(seed)
    total = n_layers * n_neurons
    vals = []
    for sets in facts:
        present = [l for l in langs if l in sets]
        rand = {l: set(rng.choice(total, size=len(sets[l]), replace=False).tolist()) for l in present}
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                vals.append(jaccard(rand[a], rand[b]))
    return float(np.mean(vals)) if vals else float("nan")


def set_size_table(tag: str, neuron_dir: Path = NEURON_DIR) -> pd.DataFrame:
    """Per language: facts with a non-empty set, median and mean set size (from the file's summary)."""
    d = json.loads(perlang_path(tag, neuron_dir).read_text(encoding="utf-8"))
    rows = []
    for l, s in d["summary"]["per_lang"].items():
        rows.append({"lang": l, "n_facts": s["n_facts"], "n_nonempty": s["n_nonempty"],
                     "median_neurons": s["median_neurons"], "mean_neurons": s["mean_neurons"]})
    return pd.DataFrame(rows).set_index("lang")


def layer_hist(tag: str, langs: str = "L13", neuron_dir: Path = NEURON_DIR) -> np.ndarray:
    """Count of selected language-agnostic neurons per layer (from the file's summary)."""
    d = json.loads(lakn_path(tag, langs, neuron_dir).read_text(encoding="utf-8"))
    return np.asarray(d["summary"]["layer_hist"], dtype=float)
