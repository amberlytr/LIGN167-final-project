# OWNER: 3 (Selection) -- reviewed by 4: the clustering is built on its per-language scores
"""MaTRICE uncertainty quantification and neuron selection (Cao et al. 2024, Eq. 6-13;
Algorithm 1 lines 7-14), the Table II ablations, and our family-level extension.

Works on the raw attribution arrays saved by attribution.py (no GPU needed).
Shapes: T = queries per fact per language, L = languages, Ly = layers, N = neurons per layer.
Input per fact: {lang: array (T_lang, Ly, N)}. T can differ per language (Table I, #Queries).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"


# ============================================================ hyperparameters

@dataclass
class MatriceConfig:
    """All hyperparameters for MaTRICE (Eq. 6-13) in one place."""
    # Eq. 8: s = alpha1 * mean - alpha2 * sqrt(var)
    alpha1: float = 1.0
    alpha2: float = 1.0
    # Eq. 11: S = beta1 * mean - beta2 * sqrt(var)
    beta1: float = 1.0
    beta2: float = 1.0
    # Eq. 12: threshold = tau * max(S)
    tau: float = 0.3
    # Eq. 9 normalization mode: "per_language" or "per_neuron"
    norm_mode: str = "per_language"
    # Whether to skip facts where max(S) <= 0
    skip_nonpositive: bool = True

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "MatriceConfig":
        if path is None:
            path = REPO_ROOT / "configs" / "matrice.yaml"
        path = Path(path)
        if not path.exists():
            log.warning("Config %s not found, using defaults", path)
            return cls()
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw is None:
            return cls()
        params = raw.get("matrice", raw)
        return cls(**{k: v for k, v in params.items() if k in cls.__dataclass_fields__})


# ======================================= Algorithm 1, lines 8-9: across queries
# Eq. 6-8: per-language uncertainty across queries

def across_queries(attrs: np.ndarray, cfg: MatriceConfig) -> np.ndarray:
    """Eq. 6-8: Combine multiple query attributions into a single per-language score.

    Args:
        attrs: array of shape (T, Ly, N) — T query attributions for one fact in one language.
        cfg: MatriceConfig with alpha1, alpha2.

    Returns:
        s: array of shape (Ly, N) — per-language score (Eq. 8).
    """
    # Eq. 7: mean over T queries for each neuron
    mu = attrs.mean(axis=0)  # (Ly, N)
    # Eq. 6: population variance over T queries (ddof=0 as stated in the paper)
    var = attrs.var(axis=0, ddof=0)  # (Ly, N)
    # Eq. 8: s = alpha1 * mu - alpha2 * sqrt(var)
    s = cfg.alpha1 * mu - cfg.alpha2 * np.sqrt(var)  # (Ly, N)
    return s


# ========================================== Algorithm 1, line 10: normalize
# Eq. 9: min-max normalization

def normalize_across_languages(s_stack: np.ndarray, mode: str = "per_language") -> np.ndarray:
    """Eq. 9: min-max normalization.

    Args:
        s_stack: array of shape (L, Ly, N) — per-language scores from Eq. 8, stacked.
        mode: "per_language" — normalize each language so its scores are in [0, 1].
              "per_neuron"  — normalize each neuron across languages to [0, 1].

    Returns:
        s_bar: array of shape (L, Ly, N) — normalized scores.
    """
    if mode == "per_language":
        # Min/max over all neurons within each language.
        # s_stack[l, :, :] is one language's (Ly, N) scores.
        s_min = s_stack.reshape(s_stack.shape[0], -1).min(axis=1)[:, None, None]  # (L, 1, 1)
        s_max = s_stack.reshape(s_stack.shape[0], -1).max(axis=1)[:, None, None]  # (L, 1, 1)
    elif mode == "per_neuron":
        # Min/max over the L languages for each neuron position.
        s_min = s_stack.min(axis=0, keepdims=True)  # (1, Ly, N)
        s_max = s_stack.max(axis=0, keepdims=True)  # (1, Ly, N)
    else:
        raise ValueError(f"Unknown norm_mode: {mode}")

    denom = s_max - s_min
    # When max == min, set result to 0 (all languages have the same score for this neuron).
    s_bar = np.where(denom == 0, 0.0, (s_stack - s_min) / denom)
    return s_bar


# ===================================== Algorithm 1, lines 11-12: across languages
# Eq. 10-11: language-agnostic neuron score

def across_languages(s_bar: np.ndarray, cfg: MatriceConfig) -> np.ndarray:
    """Eq. 10-11: Compute language-agnostic score S from normalized per-language scores.

    Args:
        s_bar: array of shape (L, Ly, N) — normalized per-language scores.
        cfg: MatriceConfig with beta1, beta2.

    Returns:
        S: array of shape (Ly, N) — language-agnostic neuron score.
    """
    # Eq. 10: mean and variance over L languages (ddof=0)
    mu = s_bar.mean(axis=0)  # (Ly, N)
    var = s_bar.var(axis=0, ddof=0)  # (Ly, N)
    # Eq. 11: S = beta1 * mu - beta2 * sqrt(var)
    S = cfg.beta1 * mu - cfg.beta2 * np.sqrt(var)  # (Ly, N)
    return S


# ====================================== Algorithm 1, line 13: select neurons
# Eq. 12-13: dynamic threshold and selection

@dataclass
class NeuronSelection:
    """Result of selecting LAKNs for one fact."""
    fact_id: str
    neurons: list[tuple[int, int]]  # [(layer, neuron), ...] sorted by score descending
    scores: list[float]             # S values for each selected neuron
    threshold: float
    max_S: float
    n_languages: int
    skipped: bool = False
    skip_reason: str = ""


def select_neurons(S: np.ndarray, cfg: MatriceConfig, fact_id: str = "",
                   n_languages: int = 0) -> NeuronSelection:
    """Eq. 12-13: Dynamic threshold and neuron selection.

    Args:
        S: array of shape (Ly, N) — language-agnostic score for one fact.
        cfg: MatriceConfig with tau.
        fact_id: for logging.

    Returns:
        NeuronSelection with the selected (layer, neuron) pairs.
    """
    max_S = float(S.max())

    if max_S <= 0 and cfg.skip_nonpositive:
        return NeuronSelection(
            fact_id=fact_id, neurons=[], scores=[], threshold=0.0, max_S=max_S,
            n_languages=n_languages, skipped=True,
            skip_reason=f"max(S)={max_S:.6f} <= 0, all neurons would pass"
        )

    # Eq. 12: dynamic threshold
    threshold = cfg.tau * max_S

    # Eq. 13: keep neurons with S > threshold
    indices = np.argwhere(S > threshold)  # (K, 2) with [layer, neuron]
    if len(indices) == 0:
        return NeuronSelection(
            fact_id=fact_id, neurons=[], scores=[], threshold=threshold, max_S=max_S,
            n_languages=n_languages
        )

    # Sort by score descending.
    neuron_scores = [float(S[idx[0], idx[1]]) for idx in indices]
    order = np.argsort(neuron_scores)[::-1]
    neurons = [(int(indices[i][0]), int(indices[i][1])) for i in order]
    scores_sorted = [neuron_scores[i] for i in order]

    return NeuronSelection(
        fact_id=fact_id, neurons=neurons, scores=scores_sorted,
        threshold=threshold, max_S=max_S, n_languages=n_languages
    )


# ============================================ Full MaTRICE pipeline for one fact

def matrice_one_fact(attrs_by_lang: dict[str, np.ndarray],
                     cfg: MatriceConfig,
                     fact_id: str = "") -> tuple[NeuronSelection, np.ndarray, np.ndarray]:
    """Algorithm 1, lines 7-14: full MaTRICE pipeline for one fact.

    Args:
        attrs_by_lang: {lang_code: array (T, Ly, N)} — per-query attribution arrays.
        cfg: MatriceConfig.
        fact_id: for logging/results.

    Returns:
        (selection, s_stack, S):
            selection: NeuronSelection result.
            s_stack: array (L, Ly, N) — per-language scores (kept for clustering).
            S: array (Ly, N) — language-agnostic score.
    """
    langs = sorted(attrs_by_lang.keys())
    L = len(langs)

    # Lines 8-9: per-language across-query aggregation (Eq. 6-8)
    s_list = []
    for lang in langs:
        attrs = attrs_by_lang[lang]
        if attrs.ndim == 2:
            # Single query: treat as T=1
            attrs = attrs[np.newaxis, :, :]
        s = across_queries(attrs, cfg)  # (Ly, N)
        s_list.append(s)
    s_stack = np.stack(s_list, axis=0)  # (L, Ly, N)

    # Line 10: normalize (Eq. 9)
    s_bar = normalize_across_languages(s_stack, mode=cfg.norm_mode)  # (L, Ly, N)

    # Lines 11-12: across-language aggregation (Eq. 10-11)
    S = across_languages(s_bar, cfg)  # (Ly, N)

    # Line 13: select neurons (Eq. 12-13)
    selection = select_neurons(S, cfg, fact_id=fact_id, n_languages=L)

    return selection, s_stack, S


# ============================================================ Table II ablations

def matrice_without_uaq(attrs_by_lang: dict[str, np.ndarray],
                        cfg: MatriceConfig, fact_id: str = "",
                        query_index: int = 0) -> tuple[NeuronSelection, np.ndarray]:
    """Table II ablation: w/o UaQ — use only one query per fact.

    Uses query_index=0 (the original mLAMA template) by default.
    """
    single_query = {}
    for lang, attrs in attrs_by_lang.items():
        if attrs.ndim == 2:
            single_query[lang] = attrs[np.newaxis, :, :]
        else:
            idx = min(query_index, attrs.shape[0] - 1)
            single_query[lang] = attrs[idx:idx+1, :, :]  # keep dim: (1, Ly, N)
    sel, s_stack, S = matrice_one_fact(single_query, cfg, fact_id=fact_id)
    return sel, S


def matrice_without_ual(attrs_by_lang: dict[str, np.ndarray],
                        cfg: MatriceConfig, fact_id: str = "") -> tuple[NeuronSelection, np.ndarray]:
    """Table II ablation: w/o UaL — select neurons per language, then intersect.

    Per-language selection uses Eq. 8 score directly with Eq. 12-style threshold per language,
    then we take the intersection of selected neurons across all languages.
    """
    langs = sorted(attrs_by_lang.keys())

    # Compute per-language scores (Eq. 6-8)
    per_lang_selections = {}
    per_lang_S = {}
    for lang in langs:
        attrs = attrs_by_lang[lang]
        if attrs.ndim == 2:
            attrs = attrs[np.newaxis, :, :]
        s = across_queries(attrs, cfg)  # (Ly, N)
        # Select neurons within this language using Eq. 12-13 on s directly.
        sel = select_neurons(s, cfg, fact_id=f"{fact_id}/{lang}", n_languages=1)
        per_lang_selections[lang] = set(sel.neurons)
        per_lang_S[lang] = s

    # Intersection across all languages.
    if not per_lang_selections:
        return NeuronSelection(fact_id=fact_id, neurons=[], scores=[], threshold=0.0,
                               max_S=0.0, n_languages=len(langs)), np.zeros(1)

    intersection = set.intersection(*per_lang_selections.values()) if per_lang_selections else set()

    # Score the intersection neurons by mean s across languages.
    s_stack = np.stack([per_lang_S[l] for l in langs], axis=0)  # (L, Ly, N)
    S_mean = s_stack.mean(axis=0)  # (Ly, N)

    neurons = sorted(intersection, key=lambda n: S_mean[n[0], n[1]], reverse=True)
    scores = [float(S_mean[n[0], n[1]]) for n in neurons]

    return NeuronSelection(
        fact_id=fact_id, neurons=neurons, scores=scores,
        threshold=0.0, max_S=float(S_mean.max()) if S_mean.size > 0 else 0.0,
        n_languages=len(langs)
    ), S_mean


# ============================================================ OUR EXTENSIONS

def matrice_family_ual(attrs_by_lang: dict[str, np.ndarray],
                       lang_to_family: dict[str, str],
                       cfg: MatriceConfig, fact_id: str = "") -> tuple[NeuronSelection, np.ndarray, dict]:
    """Family-level UaL: Apply Eq. 10-11 within each family, then again across families.

    Returns:
        (selection, S, family_S_dict):
            selection: NeuronSelection with family-aware aggregation.
            S: array (Ly, N) — the final across-family score.
            family_S_dict: {family: array (Ly, N)} — per-family scores.
    """
    langs = sorted(attrs_by_lang.keys())

    # Step 1: Compute per-language scores (Eq. 6-8)
    s_by_lang = {}
    for lang in langs:
        attrs = attrs_by_lang[lang]
        if attrs.ndim == 2:
            attrs = attrs[np.newaxis, :, :]
        s_by_lang[lang] = across_queries(attrs, cfg)

    # Step 2: Group languages by family.
    families: dict[str, list[str]] = {}
    for lang in langs:
        fam = lang_to_family.get(lang, "unknown")
        families.setdefault(fam, []).append(lang)

    # Step 3: Within each family, apply Eq. 9-11.
    family_S: dict[str, np.ndarray] = {}
    for fam, fam_langs in families.items():
        if len(fam_langs) == 1:
            # Single language in family — its score IS the family score.
            family_S[fam] = s_by_lang[fam_langs[0]]
        else:
            fam_stack = np.stack([s_by_lang[l] for l in fam_langs], axis=0)
            fam_bar = normalize_across_languages(fam_stack, mode=cfg.norm_mode)
            family_S[fam] = across_languages(fam_bar, cfg)

    # Step 4: Across families, apply Eq. 9-11 again.
    fam_names = sorted(family_S.keys())
    fam_stack = np.stack([family_S[f] for f in fam_names], axis=0)  # (F, Ly, N)

    if len(fam_names) == 1:
        S = fam_stack[0]
    else:
        fam_bar = normalize_across_languages(fam_stack, mode=cfg.norm_mode)
        S = across_languages(fam_bar, cfg)

    # Step 5: Select neurons.
    selection = select_neurons(S, cfg, fact_id=fact_id, n_languages=len(langs))

    return selection, S, family_S


# ============================================ Neuron tiers

def classify_neuron_tiers(neurons: list[tuple[int, int]],
                          per_lang_scores: dict[str, np.ndarray],
                          lang_to_family: dict[str, str],
                          cfg: MatriceConfig) -> dict[str, list[tuple[int, int]]]:
    """Classify selected neurons into tiers: universal, family-shared, language-specific.

    - universal: passes threshold in every family.
    - family-shared: passes threshold in some families but not all.
    - language-specific: passes threshold in only one language.
    """
    langs = sorted(per_lang_scores.keys())
    families: dict[str, list[str]] = {}
    for lang in langs:
        fam = lang_to_family.get(lang, "unknown")
        families.setdefault(fam, []).append(lang)

    tiers = {"universal": [], "family_shared": [], "language_specific": []}

    for neuron in neurons:
        ly, n = neuron
        # Check which languages this neuron is active in.
        active_langs = set()
        for lang in langs:
            s = per_lang_scores[lang]
            max_s = s.max()
            if max_s > 0:
                thresh = cfg.tau * max_s
                if s[ly, n] > thresh:
                    active_langs.add(lang)

        active_families = {lang_to_family.get(l, "unknown") for l in active_langs}

        if active_families == set(families.keys()) and len(active_families) > 1:
            tiers["universal"].append(neuron)
        elif len(active_langs) <= 1:
            tiers["language_specific"].append(neuron)
        else:
            tiers["family_shared"].append(neuron)

    return tiers


# ============================================ Batch processing + I/O

def load_fact_attributions(model_tag: str, fact_id: str,
                           langs: list[str]) -> dict[str, np.ndarray] | None:
    """Load attribution arrays for one fact across all languages.

    Returns None if any language is missing (keeps facts comparable).
    """
    from .attribution import load_attributions
    result = {}
    for lang in langs:
        arr = load_attributions(model_tag, lang, fact_id)
        if arr is None:
            return None
        result[lang] = arr
    return result


def run_matrice(model_tag: str, fact_ids: list[str], langs: list[str],
                cfg: MatriceConfig | None = None,
                lang_to_family: dict[str, str] | None = None) -> dict:
    """Run MaTRICE on all facts, save results.

    Returns:
        summary: {total, processed, skipped_missing, skipped_nonpositive, mean_neurons}.
    """
    if cfg is None:
        cfg = MatriceConfig.from_yaml()

    out_dir = RESULTS_DIR / "neurons" / model_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    stats = {"total": len(fact_ids), "processed": 0, "skipped_missing": 0,
             "skipped_nonpositive": 0, "total_neurons": 0}

    for fid in fact_ids:
        attrs = load_fact_attributions(model_tag, fid, langs)
        if attrs is None:
            stats["skipped_missing"] += 1
            continue

        selection, s_stack, S = matrice_one_fact(attrs, cfg, fact_id=fid)

        if selection.skipped:
            stats["skipped_nonpositive"] += 1
        else:
            stats["total_neurons"] += len(selection.neurons)

        result = {
            "fact_id": fid,
            "neurons": selection.neurons,
            "scores": selection.scores,
            "threshold": selection.threshold,
            "max_S": selection.max_S,
            "n_selected": len(selection.neurons),
            "n_languages": selection.n_languages,
            "skipped": selection.skipped,
            "skip_reason": selection.skip_reason,
        }

        # If family info available, also classify tiers.
        if lang_to_family:
            per_lang_s = {lang: across_queries(attrs[lang] if attrs[lang].ndim == 3
                                               else attrs[lang][np.newaxis], cfg)
                          for lang in langs}
            tiers = classify_neuron_tiers(selection.neurons, per_lang_s, lang_to_family, cfg)
            result["tiers"] = {k: len(v) for k, v in tiers.items()}

        all_results.append(result)
        stats["processed"] += 1

    # Save all results.
    out_path = out_dir / "selections.json"
    out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=1), encoding="utf-8")

    stats["mean_neurons"] = (stats["total_neurons"] / max(stats["processed"] - stats["skipped_nonpositive"], 1))

    return stats
