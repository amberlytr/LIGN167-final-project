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
    norm_mode: str = "per_language"
    clip_negative_attr: bool = True
    clip_negative_s: bool = True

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
    empty_reason: str = ""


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
    threshold = cfg.tau * max_S
    indices = np.argwhere(S > threshold)
    if len(indices) == 0:
        reason = "max(S)<=0: tau*max(S) >= max(S), Eq 13 selects none" if max_S <= 0 \
            else "no neuron above threshold"
        return NeuronSelection(
            fact_id=fact_id, neurons=[], scores=[], threshold=threshold, max_S=max_S,
            n_languages=n_languages, empty_reason=reason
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
        if cfg.clip_negative_s:
            s = np.clip(s, 0.0, None)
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


# ============================================ Eq. 5 normalization + I/O

NEAR_ZERO_FRAC = 0.01


@dataclass
class DenomStats:
    """Eq. 5 denominators, one per (query, layer) row.

    A denominator counts as near zero when |signed sum| < NEAR_ZERO_FRAC * (sum of |values|):
    the layer's positive and negative attributions nearly cancel, so dividing inflates the row.
    D4: these rows are counted and reported, never switched to another normalization.
    """
    n_rows: int = 0
    n_nonpositive: int = 0
    n_negative: int = 0
    n_zero: int = 0
    n_near_zero: int = 0

    def add(self, other: "DenomStats") -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


def plain_sum_normalize(arr: np.ndarray) -> tuple[np.ndarray, DenomStats]:
    """Eq. 5 (D4, paper-literal): divide each (query, layer) row by its signed sum over the layer.

    arr: (T, Ly, N) with scales already restored. Rows whose sum is exactly 0 become 0.
    """
    arr = np.asarray(arr, dtype=np.float64)
    denom = arr.sum(axis=-1, keepdims=True)
    mass = np.abs(arr).sum(axis=-1, keepdims=True)
    out = np.divide(arr, denom, out=np.zeros_like(arr), where=denom != 0)
    stats = DenomStats(
        n_rows=int(denom.size),
        n_nonpositive=int((denom <= 0).sum()),
        n_negative=int((denom < 0).sum()),
        n_zero=int((denom == 0).sum()),
        n_near_zero=int((np.abs(denom) < NEAR_ZERO_FRAC * mass).sum()),
    )
    return out, stats


OFFLOAD_DIR = REPO_ROOT / "offload"
# the mGPT 800-fact run was written in two halves: facts_400 under mgpt_amig_geo, facts_400b under _b.
TAG_PARTS = {"mgpt_amig_geo": ("mgpt_amig_geo", "mgpt_amig_geo_b")}


def load_fact_attributions(model_tag: str, fact_id: str, langs: list[str],
                           tag_root: Path | None = None, clip_negative: bool = True
                           ) -> tuple[dict[str, np.ndarray], list[str], DenomStats]:
    """Eq. 5-normalized (T, Ly, N) arrays for one fact; languages without an array are left out.

    clip_negative sets negative attributions to 0 before Eq. 5 (khadija, 2026-12-07). The paper does not
    say how negative IG scores are treated, but Eq. 5 (a share of the layer sum) and the Eq. 12 tau*max
    threshold (from Dai et al./AMIG, where knowledge neurons are positive-attribution neurons) presuppose
    non-negative scores. With negatives kept, every reading of Eq. 9 selects nearly all 36,864 neurons;
    a CPU zeroing check confirmed the negative scores are real answer-suppressing neurons.

    Arrays live in offload/<tag>/<lang>/ and their per-query JSON in offload/<tag>/probabilities/<lang>/,
    a layout load_attributions does not resolve on its own. Its roots are pointed at the tag directory
    for the call (model_tag ".") so the loader's scale restoration is reused unchanged.

    Returns (arrays by language, missing languages, denominator stats).
    """
    from . import attribution

    if tag_root is not None:
        roots = [Path(tag_root)]
    else:
        roots = [OFFLOAD_DIR / part for part in TAG_PARTS.get(model_tag, (model_tag,))]
    saved = attribution.ATTR_DIR, attribution.PROB_DIR
    try:
        result, missing, stats = {}, [], DenomStats()
        for lang in langs:
            root = next((r for r in roots if (r / lang / f"{fact_id}.eq4.npy").exists()), roots[0])
            attribution.ATTR_DIR, attribution.PROB_DIR = root, root / "probabilities"
            arr = attribution.load_attributions(".", lang, fact_id, normalize="none")
            if arr is None or arr.shape[0] == 0:
                missing.append(lang)
                continue
            if clip_negative:
                arr = np.clip(arr, 0.0, None)
            arr, s = plain_sum_normalize(arr)
            stats.add(s)
            result[lang] = arr
    finally:
        attribution.ATTR_DIR, attribution.PROB_DIR = saved
    return result, missing, stats


def _selection_record(sel: NeuronSelection) -> dict:
    return {
        "neurons": [list(n) for n in sel.neurons],
        "scores": sel.scores,
        "threshold": sel.threshold,
        "max_S": sel.max_S,
        "n_selected": len(sel.neurons),
        "empty_reason": sel.empty_reason,
    }


def summarize_sets(neuron_lists: list[list], n_layers: int) -> dict:
    """n facts with a non-empty set vs empty, median set size, and the layer histogram."""
    sizes = [len(ns) for ns in neuron_lists]
    hist = np.zeros(n_layers, dtype=np.int64)
    for ns in neuron_lists:
        for layer, _ in ns:
            hist[layer] += 1
    return {
        "n_facts": len(sizes),
        "n_nonempty": sum(1 for s in sizes if s > 0),
        "n_empty": sum(1 for s in sizes if s == 0),
        "median_neurons": float(np.median(sizes)) if sizes else None,
        "mean_neurons": float(np.mean(sizes)) if sizes else None,
        "layer_hist": hist.tolist(),
    }


def run_lakn(model_tag: str, fact_ids: list[str], langs: list[str], cfg: MatriceConfig,
             min_langs: int = 2, tag_root: Path | None = None) -> dict:
    """Algorithm 1 lines 7-14 for every fact. Facts with fewer than min_langs arrays get no set."""
    facts, stats, n_layers = [], DenomStats(), None
    for fid in fact_ids:
        attrs, missing, s = load_fact_attributions(model_tag, fid, langs, tag_root, cfg.clip_negative_attr)
        stats.add(s)
        rec = {"fact_id": fid, "langs_used": sorted(attrs), "langs_missing": missing}
        if len(attrs) < min_langs:
            rec.update(no_data=True, neurons=[], n_selected=0)
        else:
            sel, _, S = matrice_one_fact(attrs, cfg, fact_id=fid)
            n_layers = S.shape[0]
            rec.update(no_data=False, **_selection_record(sel))
        facts.append(rec)
    scored = [f for f in facts if not f["no_data"]]
    summary = summarize_sets([f["neurons"] for f in scored], n_layers or 0)
    summary["n_no_data"] = len(facts) - len(scored)
    summary["n_facts_with_missing_lang"] = sum(1 for f in facts if f["langs_missing"])
    summary["eq5_denominators"] = stats.as_dict()
    return {"summary": summary, "facts": facts}


def run_perlang(model_tag: str, fact_ids: list[str], langs: list[str], cfg: MatriceConfig,
                tag_root: Path | None = None) -> dict:
    """Eq. 12-13 within each language on the Eq. 8 score s (the w/o-UaL selection, no intersection)."""
    facts, stats, n_layers = [], DenomStats(), None
    per_lang_sets: dict[str, list] = {lang: [] for lang in langs}
    for fid in fact_ids:
        attrs, missing, s = load_fact_attributions(model_tag, fid, langs, tag_root, cfg.clip_negative_attr)
        stats.add(s)
        rec = {"fact_id": fid, "langs_missing": missing, "langs": {}}
        for lang, arr in attrs.items():
            score = across_queries(arr, cfg)
            n_layers = score.shape[0]
            sel = select_neurons(score, cfg, fact_id=f"{fid}/{lang}", n_languages=1)
            rec["langs"][lang] = _selection_record(sel) | {"n_queries": int(arr.shape[0])}
            per_lang_sets[lang].append(rec["langs"][lang]["neurons"])
        facts.append(rec)
    summary = {lang: summarize_sets(sets, n_layers or 0) for lang, sets in per_lang_sets.items()}
    return {"summary": {"per_lang": summary, "eq5_denominators": stats.as_dict()}, "facts": facts}
