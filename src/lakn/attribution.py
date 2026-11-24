# OWNER: 2 (Attribution + compute) -- reviewed by 1: prompt/answer formatting must match the data
"""SAIG knowledge attribution (Cao et al. 2024, Eq. 1-5; Algorithm 1 lines 1-6), wrapping AMIG.

AMIG (third_party/amig, unmodified) already implements most of SAIG:
  - knowledge_neurons/garns.py:scaled_input       per-token <mask>/<eos> baseline sentences (Eq. 3)
  - knowledge_neurons/garns.py:get_scores_for_layer  Riemann-approximated integrated gradients (Eq. 4)
  - knowledge_neurons/knowledge_neurons.py:get_scores  loops get_scores_for_layer over all layers
  - knowledge_neurons/knowledge_neurons.py:_generate   probability of the correct answer (Eq. 1)

Known differences between AMIG and the paper's equations (describe these in the paper's Methods):
  1. AMIG averages the m baseline interpolation paths, then runs IG once. Eq. 4-5 run IG once per
     baseline sentence and sum, which costs m times more.
  2. AMIG multiplies the summed gradients by the neuron's activation; Eq. 4 multiplies by
     (activation - baseline).
  3. AMIG does not apply the per-layer normalization of Eq. 5 (we add it below).

Output: one array per (fact, language) of shape (T queries, n_layers, n_neurons), saved under
results/attributions/{model_tag}/{lang}/{fact_id}.npy, so that everything in matrice.py
(and every ablation) is recomputed from disk without rerunning IG.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
AMIG_DIR = REPO_ROOT / "third_party" / "amig"


def _ensure_amig_path():
    """Add AMIG to sys.path lazily (only when we actually need PyTorch/transformers)."""
    if str(AMIG_DIR) not in sys.path:
        sys.path.insert(0, str(AMIG_DIR))


def _import_amig():
    """Lazy import of AMIG modules (requires transformers, torch)."""
    _ensure_amig_path()
    from knowledge_neurons import garns, initialize_model_and_tokenizer
    from knowledge_neurons import model_type as amig_model_type
    return garns, initialize_model_and_tokenizer, amig_model_type

log = logging.getLogger(__name__)

# Languages whose scripts do not use spaces between words.
# For GPT models, the answer token needs a leading space for space-delimited languages.
_NO_SPACE_LANGUAGES = {"zh", "ja"}

# The placeholder used in our RML-LAMA data files.
_BLANK = "[Y]"


def model_tag(model_name: str) -> str:
    """Short filesystem-safe tag for a model, e.g. 'mbert' or 'mgpt'."""
    if "bert-base-multilingual" in model_name:
        return "mbert"
    if "mGPT" in model_name or "mgpt" in model_name.lower():
        return "mgpt"
    return model_name.replace("/", "_")


class SAIG:
    """Thin wrapper around AMIG's `garns` class for one model."""

    def __init__(self, model_name: str, device: str | None = None, steps: int = 20,
                 batch_size: int = 10):
        garns, initialize_model_and_tokenizer, amig_model_type = _import_amig()
        model, tokenizer = initialize_model_and_tokenizer(model_name)
        self.model_name = model_name
        self.tag = model_tag(model_name)
        self.kn = garns(model, tokenizer, model_type=amig_model_type(model_name), device=device)
        self.is_bert = self.kn.model_type == "bert"

        assert steps % batch_size == 0, "steps must be divisible by batch_size"
        self.steps = steps
        self.batch_size = batch_size

    # ------------------------------------------------------------------ prompts
    def to_amig_prompt(self, query: str, lang: str = "en") -> str | None:
        """Convert one of our cloze queries into the format AMIG's _prepare_inputs expects.

        AMIG expects the blank written as the tokenizer's mask token:
          - BERT: it looks up the position of tokenizer.mask_token_id ("[MASK]" for mBERT).
          - GPT:  it deletes the literal substring "[MASK] ." and predicts the next token,
                  so the blank must be at the END of the query, written exactly "[MASK] .".

        Returns None if the query cannot be converted (e.g. for GPT models when [Y] is
        not sentence-final), so the caller can skip it.
        """
        if _BLANK not in query:
            log.warning("Query has no %s placeholder: %s", _BLANK, query)
            return None

        if self.is_bert:
            # BERT: replace [Y] with [MASK].
            return query.replace(_BLANK, "[MASK]")
        else:
            # GPT: AMIG removes "[MASK] ." from the end and predicts next token.
            # We need [Y] to be at the end of the sentence.
            stripped = query.rstrip()
            # Check if [Y] is (approximately) sentence-final.
            # Allow trailing punctuation after [Y].
            after_blank = stripped.split(_BLANK)[-1].strip()
            # Accept if nothing follows [Y], or only sentence-final punctuation does.
            if after_blank and not all(c in ".!?。！？、。" for c in after_blank):
                # [Y] is not sentence-final — cannot use with GPT.
                return None
            # Remove everything after (and including) [Y], then append "[MASK] ." for AMIG.
            prefix = query.split(_BLANK)[0]
            return prefix + "[MASK] ."

    def to_amig_answer(self, answer: str, lang: str = "en") -> str:
        """Convert the gold answer into what AMIG passes to tokenizer.encode().

        For GPT models with space-delimited languages, prepend a space because
        GPT-2 BPE encodes " Paris" differently from "Paris", and the model predicts
        the version with the leading space.
        """
        if not self.is_bert and lang not in _NO_SPACE_LANGUAGES:
            return " " + answer
        return answer

    # ------------------------------------------------------------- single query
    def answer_probability(self, query: str, answer: str, lang: str = "en") -> dict | None:
        """Eq. 1: probability of the correct answer (also P_before for Eq. 14).

        Returns None if the query cannot be converted for this model type.
        """
        prompt = self.to_amig_prompt(query, lang)
        if prompt is None:
            return None
        target = self.to_amig_answer(answer, lang)
        gt_prob, argmax_prob, argmax_str, _ = self.kn._generate(prompt, target)
        return {"p_correct": gt_prob, "p_argmax": argmax_prob, "argmax": argmax_str,
                "correct": argmax_str.strip() == answer.strip()}

    def attribute_query(self, query: str, answer: str, lang: str = "en",
                        normalize_layers: bool = True) -> np.ndarray | None:
        """Eq. 2-5 for one query. Returns array of shape (n_layers, n_neurons), or None if skipped."""
        prompt = self.to_amig_prompt(query, lang)
        if prompt is None:
            return None
        target = self.to_amig_answer(answer, lang)
        scores = self.kn.get_scores(
            prompt, target,
            batch_size=self.batch_size, steps=self.steps, pbar=False,
        )  # torch tensor (n_layers, n_neurons)
        scores = scores.detach().float().cpu().numpy()
        if normalize_layers:
            scores = layer_normalize(scores)
        return scores


def layer_normalize(scores: np.ndarray) -> np.ndarray:
    """Eq. 5: per-layer normalization.

    Divide each neuron's attribution by the sum of absolute values in its layer.
    We use |·| because IG scores are signed and the raw sum can be near zero.
    When a layer's total is zero, leave the scores as-is (they're all zero).
    """
    layer_sums = np.abs(scores).sum(axis=-1, keepdims=True)
    # Avoid division by zero.
    layer_sums = np.where(layer_sums == 0, 1.0, layer_sums)
    return scores / layer_sums


# ===================================================================== I/O helpers

ATTR_DIR = REPO_ROOT / "results" / "attributions"
PROB_DIR = REPO_ROOT / "results" / "probabilities"


def save_attributions(model_tag: str, lang: str, fact_id: str,
                      scores: np.ndarray, probs: list[dict | None]) -> Path:
    """Save attribution array (T, Ly, N) as float16 and probabilities as JSON."""
    out = ATTR_DIR / model_tag / lang
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{fact_id}.npy"
    np.save(path, scores.astype(np.float16))

    prob_out = PROB_DIR / model_tag / lang
    prob_out.mkdir(parents=True, exist_ok=True)
    prob_path = prob_out / f"{fact_id}.json"
    prob_path.write_text(json.dumps(probs, ensure_ascii=False), encoding="utf-8")
    return path


def load_attributions(model_tag: str, lang: str, fact_id: str) -> np.ndarray | None:
    """Load attribution array (T, Ly, N). Returns None if not found."""
    path = ATTR_DIR / model_tag / lang / f"{fact_id}.npy"
    if path.exists():
        return np.load(path).astype(np.float32)
    return None


def load_probabilities(model_tag: str, lang: str, fact_id: str) -> list[dict] | None:
    """Load probability dicts for a (fact, lang). Returns None if not found."""
    path = PROB_DIR / model_tag / lang / f"{fact_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def attribution_exists(model_tag: str, lang: str, fact_id: str) -> bool:
    """Check whether this (model, lang, fact) has already been attributed (for resuming)."""
    return (ATTR_DIR / model_tag / lang / f"{fact_id}.npy").exists()


# ============================================ Algorithm 1, lines 1-6: attribution loop

def attribute_fact(saig: SAIG, record: dict, normalize_layers: bool = True) -> tuple[np.ndarray, list]:
    """Run IG attribution on all queries for one (fact, language) record.

    Args:
        record: dict with keys {fact_id, relation, lang, subject, answer, queries: [...]}.
        normalize_layers: whether to apply Eq. 5 per-layer normalization.

    Returns:
        (scores, probs):
            scores: np.ndarray of shape (T_valid, n_layers, n_neurons) for the valid queries.
            probs: list of dicts (or None for skipped queries), same length as record["queries"].
    """
    lang = record["lang"]
    answer = record["answer"]
    all_scores = []
    all_probs = []

    for query in record["queries"]:
        prob = saig.answer_probability(query, answer, lang)
        all_probs.append(prob)

        attr = saig.attribute_query(query, answer, lang, normalize_layers=normalize_layers)
        if attr is not None:
            all_scores.append(attr)

    if not all_scores:
        # All queries were skipped (e.g. GPT + non-final [Y]).
        return np.array([]), all_probs

    scores = np.stack(all_scores, axis=0)  # (T_valid, Ly, N)
    return scores, all_probs


def run_attribution(saig: SAIG, records: list[dict], normalize_layers: bool = True,
                    skip_existing: bool = True) -> dict:
    """Run attribution on a list of (fact, language) records. Saves results to disk.

    Returns summary stats: {total, computed, skipped_existing, skipped_no_queries, elapsed_s}.
    """
    stats = {"total": len(records), "computed": 0, "skipped_existing": 0,
             "skipped_no_queries": 0, "elapsed_s": 0.0}
    t0 = time.time()

    for i, rec in enumerate(records):
        fid = rec["fact_id"]
        lang = rec["lang"]

        if skip_existing and attribution_exists(saig.tag, lang, fid):
            stats["skipped_existing"] += 1
            continue

        scores, probs = attribute_fact(saig, rec, normalize_layers=normalize_layers)

        if scores.size == 0:
            stats["skipped_no_queries"] += 1
            log.info("Fact %s/%s: all queries skipped (non-final [Y]?)", lang, fid)
            continue

        save_attributions(saig.tag, lang, fid, scores, probs)
        stats["computed"] += 1

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            log.info("Progress: %d/%d (%.1f s, ~%.2f s/fact)",
                     i + 1, stats["total"], elapsed, elapsed / max(stats["computed"], 1))

    stats["elapsed_s"] = time.time() - t0
    return stats
