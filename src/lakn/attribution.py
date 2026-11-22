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
  3. AMIG does not apply the per-layer normalization of Eq. 5 (TODO below).

Output: one array per (fact, language) of shape (T queries, n_layers, n_neurons), saved under
results/attributions/{model}/{lang}/{fact_id}.npy, so that everything in matrice.py
(and every ablation) is recomputed from disk without rerunning IG.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
AMIG_DIR = REPO_ROOT / "third_party" / "amig"
if str(AMIG_DIR) not in sys.path:
    # AMIG's modules import each other as the top-level package `knowledge_neurons`.
    sys.path.insert(0, str(AMIG_DIR))

from knowledge_neurons import garns, initialize_model_and_tokenizer  # noqa: E402
from knowledge_neurons import model_type as amig_model_type  # noqa: E402


class SAIG:
    """Thin wrapper around AMIG's `garns` class for one model."""

    def __init__(self, model_name: str, device: str | None = None, steps: int = 20,
                 batch_size: int = 10):
        # TODO(models): AMIG supports "bert-base-multilingual-cased" and "ai-forever/mGPT" only.
        #   LLaMA needs a new branch in KnowledgeNeurons.__init__ (layers at "model.layers"; the
        #   neuron is the input to "mlp.down_proj", not the output of an "input_ff" module), so it
        #   would have to be a subclass here, not a change to AMIG.
        model, tokenizer = initialize_model_and_tokenizer(model_name)
        self.model_name = model_name
        self.kn = garns(model, tokenizer, model_type=amig_model_type(model_name), device=device)

        # AMIG asserts steps % batch_size == 0 inside get_scores_for_layer.
        assert steps % batch_size == 0, "steps must be divisible by batch_size"
        # TODO(hyperparams): the paper doesn't report M (steps). AMIG's main_garns.py defaults to 10,
        #   get_scores defaults to 20. Pick one, put it in configs/matrice.yaml, and keep it fixed.
        self.steps = steps
        self.batch_size = batch_size

    # ------------------------------------------------------------------ prompts
    def to_amig_prompt(self, query: str) -> str:
        """Convert one of our cloze queries into the format AMIG's _prepare_inputs expects.

        AMIG expects the blank written as the tokenizer's mask token:
          - BERT: it looks up the position of tokenizer.mask_token_id ("[MASK]" for mBERT).
          - GPT:  it deletes the literal substring "[MASK] ." and predicts the next token,
                  so the blank must be at the END of the query, written exactly "[MASK] .".
        """
        # TODO(data): decide the placeholder our RML-LAMA files use (e.g. "[Y]") and replace it
        #   with "[MASK]" here. For autoregressive models, drop or skip queries where [Y] is not
        #   sentence-final (common in ja, ko, hi, ur, fi, hu, et because of word order); report
        #   how many were dropped per language.
        raise NotImplementedError

    def to_amig_answer(self, answer: str) -> str:
        """Convert the gold answer into what AMIG passes to tokenizer.encode()."""
        # TODO(bug, mBERT): AMIG's _prepare_inputs computes target_label = tokenizer.encode(target),
        #   which for BertTokenizer ADDS [CLS] and [SEP]. The IG loop then treats the answer as 3
        #   tokens and attributes the first step to [CLS]. Verify in the pilot with
        #   `self.kn._prepare_inputs(prompt, answer)[2]`. Fix by subclassing garns here and
        #   overriding _prepare_inputs to use tokenizer.encode(target, add_special_tokens=False)
        #   (AMIG's own commented-out line uses convert_tokens_to_ids).
        # TODO(bug, mGPT): GPT-2-style BPE encodes "Paris" and " Paris" differently, and the model
        #   predicts the version with the leading space. Prepend a space here (check languages
        #   written without spaces: zh, ja).
        # TODO(data): AMIG lowercases answers in main_garns.py (`GROUND_TRUTH.lower()`); mBERT
        #   here is cased, so don't lowercase.
        raise NotImplementedError

    # ------------------------------------------------------------- single query
    def answer_probability(self, query: str, answer: str) -> dict:
        """Eq. 1: probability of the correct answer (also P_before for Eq. 14)."""
        gt_prob, argmax_prob, argmax_str, _ = self.kn._generate(
            self.to_amig_prompt(query), self.to_amig_answer(answer))
        return {"p_correct": gt_prob, "p_argmax": argmax_prob, "argmax": argmax_str,
                "correct": argmax_str.strip() == answer.strip()}

    def attribute_query(self, query: str, answer: str) -> np.ndarray:
        """Eq. 2-5 for one query. Returns an array of shape (n_layers, n_neurons)."""
        scores = self.kn.get_scores(
            self.to_amig_prompt(query), self.to_amig_answer(answer),
            batch_size=self.batch_size, steps=self.steps, pbar=False,
        )  # torch tensor (n_layers, n_neurons), Eq. 4 via AMIG
        scores = scores.detach().float().cpu().numpy()
        # TODO: Eq. 5, per-layer normalization (AMIG doesn't do it); see the TODOs at the bottom.
        return scores


# ============================================ Eq. 5: per-layer normalization
# TODO: divide each neuron's attribution by the sum over all neurons in its layer.
#   - DECISION: IG scores are signed, so a layer's sum can be near zero or negative and Eq. 5
#     blows up or flips signs. The paper doesn't say how it handles this. Options: sum of
#     absolute values, or clip negatives to 0 first. Check in the pilot, state it in the paper.

# ===================================== Algorithm 1, lines 1-6: attribution loop
# TODO: input records, one per (fact, language):
#     {"fact_id", "relation", "lang", "answer", "queries": [...]}
#   Make sure src/lakn/data/fill_queries.py writes exactly this.
# TODO: line 1-2, loop over languages, then over each query of each fact
# TODO: line 3, Eq. 1: answer_probability(query, answer). Save it; it is also P_before for Eq. 14.
# TODO: line 4, Eq. 5: attribute_query(query, answer) -> (n_layers, n_neurons)
# TODO: save one array per (fact, language), shape (T, n_layers, n_neurons), float16, to
#   results/attributions/{model}/{lang}/{fact_id}.npy, plus the probabilities as JSON.
#   Everything in matrice.py is recomputed from these files, never by rerunning IG.
# TODO: skip (fact, language) pairs whose file already exists, so a crashed or disconnected
#   Colab run can resume.
# TODO: DECISION: Dai et al. and AMIG only localize facts the model answers correctly; the
#   paper doesn't say whether MaTrice filters. Saving all probabilities lets you decide later.
