# OWNER: 3 (Selection) -- reviewed by 4: the clustering is built on its per-language scores
"""MaTrice uncertainty quantification and neuron selection (Cao et al. 2024, Eq. 6-13;
Algorithm 1 lines 7-14), the Table II ablations, and our family-level extension.

Works on the raw attribution arrays saved by attribution.py (no GPU needed).
Shapes: T = queries per fact per language, L = languages, Ly = layers, N = neurons per layer.
Input per fact: {lang: array (T_lang, Ly, N)}. T can differ per language (Table I, #Queries).
"""

# ============================================================ hyperparameters
# TODO: config holding alpha1, alpha2 (Eq. 8), beta1, beta2 (Eq. 11), tau (Eq. 12).
#   - The paper never reports values for any of them. AMIG / Dai et al. use a threshold scale of
#     0.2-0.3. Pick values on a few pilot facts, store them in configs/matrice.yaml, and fix them
#     BEFORE looking at phylogeny results.

# ============================================ Algorithm 1, line 7: for each fact
# TODO: load {lang: (T, Ly, N)} for one fact from results/attributions/{model}/{lang}/{fact_id}.npy
#   - Decide what to do if a fact is missing in some language (e.g. every query dropped for word
#     order). Skipping the fact keeps all facts comparable across languages, which the
#     clustering needs.

# ======================================= Algorithm 1, lines 8-9: across queries
# TODO: Eq. 7, mean over the T queries for each neuron -> (Ly, N)
# TODO: Eq. 6, variance over the T queries. The paper divides by T (population variance, ddof=0).
# TODO: Eq. 8, s = alpha1 * mean - alpha2 * sqrt(variance) -> (Ly, N), one per language
# TODO: stack the per-language s into (L, Ly, N)
#   - OUR EXTENSION: keep this array. It is thrown away by Eq. 10 in the paper, but the
#     phylogeny analysis (analysis/clustering.py) builds language profiles from it.

# ========================================== Algorithm 1, line 10: normalize
# TODO: Eq. 9, min-max normalization across languages -> s_bar (L, Ly, N)
#   - DECISION: Eq. 9 can be read two ways.
#     (a) per neuron: min/max over the L languages for each neuron. This is the literal notation,
#         but it maps every neuron onto [0, 1] separately, so a neuron with tiny, equally noisy
#         scores everywhere looks like a strong one (with L=2 the mean is always 0.5). In a
#         synthetic test (4 languages, one neuron planted as strong in all of them, the rest
#         noise) this reading selected 123 noise neurons and missed the planted one.
#     (b) per language: min/max over all neurons of a language. Matches the paper's stated
#         motivation (languages differ in how well the model knows them). In the same test it
#         selected only the planted neuron.
#     Implement both behind a switch, compare them on Figure 5 in the pilot, report the choice.
#   - DECISION: when max == min the formula is 0/0. The paper doesn't say what it does.

# ===================================== Algorithm 1, lines 11-12: across languages
# TODO: Eq. 10, mean and variance of s_bar over the L languages (ddof=0)
# TODO: Eq. 11, S = beta1 * mean - beta2 * sqrt(variance) -> (Ly, N), language-agnostic score

# ====================================== Algorithm 1, line 13: select neurons
# TODO: Eq. 12, dynamic threshold for this fact: T = tau * max over all neurons of S
# TODO: Eq. 13, keep neurons with S > T, as a list of (layer, neuron) sorted by score
#   - DECISION: if max(S) <= 0, the threshold is <= 0 and almost every neuron passes.
#     Decide whether to skip those facts, and log how many there are.

# ======================================== Algorithm 1, line 14: save results
# TODO: write selected neurons (+ threshold, languages used) per fact to results/neurons/{model}.json

# ============================================================ Table II ablations
# TODO: "w/o UaQ": use only one query per fact, then lines 10-13 as usual.
#   - DECISION: the paper doesn't say which query. The original mLAMA template is the natural one.
# TODO: "w/o UaL": select neurons per language from s (Eq. 12-13 within each language), then take
#   the intersection across languages.
#   - DECISION: the paper doesn't say which per-language threshold; reusing Eq. 12 is simplest.

# ============================================================ OUR EXTENSIONS
# TODO: family-level UaL. Apply Eq. 10-11 within each family, then again across families.
#   Write the formula as a new equation in the paper. Families come from configs/languages.yaml.
# TODO: neuron tiers from it: universal (passes across families), family-shared (passes only
#   within some families), language-specific (passes Eq. 12-13 in a single language only).
# TODO: Table II.5: rerun lines 8-13 without one language vs. without a whole family, and compare
#   the neuron sets to the full run (e.g. Jaccard overlap).
