# replication choices (in effect)

Only the choices that currently hold. Each entry says what we do where the paper (Cao et al. 2024) is silent or where we deviate, and why.

## fact sets

- `results/selection/facts_400.json`: the analysis set. 400 facts x 13 languages, stratified by relation, seed 0 (`scripts/select_400_facts.py`). All selected neurons in `results/neurons/` use it.
- `facts_400b.json` (400 more facts, seed 1) and `facts_800.json` (both sets) have attribution arrays but no selected neurons yet.

## attribution, mBERT, paper-exact (tag `mbert`, track A)

- Eq 3 baselines: one baseline per query token (that token replaced by [MASK]). [CLS], [SEP] and the answer [MASK] slots are never blanked.
- Eq 4: Riemann integrated gradients over the FFN activations (after GELU) at the answer [MASK] positions, alpha = k/M for k = 1..M, score = (w - b) * dP/dw / M, summed over the baselines. The gradient is of P, not log P.
- M = 10. The paper gives no value; on the pilot, M = 10 and M = 20 agree on 98.9-100% of the top-1% neurons.
- All layers at once: each row patches one layer, which gives the same result as the per-layer loop at a fraction of the cost.
- Multi-token answers (paper silent): one [MASK] per answer token, filled in parallel. P(answer) is the product of the per-token probabilities. The attribution is the mean over answer tokens.
- Verified: completeness 0.98-1.00; a CPU recompute matches the stored arrays to 3.2e-6 (top-1% overlap 1.0).

## attribution, averaged baseline (tags `mbert_amig`, `mgpt_amig_geo`)

- AMIG-style: one baseline per answer token, the mean of the per-query-token baselines, and a single integration path. This is cheaper than Eq 3-5 by about the number of query tokens. It is a second method, labelled separately, and is used for the mBERT vs mGPT comparison.
- Deviation from AMIG: only query tokens are replaced in the baseline, not [CLS], [SEP] or [MASK].
- mBERT averaged run: M = 20.

## mGPT (averaged baseline only)

- The Eq 3 baseline token is eos, as in the paper. Answer tokens are never blanked.
- Prefix truncation (paper silent): each query is cut at the blank, and the gold answer is teacher-forced after the prefix. This affects 53.9% of queries overall: hi 98.9%, ur 100%, ja 100%, ko 97.6%, hu 95.2%, zh 75.1%, de 40.5%, et 33.3%, fi 33.2%, en 17.9%, fr 3.5%, ru 3.2%, es 2.3%. Report it as a limitation for mGPT in those languages.
- Target: the geometric mean of the answer-token probabilities (teacher-forced), M = 10. On one-token answers it equals the per-token target (difference 2.6e-9).
- Coverage: ko keeps 453 of 1,362 queries (blank position); ja has 11 facts with no kept query.
- The stale label in `mgpt_amig_geo*/config.json` ("eq4 averaged over answer tokens") is wrong. The target is the geometric mean; the `_geo` tag is the record.
- Cross-model caveat: mBERT averages attribution over answer tokens, while mGPT uses one whole-answer target. State this in any cross-model comparison.

## selection (Eqs 5-13), R1

- Hyperparameters: alpha1 = alpha2 = beta1 = beta2 = 1, tau = 0.3, fixed before any selection was run. tau = 0.2 is the pre-registered sensitivity run.
- Eq 5: the plain sum over each layer's neurons, applied per query.
- Eq 9: min-max within each language over all its neurons, following Algorithm 1 line 10.
- Negative scores (paper silent):
  - negative attributions are set to 0 before Eq 5 (`clip_negative_attr`);
  - negative Eq 8 scores s are set to 0 before Eq 9 (`clip_negative_s`).
- Why we clip: the formulas as printed select all 36,864 neurons for every fact. Negative attributions are real answer-suppressing neurons (zeroing the top 20 raises P by a median 96%). Dai et al. and AMIG treat knowledge neurons as positive-attribution neurons. The as-printed result is reported as a finding.
- Result (mbert exact, facts_400):
  - L7 (en fr zh fi hu ja ko): median 3 neurons per fact, 0 empty.
  - L13: median 2 neurons per fact, 4 empty.
- Files: `results/neurons/mbert_exact_L7.json`, `mbert_exact_L13.json` (LAKNs) and `mbert_exact_perlang.json` (each language's own set). Neurons are [layer, index] pairs with layer 0-based. The config and git sha are in `results/neurons/README.json`.
- Regenerate: `python scripts/04_select.py --tag mbert --langs L13 --mode lakn` (needs the offloaded arrays).
