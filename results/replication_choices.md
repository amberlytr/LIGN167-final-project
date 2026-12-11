# replication choices (in effect)

Only the choices that currently hold. Each entry says what we do where the paper (Cao et al. 2024) is silent or where we deviate, and why.

## main method and fact set (khadija, 2026-12-07)

- main: the averaged-baseline runs, `mbert_amig` (mBERT) and `mgpt_amig_geo` (mGPT), on `results/selection/facts_800.json` (800 facts x 13 languages). why: mGPT has more world knowledge, and running both models with the same method keeps the mBERT vs mGPT comparison clean. decided before any 800-fact experiment results were seen.
- `facts_800` = `facts_400` (stratified by relation, seed 0, `scripts/select_400_facts.py`) + `facts_400b` (400 more, seed 1).
- side check: `mbert` (paper-exact Eq 3 baselines) on facts_400 only, kept as a replication check of the paper's exact method.

## attribution, mBERT, paper-exact (tag `mbert`, side check)

- Eq 3 baselines: one baseline per query token (that token replaced by [MASK]). [CLS], [SEP] and the answer [MASK] slots are never blanked.
- Eq 4: Riemann integrated gradients over the FFN activations (after GELU) at the answer [MASK] positions, alpha = k/M for k = 1..M, score = (w - b) * dP/dw / M, summed over the baselines. The gradient is of P, not log P.
- M = 10. The paper gives no value; on the pilot, M = 10 and M = 20 agree on 98.9-100% of the top-1% neurons.
- All layers at once: each row patches one layer, which gives the same result as the per-layer loop at a fraction of the cost.
- Multi-token answers (paper silent): one [MASK] per answer token, filled in parallel. P(answer) is the product of the per-token probabilities. The attribution is the mean over answer tokens.
- Verified: completeness 0.98-1.00; a CPU recompute matches the stored arrays to 3.2e-6 (top-1% overlap 1.0).

## attribution, averaged baseline (tags `mbert_amig`, `mgpt_amig_geo`)

- AMIG-style: one baseline per answer token, the mean of the per-query-token baselines, and a single integration path. This is cheaper than Eq 3-5 by about the number of query tokens. This is the main method for both models (see above).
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
- Results, facts_800 (main):
  - mbert_amig: L7 (en fr zh fi hu ja ko) median 3 neurons per fact, 0 empty; L13 median 2, 8 empty. 70-74% of neurons fall in the first third of layers.
  - mgpt_amig_geo: L7 median 3, 0 empty; L13 median 3, 0 empty. 35-37% fall in the last third of layers. 18 facts are missing ja (no kept query) and use 6 or 12 languages.
- Result, facts_400 (side check, mbert exact): L7 median 3, 0 empty; L13 median 2, 4 empty.
- Files (in `results/neurons/`):
  - main: `mbert_amig_{L7,L13,perlang}_800.json`, `mgpt_amig_geo_{L7,L13,perlang}_800.json`
  - side check: `mbert_exact_{L7,L13,perlang}.json`
  - `L7`/`L13` hold the LAKNs; `perlang` holds each language's own set. Neurons are [layer, index] pairs, layer 0-based (mBERT 12 layers, mGPT 24). The config and git sha for each file are in `results/neurons/README.json`.
- Regenerate: `python scripts/04_select.py --tag mgpt_amig_geo --langs L13 --mode lakn --facts results/selection/facts_800.json` (needs the offloaded arrays and their probability JSONs).
