# replication choices (part 2, compute)

Each entry: paper silent or deviating, what we did, why.

## existing stage-2 mBERT arrays (13 langs x 1,201 facts, 54,275 queries)

- **label: AMIG-style averaged baseline, not the paper's Eq. 3-5.** one baseline per answer token, the mean of the per-query-token baseline activations (b-bar), a single integrated-gradients path from b-bar to the real activation. all layers at once. eq4 scores (w - b-bar) * grad / M, averaged over answer tokens.
- **why:** the paper's Eq. 3-5 specify one path per query-token baseline, summed. that multiplies the IG work by about the query-token count (about 9-11 here), which doesn't fit the GPU budget for 13 langs. the averaged path is what AMIG computes, so it is kept as the AMIG-style run.
- **deviation from exact AMIG:** AMIG's baseline sentences replace every position, including [CLS], [SEP] and [MASK]. ours replace only the query tokens (positions excluding [CLS], [SEP], [MASK], [PAD]), so the baselines are not identical to AMIG's.
- **made before the data-agent template fixes.** queries that changed will need rerunning; list to follow once the data agent reports them.

## per-layer vs all-layers IG

- paper silent on whether IG interpolates one layer at a time or all layers at once. we use all layers at once (each row changes one layer's activation at one position), matching Dai et al.'s per-layer setting in outcome and cutting cost by the layer count. per-layer timing on 2 queries is recorded in the pilot notes when measured.

## Eq. 5 normalization

- paper's Eq. 5 divides by the signed sum over the layer's neurons. track A default is the paper-literal signed sum; abs-sum is a loader option. the denominator's sign and size are logged per layer so near-zero denominators are visible, not silently switched.

## number of integration steps M

- the paper gives no value. AMIG's default is 20, which is what the existing arrays use. M is chosen from the pilot (M = 5, 10, 20 compared on completeness, time, and top-k overlap), not guessed.

## multi-token answers

- paper silent on how multi-token y* is scored. mBERT: parallel [MASK] slots, per-token average for attribution, product of per-token probabilities for P(y*). mGPT: mean over answer tokens, teacher-forced (supersedes the earlier first-token plan; see the multi-token entry, D17). changed 2026-12-06.

## mGPT: prefix truncation at the blank (paper silent)

- AMIG's GPT path needs the blank to be sentence-final (it removes "[MASK] ." at the end). the paper gives no rule for queries whose blank is mid-sentence. we truncate each query at the blank, keep the prefix before it, and teacher-force the gold answer after it. the prediction is then conditioned on the prefix only.
- count of truncated queries (blank not sentence-final), 400-fact selection, post-fix stage-2 data (1,362 queries per language):

| lang | truncated | share |
|---|---|---|
| de | 552 | 40.5% |
| en | 244 | 17.9% |
| es | 32 | 2.3% |
| et | 454 | 33.3% |
| fi | 452 | 33.2% |
| fr | 47 | 3.5% |
| hi | 1,347 | 98.9% |
| hu | 1,296 | 95.2% |
| ja | 1,362 | 100.0% |
| ko | 1,329 | 97.6% |
| ru | 44 | 3.2% |
| ur | 1,362 | 100.0% |
| zh | 1,023 | 75.1% |
| all 13 | 9,544 of 17,706 | 53.9% |

- consequence: mGPT's results for hi, ur, ja, ko, hu are almost entirely prefix-truncated queries, a different question from a sentence-final cloze. report this as a limitation next to any mGPT-vs-mBERT comparison on those languages.

## mGPT: multi-token answers

- supersedes the earlier "first token only" choice. mGPT attribution averages over all answer tokens, teacher-forced in one forward (same rule as mBERT).

## mGPT: Eq. 3 baseline token

- the paper says the baseline token for auto-regressive models is <eos>. we blank each query-prefix token in turn with the eos token; answer tokens are never blanked.

## exact-run speedup: row chunk switch (2026-12-06, D18)

- the exact per-query-token path already batches all (layer, answer token, baseline, step) rows, in chunks of `row_chunk`. no new batching was needed.
- switch: `row_chunk` 64 -> 256 at the language boundary between hi and ur. hi finishes at 64.
- verification (scripts/verify_rowchunk.py, 20 hi queries, M=10): max abs attribution diff 9.0e-8 (threshold 1e-4); top-1% neuron sets identical on every query (overlap 1.0); mean sec/query 1.51 at 64 vs 1.38 at 256.
- results are numerically identical; the chunk size changes only the speed.

## cost notes (exact path, mBERT, M=10)

- cost fit (production, hi, 93 facts): seconds per fact ~ 1.34 s x (answer tokens x queries) - 1.9 s x queries (r2 0.88). per-query cost ~ 1.34 s per answer token, with no meaningful fixed overhead per query.
- examples measured in production (s/query by answer tokens): 1 token 0.64, 3 tokens 1.95, 4 tokens 3.33, 8 tokens 10.1.
- the 20-query benchmark (hi, mean 3.05 answer tokens, 1.38-1.51 s/query at row chunk 64 and 256) vs production hi (mean 5.44 tokens, 6.06 s/query) is explained by answer-token count. a residual ~1.4x at matched length is not yet attributed (candidates: per-query answer_probability forwards, CPU contention from pods on the same node).
- row chunk 256 vs 64: 9% faster on the benchmark, identical attributions (see the speedup entry above).

## offload: mbert_amig arrays (verified copy, D19)

- copied cluster results/attributions/mbert_amig/ to the laptop at offload/mbert_amig/ (gitignored) by rsync over the existing ssh ControlMaster.
- verification: sha256 manifest on both sides, 15,615 files (15,613 arrays + config.json + log.jsonl), every hash matches. manifests: offload/mbert_amig_manifest.sha256 (laptop) and offload/mbert_amig_manifest_cluster.sha256 (cluster).
- status: copy only. the cluster copy is NOT removed. removal from cluster home waits for khadija's explicit OK (routing D15: no deleting results).

## cluster removal: mbert_amig arrays outside facts_400 (2026-12-06)

- approved by khadija 2026-12-06 (her direct "go ahead with cluster removal").
- before removal: cluster hash re-check (manifest on the cluster home: manifest_mbert_amig_recheck.sha256, 15,615 lines) matched the laptop manifest (offload/mbert_amig_manifest.sha256). the earlier cluster manifest is manifest_mbert_amig.sha256 on the cluster home; the laptop copy is offload/mbert_amig/.
- removed from cluster results/attributions/mbert_amig/: 10,413 arrays outside the 400-fact slice, 2,697,492,096 bytes (2.70 GB).
- kept on cluster: 5,200 arrays (400 facts x 13 languages), config.json, log.jsonl. nothing else touched (no exact arrays, no HF cache, no other results).
- the removed arrays remain on the laptop at offload/mbert_amig/ (verified by hash).

### spot check: mbert_amig arrays for the 400b facts (D27, 2026-12-07)

- purpose: check that the offloaded arrays reused for facts_400b match a fresh recomputation on the current data, not just by hash and count.
- sample: 26 (fact, lang) pairs, 2 per language, random.Random(0) over the sorted 400b ids (pairs in scratchpad spot/pairs.txt).
- recomputed on laptop CPU, fp32, mBERT revision 3f076fd (matches the run's config), M=20, averaged baseline, current repo stage-2 data. the stored probability JSON was copied from the cluster for the 26 pairs.
- result: 15 of 26 pairs pass. overall max abs diff 1.18e-5 (all pairs under 1e-4). query text: 0 mismatches. kept flags: 0 mismatches.
- the 11 failing pairs differ only in the top-1% neuron set: 1 of 368 neurons changes at the boundary (overlap 0.9973). max abs diffs for these pairs are 1e-8 to 1e-6. failing (lang, fact): hi wd-P463-Q884-Q7809; zh wd-P131-Q59202-Q796; zh wd-P17-Q4011-Q183; ja wd-P17-Q181862-Q27; de wd-P131-Q9188-Q11299; en wd-P1303-Q43203-Q5994; et wd-P131-Q504114-Q1904; et wd-P17-Q5265-Q159; fi wd-P463-Q414-Q7809; fr wd-P1303-Q83326-Q5994; fr wd-P17-Q107135-Q20.
- interpretation: the arrays were computed on GPU and this check runs on CPU, so differences at float noise level can flip a neuron at the boundary of the top 1%. no content differs. the pass rule as written (identical top-1% sets on all 26) is not met. not patched, per the stop rule.

- decision (D27, approved by main): spot check 26 pairs (CPU vs stored GPU): text and kept 26/26 match; max abs diff 1.18e-5; 11/26 pairs have 1 boundary swap of 368 in the top 1% (overlap 0.9973); accepted as cross-device float noise; reuse approved by main, D27. no GPU recompute.

## mGPT: measured projections and runs (2026-12-06)

- 8-query timing (en, zh, hi, ja; 2 each; M=10):
  - exact per-query-token baseline: 21.13 s/query -> 106.2 GPU-h projected for 400 x 13
  - averaged (AMIG-style) baseline: 2.85 s/query -> 14.3 GPU-h for 400 x 13 (7.2 GPU-h for 200 x 13)
  - mGPT exact is out of scope (paper-exact per-token mGPT is not in the budget). mGPT runs AMIG-style only, compared with the mbert_amig arrays on the same 400 x 13 facts.
- spend, measured from logs: exact mBERT run 8.53 GPU-h (5,200 facts); averaged mBERT run 5.69 GPU-h; plus timings and pilots. estimated total ~16 GPU-h before the mGPT averaged run.
- status: mGPT averaged run NOT launched yet; launch waits on the budget decision (total with the full run would be ~30.5 GPU-h).

## mGPT target: geometric-mean answer probability (option B, decided by khadija 2026-12-06)

- what: for each query, one scalar target T = exp(mean over answer tokens of log p(y_t | q, y_<t)), teacher-forced, with the intervention as before (one injected value per layer and step, at the prefix's final position), averaged baseline, M=10, all layers at once. rows per query = 24 x M, independent of answer length. implemented as gpt_eq4_geomean_attribution (src/lakn/gpt_ig.py), selected with --gpt-target geomean; arrays go to results/attributions/mgpt_amig_geo/.
- why not the per-token mean target (D17, rows = 24 x k x M): projected 23.5 GPU-h for 400 x 13, hi alone 16.8 GPU-h (hi answers average 17 mGPT tokens, p90 46), which would push total spend past the 36 GPU-h cap. the geomean target projects to ~6 GPU-h.
- equivalence on one-token answers: max abs diff 2.6e-9 vs the per-token path (relative 1.9e-7; test tolerance 1e-5). so for k=1 the two targets coincide.
- timing (same pod, M=10, chunk 64): hi P463 fact (k=46) 5.9 s/query geomean vs 165 s/query per-token mean (~28x). english short fact (k=1) 0.85 s vs 0.42 s.
- korean coverage: the prefix rule keeps 453 of 1,362 queries per fact set (909 skipped; blank position, not length). this is unchanged by the target choice.
- cross-model caveat: mBERT uses the per-token average over answer tokens (D3/D17). the mGPT geomean target is a single whole-answer scalar, so the mBERT-vs-mGPT comparison differs in the multi-token target. report it as a limitation in any cross-model comparison.
- the capped (k<=8) variant was decided and then withdrawn by khadija; no cap8 run was launched. the --max-answer-tokens flag was not added.

## stale label: mGPT config "target" field

- the "target" field in results/attributions/mgpt_amig_geo/config.json and mgpt_amig_geo_b/config.json reads "eq4 averaged over answer tokens". that is stale. the actual target is the geometric-mean answer probability, selected by --gpt-target geomean (see the run logs).
- the config files are left unedited so the recorded runs stay as they were.
- code (uncommitted, unsynced): run_config writes "target" (geomean label) and a new identity key "gpt_target" (mean or geomean) for every GPT run. resume rule: if the stored config has gpt_target, mismatches raise. legacy configs (mgpt_amig_geo, mgpt_amig_geo_b) lack gpt_target, so the target string is skipped and the target is verified from the tag: a _geo tag means geomean, anything else mean; a mismatch raises. deviation: the run log does not record the target, so the tag is the record. tests: tests/test_run_config_target.py.

## negative attributions in selection (D29, khadija 2026-12-07)
- paper-literal Eqs 5-13 on mbert exact (L7, facts_400, α=β=1, τ=0.3) select all 36,864 neurons for all 400 facts (per-language Eq 9; per-neuron Eq 9: median 34,245). cause: heavy negative attribution tail → Eq 9 min-max maps null neurons near 1; Eq 5's signed denominator is negative in 49% of layers.
- sign check (CPU, 10 known en facts, raw summed attributions): zero top-20 positive → median ΔP −80% (9/10 drop); top-20 negative → +96% (10/10 rise); 20 random ×3 → −0.4%. Eq 4 sign is right; negatives are real suppressor neurons.
- decision (R1): negative attributions set to 0 at load (clip_negative_attr: true), and negative Eq 8 scores s set to 0 before Eq 9 (clip_negative_s: true); everything else exactly as printed. without the second clip, 2-3 queries give mean - std < 0 for neurons that fire in one query only, per-language min-max lifts null neurons by a different amount per language, and most facts still select ~36,850 neurons. paper is silent on negatives; Dai/AMIG treat knowledge neurons as positive-attribution neurons. degenerate paper-literal result reported as a finding.
- result (mbert exact, facts_400, tau 0.3): L7 median 3 neurons per fact (0 empty), L13 median 2 (4 empty). files: results/neurons/mbert_exact_{L7,L13,perlang}.json.
