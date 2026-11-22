# RML-LAMA (stage 1): how this data is built

Replication of the Rephrased Multilingual LAMA benchmark from Cao et al. 2024, *One Mind, Many
Tongues* (arXiv:2411.17401, Sec. IV-A, Table I), for the paper's 7 languages. Stage 2 (de, es, hi,
ru, et, ur) waits until people have reviewed `review/stage1_sample.csv`.

**Status (2026-11-22):** code, sources, relation choice and prompts are done, and the pipeline has
been tested offline with a fake model. **The Claude generation step has not run yet because
`ANTHROPIC_API_KEY` was not set.** `templates/{lang}.json`, `rmllama/`, `review/` and the numbers
marked *pending* below appear after one run of `scripts/01_build_data.py` with the key set.

## Rebuild

```bash
python3 -m venv .venv && .venv/bin/pip install anthropic pyyaml opencc-python-reimplemented python-dotenv
# sources (gitignored, read as data only; nothing in them is executed)
mkdir -p data/raw/mlama data/raw/pararel
curl -L -o data/raw/mlama/mlama1.1.zip http://cistern.cis.lmu.de/mlama/mlama1.1.zip && (cd data/raw/mlama && unzip -q mlama1.1.zip)
curl -L -o data/raw/pararel/pararel.tar.gz https://codeload.github.com/yanaiela/pararel/tar.gz/refs/heads/main && (cd data/raw/pararel && tar xzf pararel.tar.gz)

.venv/bin/python scripts/01_build_data.py --dry-run --relation P136 --lang fr   # exact prompt, no API
.venv/bin/python scripts/01_build_data.py --estimate                            # calls + cost
ANTHROPIC_API_KEY=... .venv/bin/python scripts/01_build_data.py                 # full build
.venv/bin/python scripts/01_build_data.py --stage2-check                        # coverage of planned languages
```

Sources as downloaded on 2026-11-22: mLAMA 1.1 (`mlama1.1.zip`, sha256 prefix `043dc82b1b4b72de`;
Kassner et al. 2021, github.com/norakassner/mlama) and ParaRel `main` branch (sha256 prefix of the
tarball `d7f347cb780990df`; Elazar et al. 2021, github.com/yanaiela/pararel), patterns from
`data/pattern_data/graphs_json/`.

Every raw API response is cached in `templates/raw_responses/{model}/{lang}_{rel}_r{round}__{hash}.json`
(the hash covers the exact request), so a rerun reproduces the templates without new calls.

## Recipe (paper Sec. IV-A) and what we did for each step

1. **Existing queries.** English rephrasings = ParaRel patterns for the relation. English templates
   are the mLAMA template followed by the ParaRel patterns that differ from it (nothing generated).
2. **Translation with fact integration.** One Claude call per relation × non-English language
   (8 × 6 = 48 calls). The prompt gives the English LAMA template, the numbered ParaRel paraphrases,
   the mLAMA template in the target language (flagged as machine-translated), and two example facts
   in the target language with their English labels (picked with seed `167-{relation}` from the
   shared facts). Claude returns one target-language template per English paraphrase, as JSON.
   The paper's own example ("[X] syntyi [Y]" as the "French" mLAMA copy) is actually Finnish; we
   read that as a typo. Run `--dry-run` to see the exact prompt.
3. **QC and regeneration** (the paper: "choose low-quality generated samples, offer detailed
   explanations for the required corrections, and then regenerate them"). Automatic checks in
   `build_templates.qc_template`: [X]/[Y] missing or repeated, any other bracketed placeholder,
   wrong script (zh: Han only; ja: must contain kana; ko: hangul only; fr/fi/hu: Latin only),
   untranslated or English-looking text (Latin-script languages), example entity names leaking in,
   identical (after normalizing case/spacing/punctuation) to the mLAMA template or another
   template, absurd length. Flagged templates go back to Claude in the same conversation with the
   listed problems as correction feedback; up to 2 rounds. Templates still failing are dropped.
   Every flag, regeneration and drop is in `templates/qc_log.jsonl`.
4. **Query formation.** [X] is replaced by the fact's subject in that language. **[Y] is kept as the
   blank** and the object goes in `answer`, because the attribution code needs the blank position
   (`attribution.to_amig_prompt` turns `[Y]` into the model's mask). Chinese labels are converted to
   simplified characters with OpenCC t2s (about 1/3 of mLAMA's zh labels are traditional while its
   zh templates are simplified; AMIG's `data.py`, by the same group, does the same conversion).

## Relations

The paper never lists its relations in the text, but every per-relation figure (e.g. Fig. 6) uses
the same 8: **P136 (genre), P463 (member of), P276 (location), P413 (position played), P1303
(instrument), P17 (country), P131 (located in admin. entity), P127 (owned by)**. All 8 are in both
ParaRel and mLAMA. ParaRel patterns per relation: 6, 5, 2, 6, 4, 3, 3, 4.

## Facts

Facts = mLAMA facts present in all 7 languages (same uuid and same subject/object Wikidata ids):

| P136 | P463 | P276 | P413 | P1303 | P17 | P131 | P127 | total |
|---|---|---|---|---|---|---|---|---|
| 124 | 78 | 165 | 147 | 152 | 108 | 86 | 134 | **994** |

**The paper reports 7,849, and that number cannot be reached from mLAMA 1.1 with these relations.**
English alone has only 6,508 facts over the 8 relations, Korean 1,903, Hungarian 2,476; the union
over the 7 languages is 6,508. Even the 8 relations with the largest 7-way overlap give only 4,713.
The paper does not say how it counted; it may not have required a fact to exist in every language,
or it may have translated entity labels itself. We keep the strict definition because LAKN analysis
compares the same fact across languages. If the team wants more facts, the options are relaxing to
"present in ≥ k languages" or translating missing labels (both are departures from the published
recipe and would need a decision).

`fact_id` = the mLAMA uuid (identical across languages).

## Outputs

- `templates/{lang}.json`: relation → list of `{template, source, generated, en_source, ...}`.
  Index 0 is always the original mLAMA template (`source: "mlama"`); English entries 1+ are
  `source: "pararel"`; other languages' entries 1+ are `source: "claude", generated: true`, with
  `en_source` = the ParaRel paraphrase it renders and `qc_regeneration_rounds`.
- `templates/model.json`: which model was actually used, and why if it was substituted.
- `templates/qc_log.jsonl`: one line per flag / regeneration / drop with the reasons.
- `rmllama/{lang}.jsonl`: `{"fact_id", "relation", "lang", "subject", "answer", "queries"}`;
  `queries[i]` comes from template `i` of that relation.
- `rmllama/table1.csv` (+ `table1_by_relation.csv`): Table-I-style summary next to the paper's numbers.
- `review/stage1_sample.csv`: human review sample (see below).

## Table I (pending the generation run)

Expected shape, from an offline run where every generated template passes: #queries per fact ≈
number of ParaRel patterns (English 4.10 per fact vs. the paper's 4.03, which suggests the paper's
English queries are exactly the ParaRel patterns). Other languages will be at most 4.10 per fact
minus whatever QC drops (the paper has 2.6-3.4). Avg.Len counts words for en/fr/fi/hu and non-space
characters for zh/ja/ko, on the complete sentence ([Y] filled in); the paper does not define it, but
with the mLAMA templates alone this gives zh 13.7 / en 6.9 / fr 6.3 / fi 4.8 / hu 5.5 / ja 23.0 /
ko 17.9, close to its 11.2 / 6.3 / 6.8 / 5.0 / 4.5 / 19.4 / 17.4. With 994 facts, totals will be about 3-4k queries per language instead of
the paper's 20-32k; the gap is entirely the fact count.

## Review sample

`review/stage1_sample.csv`, seed **167** (`--seed`): per language, one non-original template from
each of the 8 relations plus 2 more at random (10), and 5 filled queries from 5 different relations.
English rows are ParaRel paraphrases, so the source side gets checked too. Columns: English source
template, mLAMA template, generated template, filled example (answer in brackets), answer, and empty
`ok?` / `notes` / `reviewer` columns. Known issue to look at: some mLAMA originals are
mistranslated (e.g. ja/ko P136/P413/P1303 use "再生/재생" = "play back (media)"); they are kept as
template 0 because the paper keeps mLAMA's queries, but reviewers should flag them.

## Model

The paper used Claude 3 Opus. The build first sends one tiny test call to
`claude-3-opus-20240229`; if the API says it is unavailable, it uses `claude-opus-5-5` (adaptive
thinking, effort `medium`) and records the reason in `templates/model.json`. *Pending: which one was
used.* No sampling parameters are set (newer API versions reject `temperature`). No server-side
model fallback is enabled, so every template comes from one model; a refusal counts as an empty
generation and goes through QC regeneration.

Estimated cost: 48 generation calls plus at most 96 QC calls; ~$1.3-2.1 for generation, worst case
~$3.3-5.2 if every pair needed both QC rounds (it should be far less).

## Deviations from the paper

1. 994 facts instead of 7,849 (see Facts).
2. Model may be `claude-opus-5-5` instead of Claude 3 Opus (see `templates/model.json`).
3. Generation is per template (one call per relation × language, one output per English
   paraphrase), not per fact. The paper doesn't say which; the result is the same kind of template set.
4. QC is automatic (rules above) plus a human sample, not a full manual pass.
5. Chinese entity labels converted to simplified script.
6. [Y] is left as the blank in `queries` rather than filled in.

## Stage 2 check (no generation done)

All six planned languages exist in mLAMA 1.1. Stage-1 facts that survive if each is added (all 8
relations): **de 989 (99%), es 992 (100%), ru 982 (99%), et 569 (57%), hi 295 (30%), ur 297 (30%)**;
all six together: 168 (17%). Hindi and Urdu are the bottleneck; keeping them means either a much
smaller shared fact set or analyses that don't require every language for every fact.

## API key
Copy `.env.example` to `.env` at the repo root and paste your own key there (`.env` is gitignored).
Only one person needs to run generation: every raw response is cached in `data/templates/raw_responses/`
and committed, so everyone else rebuilds the same data with no key and no cost.
