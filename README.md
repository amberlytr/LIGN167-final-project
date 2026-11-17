# LIGN167-final-project

Robustness of language-agnostic knowledge neurons against phylogenetic structure.
Jeslyn Guo, Matthew Lee, Khadija Raza, Amberly Truong.

Extends Cao et al. 2024, *One Mind, Many Tongues* (arXiv:2411.17401). Their code is not public;
attribution builds on the AMIG code from Chen et al. 2024 (see `third_party/amig/PROVENANCE.md`).

## Layout
- `configs/` languages and MaTrice hyperparameters
- `data/` raw sources (gitignored), paraphrased templates, built RML-LAMA queries, language distances
- `third_party/amig/` AMIG code, copied verbatim; do not edit
- `src/lakn/` our code (data building, attribution wrapper, MaTrice, manipulation, phylogeny analysis)
- `scripts/` numbered pipeline stages, run in order
- `results/` raw attributions (gitignored), selected neurons, figures, tables
- `paper/` ACL-template paper

## Pipeline
1. `01_build_data` - extend RML-LAMA
2. `02_probe` - per-language cloze accuracy, time one query
3. `03_attribute` - SAIG attribution, save raw scores
4. `04_select` - MaTrice + family-level selection
5. `05_validate` - suppress/enhance (Figure 5)
6. `06_phylogeny` - clustering vs Glottolog, Mantel tests, permutation tests
7. `07_applications` - editing, enhancement routing, injection
8. `08_make_figures` - every figure/table from saved results

## who's doing what
every file has an `# OWNER:` line up top. find yours w/ `grep -rn "OWNER: 3" src scripts configs`

| part | the gist | files |
|---|---|---|
| 1. data | build the dataset: pick langs (check mLAMA has em), get claude to reword the questions, fill in facts, spot-check | `src/lakn/data/`, `configs/languages.yaml`, `scripts/01` |
| 2. attribution + compute | get the gpu going, fix amig's prompt/answer bugs, run neuron scoring (slow + expensive, so test small first). later the turn-neurons-off/up test (fig 5) | `attribution.py`, `models.py`, `probe.py`, `manipulate.py`, `requirements.txt`, `scripts/02`, `03`, `05` |
| 3. selection | turn the saved scores into the shared-neuron list w/ the paper's formulas + our family-level version. can build it on fake data rn | `matrice.py`, `configs/matrice.yaml`, `scripts/04` |
| 4. analysis + paper | language distance tables, cluster langs by shared neurons, see if it matches the family tree. also pulls the paper together | `src/lakn/analysis/`, `scripts/06`, `08`, `paper/` |
| 2 + 3, after nov 24 | the extra experiments (editing, low-resource boost, new facts) | `scripts/07`, rest of `manipulate.py` |

- todos in each file have the specifics. `DECISION` ones prolly need everyone to look at them
- don't edit `third_party/`

## Setup
TODO: environment, GPU, data download instructions.
