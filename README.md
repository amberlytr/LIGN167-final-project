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
