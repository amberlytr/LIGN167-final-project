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
5. `05_validate` - checks on the attribution pipeline (completeness, reference IG)
6. `06_phylogeny` - neuron-sharing distances, clustering vs Glottolog, Mantel / partial Mantel tests
7. `07_applications` - editing, enhancement routing, injection
8. `08_make_figures` - every figure from saved results (`results/figures/fig1`-`fig5`)

## analysis (no GPU, ~1 min)
```
pip install numpy pandas scipy matplotlib pyyaml lang2vec
python scripts/06_phylogeny.py      # tables -> results/tables/phylogeny_tests.csv, sharing_*.csv
python scripts/08_make_figures.py   # figures -> results/figures/
python scripts/06b_rq1_pairs.py     # RQ1 (7 vs 13 languages), pair ranks, Table 1 pairs, spelling split
```

## turning neurons off / up (mBERT, needs torch + transformers, downloads the model)
```
python scripts/09_manipulate.py --n-facts 50    # quick check (~5 min CPU)
python scripts/09_manipulate.py                 # 200 facts (~10-25 min CPU, a few min on a GPU)
```
Fig 5 (suppress / enhance LAKNs vs English-only and random neurons), Fig 6 (boost LAKNs on facts the
model gets wrong in fi, hu, ja, ko) and the hi->ur / zh->ja cross-language suppression. Tables in
`results/tables/manipulation_*.csv`.
Both read only `results/neurons/*_perlang_800.json` (main runs `mbert_amig`, `mgpt_amig_geo`).
Language distance from the model = 1 - mean per-fact Jaccard overlap of the two languages'
own neuron sets (`src/lakn/analysis/sharing.py`), compared with Glottolog genealogy, URIEL
syntax (lang2vec `syntax_knn`) and token overlap of the queries (`results/tables/token_overlap_*.csv`).

## using the selected LAKNs
paste this into your AI before running experiments:

```
Before changing or interpreting anything, read results/replication_choices.md (decisions in effect) and configs/matrice.yaml. Main LAKN sets (800 facts) are results/neurons/mbert_amig_{L7,L13,perlang}_800.json and results/neurons/mgpt_amig_geo_{L7,L13,perlang}_800.json. Neurons are [layer, index] pairs, layer 0-based (mBERT 12 layers, mGPT 24).
```
