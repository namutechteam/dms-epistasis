# Structure-informed prediction of double-mutant effects beyond a global thermodynamic model

Code, processed data and stored results for this study.

Everything needed to check the reported numbers is in this repository; the
largest file is 44.5 MB, so no Git LFS is required.

## What is here

```
scripts/            Analysis code, one script per analysis (see scripts/README.md)
verify.py           Fast check of the headline numbers (under a minute)
figures/            Figs. 1-6 as submitted, all drawn by scripts/make_figures.py
additional_files/   Additional files 2-6 of the article
data/frozen/        Frozen analysis table and baseline out-of-fold predictions
data/model_runs/    Stored numerical results of every analysis script
data/tsuboyama/     Processed tables for the independent proteolysis dataset
data/mochi_all_systems.csv   Residual reliability for the five phenotype datasets
```

`additional_files/` holds Additional file 2 (feature dictionary), 3 (frozen
fold assignments), 4 (row-level out-of-fold predictions), 5 (analysis
manifest linking each reported value to its script and output) and 6 (figure
source data). Additional file 1 (supporting information) is distributed with
the article.

## Install

Python 3.11 or newer.

```
python -m venv .venv
. .venv/bin/activate        # Linux, macOS
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

`verify.py` and `make_figures.py` were last run with Python 3.12.13,
numpy 1.26.4, pandas 2.3.3, matplotlib 3.10.8, xgboost 3.2.0 and
scikit-learn 1.6.1. The networks were trained with PyTorch 2.9.1 on CPU.

## Fast verification

```
python verify.py
```

This recomputes the headline numbers from the frozen table and the stored
out-of-fold predictions and prints each one beside the value in the
manuscript. It fits no models. Results that require refitting (network search,
permutation tests, reapplication, reliability, the proteolysis dataset) are
read from `data/model_runs/` and marked `[read]`.

## The frozen analysis table

`data/frozen/gb1_binding_frozen.parquet` holds the 494,487 GB1 double mutants
with all 113 model inputs, the reference-model predictions and the frozen
position-pair fold assignments. `additional_files/Additional_file_2_feature_dictionary.tsv`
defines the 113 inputs. The remaining columns are `pos_a`, `aa_a`, `pos_b`,
`aa_b` (the two substitutions; positions are 0-based), `pos_pair` (the
grouping unit for cross-validation), `fold` (the frozen assignment),
`training_set` (whether the variant was in the reference model's own fitting
set), `observed_fitness`, `predicted_fitness` (the reference model), `resid`
(observed minus reference, the regression target), `eps_hat` (the estimated
pair epistasis) and `f_additive` (the sum of the two single-mutant effects).

The column `d_ca` keeps its original name but holds the distance between the
first heavy atoms listed for the two residues, which is the backbone N-N
distance (see Methods and Additional file 2).

## Full reproduction

Rebuilding the frozen tables needs the published source data, which are not
redistributed here:

| Input | Source | Place at |
|---|---|---|
| Fitness tables and three-state MoCHI fits (`GB1__Binding.RData`, `GRB2-SH3__*.RData`, `*_predicted_fitness.txt`) | `Data.zip` of the DoubleDeepMS release accompanying Faure et al., *Nature* 2022;604:175-83 | `data/fitness/`, `data/mochi_fits/` |
| Structures 2GB1, 1FCC (GB1) and 2VWF (GRB2-SH3), with solvent accessibility and depth annotations | Protein Data Bank | `data/pdb/` |
| FoldX scan, EVE scores and alignment frequencies for GB1 | FoldX 5, EVE (Frazer et al. 2021), Pfam PF01378 | `data/extra/` |
| Mega-scale proteolysis K50 and free-energy tables, AlphaFold models | Tsuboyama et al., *Nature* 2023;620:434-44; Zenodo [10.5281/zenodo.7992926](https://doi.org/10.5281/zenodo.7992926) (`K50_dG_tables.zip`, `Data_tables_for_figs.zip`, `AlphaFold_model_PDBs.zip`) | `data/tsuboyama_raw/` |

The main steps are below; the full list of 21 steps, with commands and
approximate run times, is in [`scripts/README.md`](scripts/README.md).

| Step | Command |
|---|---|
| Build the frozen table | `python scripts/freeze_dataset.py` |
| Baseline | `python scripts/baseline_frozen.py` |
| Network search | `python scripts/search_stage1.py` and `search_stage2.py` |
| Nested stacking | `python scripts/stack_bilinear.py` |
| Permutation null and stacked score | `python scripts/permutation_null.py` |
| Figures and figure source data | `python scripts/make_figures.py --source-data` |

## Evaluation

All model evaluation groups variants by mutated position pair: a pair seen in
training never appears in the evaluation fold. The fold assignments are frozen
in `additional_files/Additional_file_3_fold_assignments.tsv` and are read from
the frozen table by every script, so they cannot drift between runs.
Confidence intervals come from a paired bootstrap resampling position pairs,
implemented in `scripts/bootstrap_judgment.py`.

The reference-model fit is taken as published and is not refitted in the main
analysis, so the reported improvement is a correction of a fixed reference
rather than full-pipeline generalisation to unseen position pairs.
`scripts/split_overlap.py` quantifies the resulting overlap and
`scripts/mochi_coupling.py` tests what a coupling-enabled refit of that
reference would absorb.

## License

Code is released under the MIT License (`LICENSE`). The data files - the
frozen analysis tables, the out-of-fold predictions, the fold assignments, the
stored results and the figure source data - are released under the Creative
Commons Attribution 4.0 International licence (`LICENSE-DATA`). The underlying
measurements are from the published sources cited above and remain under their
own terms.
