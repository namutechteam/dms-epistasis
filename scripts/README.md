# Analysis scripts

Every analysis in the article is one script in this folder. Run them from the
repository root, in the order below. The input data they need, and where to
place it, are listed under "Full reproduction" in the
[top-level README](../README.md).

| Step | Command | Approximate time |
|---|---|---|
| Build the frozen table | `python scripts/freeze_dataset.py` | 15 min |
| Baseline | `python scripts/baseline_frozen.py` | 10 min |
| Reference-model comparison | `python scripts/endtoend_mochi.py` | 2 min |
| Replicate reliability | `python scripts/reliability_audit.py` | 10 min |
| Reliability, all datasets | `python scripts/mochi_all_systems.py` | 20 min |
| Ceiling arithmetic | `python scripts/ceiling_arithmetic.py` | 1 min |
| Lookup baselines and residual definitions | `python scripts/review_definitions.py`, `scripts/lookup_rules.py` | 10 min |
| Split overlap audit | `python scripts/split_overlap.py` | 2 min |
| Network search | `python scripts/search_stage1.py` and `search_stage2.py` | 4 h |
| Nested stacking | `python scripts/stack_bilinear.py` | 2.5 h |
| Permutation null and stacked score | `python scripts/permutation_null.py` | 3 h |
| GRB2 reapplication and structure check | `python scripts/transfer_grb2.py`, `scripts/grb2_structure_check.py` | 30 min |
| Reduced-data control | `python scripts/subsample_repeats.py --repeats 5` | 30 min |
| Feature importance | `python scripts/feature_importance.py` | 15 min |
| Coupling-enabled refit control | `python scripts/mochi_coupling.py` | 40 min |
| Feature ladders of Fig. 2 | `python scripts/ablation_frozen.py` | 1 h |
| Proteolysis dataset: build | `python scripts/tsuboyama_build2.py`, `scripts/tsuboyama_surface.py` | 30 min |
| Proteolysis dataset: reliability, criterion, prediction | `python scripts/tsuboyama_measure2.py`, `tsuboyama_measure3.py`, `tsuboyama_strata.py` | 1 h |
| Position-pair curves and controls | `python scripts/gb1_pair_curve.py`, `gb1_665_pairs.py`, `range_matched_gb1.py`, `tsuboyama_pair_curve.py`, `tsuboyama_concentration.py` | 3 h |
| Cross-dataset facts (Tables S22, S25) | `python scripts/derived_facts.py` | 1 min |
| Figures and figure source data | `python scripts/make_figures.py --source-data` | 1 min |

Times are for four CPU threads. `stack_bilinear.py` and `permutation_null.py`
write per-fold checkpoints and resume where they stopped.
`scripts/freeze_dataset.py` resolves coordinate offsets between data sources
by maximising wild-type amino-acid agreement and stops if agreement falls
below 0.9, so a mismatched input fails loudly rather than silently.
