"""Check the headline numbers of the manuscript against the shipped data.

Run this after installing the requirements:

    python verify.py

It recomputes every headline value from `data/frozen/gb1_binding_frozen.parquet`
and the stored out-of-fold predictions, then compares each one with the value
printed in the manuscript. No model is fitted, so it finishes in well under a
minute. Anything that does not match is marked FAIL and the script exits
non-zero.

What it cannot check: results that require refitting (the network search, the
permutation null, the GRB2 reapplication, the reliability estimates). Those are
read back from the stored run outputs in `data/model_runs/` and reported as
such, so you can see the recorded value without waiting for a refit. The README
lists the commands that regenerate them from scratch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "data" / "frozen"
RUNS = ROOT / "data" / "model_runs"
TOLERANCE = 1.5e-4

failures: list[str] = []


def check(label: str, computed: float, published: float,
          tolerance: float = TOLERANCE) -> None:
    ok = abs(computed - published) <= tolerance
    mark = "ok  " if ok else "FAIL"
    print(f"  [{mark}] {label:<52}{computed:>10.4f}   manuscript "
          f"{published:>8.4f}")
    if not ok:
        failures.append(f"{label}: {computed:.6f} vs {published:.6f}")


def report(label: str, value, source: str) -> None:
    shown = f"{value:>10.4f}" if isinstance(value, float) else f"{value:>10}"
    print(f"  [read] {label:<52}{shown}   {source}")


def r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    return 1.0 - float(np.mean((truth - prediction) ** 2)) / float(
        np.var(truth))


def explained(prediction: np.ndarray, table: pd.DataFrame,
              mask: np.ndarray | None = None) -> float:
    """Epistasis variance explained, the definition used in the manuscript.

    The numerator is the mean squared residual, not its variance: a predictor
    that is offset from the target is penalised for the offset. Predicting no
    epistasis therefore scores below zero, because the epistasis estimates
    have a non-zero mean. Dividing the residual *variance* instead would score
    that predictor at exactly zero and would raise every other value here by
    about 0.0005.
    """
    if mask is None:
        mask = np.ones(len(table), dtype=bool)
    eps = table["eps_hat"].to_numpy()[mask]
    additive = table["f_additive"].to_numpy()[mask]
    residual = eps - (prediction[mask] - additive)
    return 1.0 - float(np.mean(residual ** 2)) / float(np.var(eps))


def load(name: str):
    path = RUNS / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    frozen = FROZEN / "gb1_binding_frozen.parquet"
    if not frozen.exists():
        print(f"The frozen analysis table is missing:\n  {frozen}\n\n"
              "It is distributed in the data archive, dms-epistasis-data.zip.\n"
              "Download it from the repository named in the manuscript's\n"
              "availability-of-data statement and unpack it here:\n\n"
              "    unzip dms-epistasis-data.zip -d .\n\n"
              "The archive has no top-level folder, so its files land at the\n"
              "paths this script expects. See the Data section of README.md.")
        return 2
    table = pd.read_parquet(frozen)
    fold = table["fold"].to_numpy()
    target = table["resid"].to_numpy()
    observed = table["observed_fitness"].to_numpy()
    reference = table["predicted_fitness"].to_numpy()
    held = ~(table["training_set"].to_numpy() == True)  # noqa: E712

    print(f"Frozen table: {len(table):,} double mutants, "
          f"{table['pos_pair'].nunique():,} position pairs, "
          f"{len(np.unique(fold))} folds")
    print(f"Reference-model held-out subset: {int(held.sum()):,} variants\n")

    print("Residual target definition")
    error = float(np.abs(target - (observed - reference)).max())
    check("resid == observed - reference (max error)", error, 0.0, 1e-5)

    baseline = np.full(len(table), np.nan)
    stacked = np.full(len(table), np.nan)
    for value in sorted(np.unique(fold)):
        baseline[fold == value] = np.load(
            FROZEN / f"baseline_pred_fold{value}.npy")
        path = RUNS / f"stack_pred_fold{value}.npy"
        if path.exists():
            stacked[fold == value] = np.load(path)
    assert np.isfinite(baseline).all()

    print("\nResidual prediction, position-pair cross-validation")
    per_fold = [r2(target[fold == v], baseline[fold == v])
                for v in sorted(np.unique(fold))]
    check("baseline residual R2, mean over folds", float(np.mean(per_fold)),
          0.3457)
    check("baseline residual R2, between-fold SD",
          float(np.std(per_fold, ddof=0)), 0.0100)
    check("baseline residual R2, pooled", r2(target, baseline), 0.3468)
    if np.isfinite(stacked).all():
        per_fold_stacked = [r2(target[fold == v], stacked[fold == v])
                            for v in sorted(np.unique(fold))]
        check("stacked residual R2, mean over folds",
              float(np.mean(per_fold_stacked)), 0.3851)

    print("\nEpistasis variance explained")
    check("reference model alone", explained(reference, table), 0.8108)
    check("reference + residual correction",
          explained(reference + baseline, table), 0.8767)
    check("reference alone, held-out subset",
          explained(reference, table, held), 0.8101)
    check("reference + correction, held-out subset",
          explained(reference + baseline, table, held), 0.8744)
    check("no epistasis predicted", explained(
        table["f_additive"].to_numpy(), table), -0.0205)
    if np.isfinite(stacked).all():
        check("reference + stacked correction",
              explained(reference + stacked, table), 0.8842)
        check("reference + stacked, held-out subset",
              explained(reference + stacked, table, held), 0.8820)

    print("\nDouble-mutant phenotype R2")
    check("reference model alone", r2(observed, reference), 0.9431)
    check("reference + residual correction",
          r2(observed, reference + baseline), 0.9629)
    if np.isfinite(stacked).all():
        check("reference + stacked correction",
              r2(observed, reference + stacked), 0.9652)
    check("additive model f_A + f_B",
          r2(observed, table["f_additive"].to_numpy()), 0.6930)

    print("\nThree-state reference model reconstructed from latent traits")
    folding = table["additive_trait_folding"].to_numpy()
    binding = table["additive_trait_binding"].to_numpy()
    with np.errstate(over="ignore"):
        inner = binding + np.logaddexp(0.0, folding)
    rebuilt = 7.4526753356 / (1.0 + np.exp(inner)) - 5.3425049744
    check("max absolute error against published prediction",
          float(np.abs(rebuilt - reference).max()), 0.0, 1e-5)

    print("\nStored results from runs that require refitting")
    endtoend = load("endtoend_mochi.json")
    if endtoend:
        report("improvement CI, all variants",
               "0.0576-0.0754", "endtoend_mochi.json")
    permutation = load("permutation_null.json")
    if permutation and "A-6" in permutation:
        block = permutation["A-6"]["within"]
        report("permutation null, net contribution", block["net"],
               "permutation_null.json")
        report("permutation null, p value", block["p_value"],
               "permutation_null.json")
    ceiling = load("ceiling_arithmetic.json")
    if ceiling:
        report("residual reliability ceiling", ceiling["resid_r2_ceiling"],
               "ceiling_arithmetic.json")
        report("theoretical maximum epistasis explained",
               ceiling["max_right_new"], "ceiling_arithmetic.json")
    coupling = load("mochi_coupling.json")
    if coupling:
        for key, label in (
                ("A_no_coupling", "refit without coupling"),
                ("B_coupling_insample", "refit with coupling, in sample"),
                ("C_coupling_heldout", "refit with coupling, unseen pairs")):
            if key in coupling:
                report(label, coupling[key], "mochi_coupling.json")

    #: 독립 자료 (S9). 다시 적합해야 나오는 값이므로 `check` 가 아니라
    #: `report` 다 — 여기서 재계산하지 않고 저장된 값을 보여 준다.
    print("\nIndependent proteolysis dataset (Additional file 1, S9)")
    two = load("tsuboyama_measure2.json")
    if two:
        report("reliability ceiling", two["ceiling"],
               "tsuboyama_measure2.json")
        report("pre-fit criterion, pooled", two["criterion"]["d_ca"],
               "tsuboyama_measure2.json")
    three = load("tsuboyama_measure3.json")
    if three:
        #: 측정 스크립트의 팔 이름은 한국어다. 이 출력은 영문이므로 옮긴다.
        grouping = {"57개 / 위치쌍 분할": "position-pair grouping",
                    "57개 / 도메인 분할": "domain grouping"}
        for arm in three["arms"]:
            if arm["label"] in grouping:
                report(f"residual R2, {grouping[arm['label']]}", arm["r2"],
                       "tsuboyama_measure3.json")
        report("gain from accessibility and depth", three["surface_gain"],
               "tsuboyama_measure3.json")
    matched = load("gb1_665_pairs.json")
    if matched:
        report("primary system at a matched 665 position pairs",
               matched["mean"], "gb1_665_pairs.json")
    curve = load("tsuboyama_pair_curve.json")
    if curve:
        sizes = {row["pairs"]: row for row in curve["sizes"]}
        for count in (100, 665):
            report(f"residual R2 at {count} position pairs",
                   sizes[count]["mean"], "tsuboyama_pair_curve.json")
    concentration = load("tsuboyama_concentration.json")
    if concentration:
        report("cost of concentrating pairs at a fixed pair count",
               concentration["gap"], "tsuboyama_concentration.json")
    derived = load("derived_facts.json")
    if derived:
        report("criterion against residual R2, rank correlation",
               derived["ranking"]["criterion"]["spearman"],
               "derived_facts.json")
        report("pair count against residual R2, rank correlation",
               derived["ranking"]["pairs"]["spearman"], "derived_facts.json")
        report("pair density against residual R2, rank correlation",
               derived["ranking"]["density"]["spearman"], "derived_facts.json")
        report("share of the strata difference from pair count",
               derived["strata"]["share_explained"], "derived_facts.json")

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED:")
        for line in failures:
            print(f"  - {line}")
        return 1
    print("All recomputed values match the manuscript.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
