"""A-7 후속 — `d_ca` 가 실제로는 N–N 거리였다. 고친 뒤 영향을 잰다.

`freeze_dataset.py` 는 `atoms_by_residue` 의 첫 원소를 Cα 로 보고 거리를
계산했는데, 그것은 PDB 파일 순서상 **N** 이다 (2gb1 의 56잔기 모두 N 이 먼저
온다). 그래서 동결 자료의 특성 `d_ca` 는 **Cα–Cα 가 아니라 N–N** 이었다.

| | 값 |
|---|---|
| 두 거리의 상관 | 0.976 |
| 최대 차 | 2.95 Å |

특성으로서는 거의 같은 정보이므로 성능은 거의 안 움직일 것으로 예상된다. 그러나
**문서의 서술이 틀렸으므로** 고치고, 고친 값으로 기준선을 다시 적합해 수치가
얼마나 움직이는지 보고한다. 움직이면 그 값을 쓰고, 안 움직이면 그 사실을 적는다.

실행: python scripts/dca_bugfix_impact.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stack_bilinear import baseline_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OFFSET = 2


def ca_coordinates(path: Path, chains: set[str]) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    seen_model = False
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            seen_model = True
            continue
        if seen_model or not line.startswith("ATOM"):
            continue
        if line[21] not in chains or line[12:16].strip() != "CA":
            continue
        number = int(line[22:26])
        if number not in out:
            out[number] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return out


def r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    variance = float(np.mean((truth - truth.mean()) ** 2))
    return 1.0 - float(np.mean((truth - prediction) ** 2)) / variance


def fit(matrix: pd.DataFrame, target: np.ndarray,
        fold: np.ndarray) -> tuple[float, float, list[float]]:
    scores = []
    for value in sorted(np.unique(fold)):
        test = fold == value
        model = XGBRegressor(
            n_estimators=400, max_depth=7, learning_rate=0.08, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, n_jobs=4, random_state=0,
            verbosity=0)
        model.fit(matrix[~test], target[~test])
        scores.append(r2(target[test], model.predict(matrix[test])))
    return float(np.mean(scores)), float(np.std(scores)), scores


def main() -> int:
    table = pd.read_parquet(
        ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet")
    matrix, target, fold = baseline_matrix()

    coords = ca_coordinates(ROOT / "data" / "pdb" / "2gb1.pdb", {"A", " "})
    true_ca = np.array([
        float(np.linalg.norm(coords[a + OFFSET] - coords[b + OFFSET]))
        if (a + OFFSET in coords and b + OFFSET in coords) else np.nan
        for a, b in zip(table["pos_a"], table["pos_b"], strict=True)])
    stored = table["d_ca"].to_numpy()

    ok = np.isfinite(true_ca) & np.isfinite(stored)
    print(f"동결 자료 {len(table):,}쌍")
    print(f"저장된 d_ca 대 진짜 Cα: 상관 "
          f"{float(np.corrcoef(true_ca[ok], stored[ok])[0, 1]):.5f}, "
          f"최대 차 {float(np.max(np.abs(true_ca[ok] - stored[ok]))):.3f} Å")
    print(f"  저장값은 N–N 거리다 (잔기별 첫 중원자가 56개 모두 N)\n")

    print("=== 기준선 재적합 (특성 113개, 동결 fold) ===")
    before_mean, before_sd, before = fit(matrix, target, fold)
    print(f"  저장된 d_ca (= N–N)  R² {before_mean:+.4f} ± {before_sd:.4f}")

    corrected = matrix.copy()
    corrected["d_ca"] = true_ca
    after_mean, after_sd, after = fit(corrected, target, fold)
    print(f"  고친 d_ca (= 진짜 Cα) R² {after_mean:+.4f} ± {after_sd:.4f}")
    print(f"  차이 {after_mean - before_mean:+.4f}")

    both = corrected.copy()
    both["d_nn"] = stored
    both_mean, both_sd, both_scores = fit(both, target, fold)
    print(f"  둘 다 넣으면 (114개)   R² {both_mean:+.4f} ± {both_sd:.4f} "
          f"({both_mean - before_mean:+.4f})")

    print("\n=== 위치쌍별 잔차 sd 와의 상관 (A-7 정의 확정) ===")
    frame = pd.DataFrame({
        "pos_pair": table["pos_pair"].to_numpy(),
        "d_ca_true": true_ca, "d_nn": stored,
        "d_min": table["d_min"].to_numpy(),
        "resid": target,
    }).dropna()
    grouped = frame.groupby("pos_pair").agg(
        d_ca_true=("d_ca_true", "first"), d_nn=("d_nn", "first"),
        d_min=("d_min", "first"), sd=("resid", "std"), n=("resid", "size"))
    grouped = grouped[grouped["sd"].notna()]
    print(f"  위치쌍 {len(grouped):,}개 (쌍당 변이체 최소 {int(grouped['n'].min())}개 "
          f"— 변이체 수 하한은 쟁점이 되지 않는다)")
    correlations = {}
    for column, label in (("d_ca_true", "진짜 Cα–Cα"), ("d_nn", "N–N (저장값)"),
                          ("d_min", "최소 중원자")):
        value = float(np.corrcoef(grouped[column], grouped["sd"])[0, 1])
        correlations[column] = value
        print(f"    corr({label:<14}, 위치쌍별 잔차 sd) = {value:+.3f}")
    print(f"\n  CEILING_07 의 보고값 −0.248 은 `structure_transfer.py` 가 **진짜 Cα**")
    print(f"  로 따로 계산한 값이고, 그 스크립트의 잔차 표에서 나왔다. 동결 자료의")
    print(f"  진짜 Cα 로 다시 내면 {correlations['d_ca_true']:+.3f} 다.")

    out = {"corr_stored_vs_true": float(np.corrcoef(true_ca[ok], stored[ok])[0, 1]),
           "max_gap": float(np.max(np.abs(true_ca[ok] - stored[ok]))),
           "baseline_stored": {"mean": before_mean, "sd": before_sd,
                               "folds": before},
           "baseline_corrected": {"mean": after_mean, "sd": after_sd,
                                  "folds": after},
           "baseline_both": {"mean": both_mean, "sd": both_sd,
                             "folds": both_scores},
           "correlations": correlations,
           "min_variants_per_pair": int(grouped["n"].min())}
    path = ROOT / "data" / "model_runs" / "dca_bugfix_impact.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n저장: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
