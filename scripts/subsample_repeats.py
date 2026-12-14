"""A-5 — 축소 대조군에 추출 반복을 넣는다.

리뷰 지적: 다섯 크기 각각 1회 추출이고 표시된 ± 는 fold 간 변동이다. **추출
자체의 변동**은 측정되지 않았다. 크기당 여러 번 재추출하면 "자료량이 전이 실패의
원인이 아니다"라는 논지가 훨씬 강해진다.

원래 논지: GRB2 Abundance 0.0059 / Binding 0.0314 인데, GB1 을 같은 크기로 줄여도
0.2813 / 0.2646 이 나온다. 따라서 자료량이 원인이 아니다.

여기서는 크기당 **반복 추출**을 하고 두 변동을 분리해 보고한다.

- fold 간 변동 (한 번의 추출 안에서)
- **추출 간 변동** (같은 크기를 다시 뽑았을 때)

위치쌍은 그대로 두고 위치쌍 **안에서** 쌍을 줄인다 — 위치쌍 수를 줄이면 cluster
수가 같이 바뀌어 비교가 흐려진다.

실행: python scripts/subsample_repeats.py [--repeats 5]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stack_bilinear import baseline_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
#: GRB2 두 표현형의 실제 크기와 그 위아래
SIZES = [32_258, 62_189, 125_000, 250_000]
GRB2 = {"GRB2 Binding": (32_258, 0.0314, 0.474),
        "GRB2 Abundance": (62_189, 0.0059, 0.637)}


def r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    variance = float(np.mean((truth - truth.mean()) ** 2))
    return 1.0 - float(np.mean((truth - prediction) ** 2)) / variance


def draw(cluster: np.ndarray, size: int, total: int, seed: int) -> np.ndarray:
    """위치쌍 비율을 유지하며 각 위치쌍 안에서 쌍을 뽑는다."""
    rng = np.random.default_rng(seed)
    keep = np.zeros(total, dtype=bool)
    share = size / total
    for _, index in pd.Series(np.arange(total)).groupby(cluster):
        values = index.to_numpy()
        take = max(int(round(len(values) * share)), 1)
        keep[rng.choice(values, size=min(take, len(values)), replace=False)] = True
    return keep


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    options = parser.parse_args()

    matrix, target, fold = baseline_matrix()
    table = pd.read_parquet(
        ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet")
    cluster = table["pos_pair"].to_numpy()
    total = len(target)
    n_clusters = len(np.unique(cluster))
    print(f"GB1 전체 {total:,}쌍, 위치쌍 {n_clusters:,}개 "
          f"(위치쌍당 {total / n_clusters:.0f})")
    print(f"크기 {len(SIZES)}개 × 추출 {options.repeats}회 × fold 5겹 = "
          f"적합 {len(SIZES) * options.repeats * 5}회\n")

    rows = []
    for size in SIZES:
        started = time.perf_counter()
        per_draw = []
        for repeat in range(options.repeats):
            keep = draw(cluster, size, total, seed=size * 100 + repeat)
            scores = []
            for value in sorted(np.unique(fold)):
                test = keep & (fold == value)
                train = keep & (fold != value)
                model = XGBRegressor(
                    n_estimators=400, max_depth=7, learning_rate=0.08,
                    subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                    n_jobs=4, random_state=0, verbosity=0)
                model.fit(matrix[train], target[train])
                scores.append(r2(target[test], model.predict(matrix[test])))
            per_draw.append({"repeat": repeat, "n": int(keep.sum()),
                             "mean": float(np.mean(scores)),
                             "fold_sd": float(np.std(scores))})
            print(f"    크기 {size:>7,} 추출 {repeat + 1}/{options.repeats}: "
                  f"R² {np.mean(scores):+.4f} (fold sd {np.std(scores):.4f})",
                  flush=True)

        means = [d["mean"] for d in per_draw]
        across = float(np.std(means))
        within = float(np.mean([d["fold_sd"] for d in per_draw]))
        actual = int(np.mean([d["n"] for d in per_draw]))
        rows.append({"size": size, "actual": actual,
                     "per_cluster": actual / n_clusters,
                     "mean": float(np.mean(means)),
                     "sd_across_draws": across, "sd_across_folds": within,
                     "draws": per_draw,
                     "seconds": time.perf_counter() - started})
        print(f"  크기 {size:>7,} ({actual / n_clusters:>5.0f}/위치쌍): "
              f"R² {np.mean(means):+.4f}  "
              f"추출 간 sd {across:.4f}  fold 간 sd {within:.4f}  "
              f"[{time.perf_counter() - started:.0f}초]\n", flush=True)

    print("=== 요약 ===")
    print(f"  {'크기':>9}{'위치쌍당':>9}{'R²':>10}{'추출 간 sd':>12}{'fold 간 sd':>12}")
    for row in rows:
        print(f"  {row['actual']:>9,}{row['per_cluster']:>9.0f}"
              f"{row['mean']:>+10.4f}{row['sd_across_draws']:>12.4f}"
              f"{row['sd_across_folds']:>12.4f}")

    print("\n=== GRB2 와의 대조 ===")
    for name, (size, value, ceiling) in GRB2.items():
        match = min(rows, key=lambda r: abs(r["actual"] - size))
        spread = match["sd_across_draws"]
        margin = match["mean"] - value
        sigma = margin / spread if spread > 0 else float("inf")
        print(f"  {name:<16} R² {value:+.4f} (상한 {ceiling} 의 "
              f"{value / ceiling * 100:.1f}%)")
        print(f"    같은 크기 GB1   R² {match['mean']:+.4f} ± {spread:.4f} "
              f"(추출 간) → 격차 {margin:+.4f} = **{sigma:.1f}σ**")

    print("\n  추출 간 sd 가 격차보다 훨씬 작으면 '자료량 때문'이 아니라는 논지가")
    print("  추출 운에 기대지 않는다는 뜻이다.")

    out = ROOT / "data" / "model_runs" / "subsample_repeats.json"
    out.write_text(json.dumps({"repeats": options.repeats, "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
