"""단계 1 의 탐색 예산을 기준선과 맞춘 뒤 다시 판정한다.

`STAGE1.md`: 대칭 MLP 가 R² 0.2048 로 기준선 0.3457 을 못 넘었다. 그런데 모델은
하이퍼파라미터 탐색을 **0회** 받았다. 등록한 공정성 조건("비교 가능한 탐색 예산")을
모델 쪽에 적용하지 않은 상태였고, 그것은 EpiSAR-X 에서 제안 모델 0회 대 기준선
4회였던 불공정과 같은 형태다.

규칙:

- 격자는 **4점**. EpiSAR-X 의 ``XGB_GRID`` 와 같은 수이고 넘기지 않는다
- 탐색은 **fold 1 의 train 내부 validation** 으로만 한다. test 는 어느 경로로도
  들어가지 않는다
- 탐색은 짧은 예산(epoch 20)으로 순위만 매기고, 고른 설정 하나만 전체 예산
  (epoch 60, patience 6)으로 5겹을 돌린다
- 실제 돌린 횟수를 보고한다

실행: python scripts/search_stage1.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import BASELINE, CEILING, TARGET, build, run_fold  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

BASE = dict(
    head="mlp", folds="1", valid_fraction=0.15, seed=11, threads=4,
    no_symmetry=False, no_sigma_weight=False, verbose=False, tag="",
)
#: 4점. 용량과 학습률을 주로 흔든다 — 단계 1 의 미달 원인 후보가 그 둘이다.
GRID = [
    dict(hidden=64, lr=1e-3, dropout=0.1, batch=1024),
    dict(hidden=192, lr=1e-3, dropout=0.1, batch=1024),
    dict(hidden=192, lr=3e-4, dropout=0.0, batch=512),
    dict(hidden=384, lr=5e-4, dropout=0.1, batch=2048),
]


def namespace(**overrides) -> argparse.Namespace:
    values = {**BASE, **overrides}
    return argparse.Namespace(**values)


def main() -> int:
    data = build()
    print(f"자료 {len(data['target']):,}쌍\n")

    print("=== 탐색 (fold 1, epoch 20, train 내부 validation 으로만 선택) ===")
    trials = []
    for index, point in enumerate(GRID, start=1):
        args = namespace(**point, max_epochs=20, patience=5)
        result = run_fold(data, 1, args)
        trials.append({**point, "valid_r2": result["valid_r2"],
                       "test_r2_fold1": result["test_r2"],
                       "best_epoch": result["best_epoch"],
                       "seconds": result["seconds"],
                       "n_parameters": result["n_parameters"]})
        print(f"  {index}/4 hidden {point['hidden']:>3} lr {point['lr']:.0e} "
              f"dropout {point['dropout']:.1f} batch {point['batch']:>4} → "
              f"valid R² {result['valid_r2']:+.4f}  "
              f"({result['seconds']:.0f}초, 파라미터 {result['n_parameters']:,})",
              flush=True)

    best = max(trials, key=lambda t: t["valid_r2"])
    print(f"\n선택: hidden {best['hidden']}, lr {best['lr']:.0e}, "
          f"dropout {best['dropout']}, batch {best['batch']}"
          f"  (validation 기준, 탐색 4회)")

    print("\n=== 선택한 설정으로 5겹 (epoch 60, patience 6) ===")
    chosen = {k: best[k] for k in ("hidden", "lr", "dropout", "batch")}
    results = []
    for fold in (1, 2, 3, 4, 5):
        args = namespace(**chosen, max_epochs=60, patience=6)
        result = run_fold(data, fold, args)
        results.append(result)
        print(f"  fold {fold}: test R² {result['test_r2']:+.4f} "
              f"(valid {result['valid_r2']:+.4f}, 최적 epoch {result['best_epoch']}, "
              f"{result['seconds']:.0f}초)", flush=True)

    scores = [r["test_r2"] for r in results]
    mean, sd = float(np.mean(scores)), float(np.std(scores))
    print(f"\ntest R² {mean:+.4f} ± {sd:.4f}")
    print(f"  탐색 0회였던 단계 1: 0.2048 → {mean:+.4f} ({mean - 0.2048:+.4f})")
    print(f"  기준선 {BASELINE:.4f} 대비 {mean - BASELINE:+.4f}")
    print(f"  상한 {CEILING:.3f} 의 {mean / CEILING * 100:.1f}%, 목표 {TARGET:.4f}")
    verdict = "넘었다" if mean > BASELINE else "넘지 못했다"
    print(f"\n판정: 기준선을 {verdict}.")

    out = ROOT / "data" / "model_runs"
    out.mkdir(exist_ok=True)
    (out / "stage1_search.json").write_text(
        json.dumps(
            {"grid": GRID, "trials": trials, "chosen": chosen,
             "results": results, "mean": mean, "sd": sd,
             "baseline": BASELINE, "target": TARGET},
            ensure_ascii=False, indent=1,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
