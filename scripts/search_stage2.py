"""단계 2 — 거리 변조 대칭 이중선형 결합. 탐색 4회 후 5겹 판정.

`DESIGN.md` §"쌍 결합" 의 등록된 형태를 그대로 쓴다:

    M(c) = 쌍 특성 c 로 만든 d×d 행렬,  M_sym = ½(M + Mᵀ)
    ε̂ = h_Aᵀ M_sym h_B + g(c)

가산 항이 없는 것도 등록된 설계다. 임의로 더하지 않는다.

`STAGE1_SEARCH.md`: 대칭 MLP 는 탐색 4회를 받고도 0.2507 로 기준선 0.3457 을
−0.0950 차로 못 넘었다. 단계 2 는 설계 가설의 핵심(곱 형태 + 거리 변조)이
그 격차를 메우는지만 본다.

규칙은 단계 1 과 같다:

- 격자는 **4점**. 결합 행렬이 hidden³ 으로 커지므로 용량 중심으로 흔든다
- 탐색은 **fold 1 의 train 내부 validation** 으로만 한다. test 는 안 쓴다
- 탐색은 epoch 20, 고른 설정 하나만 epoch 60 / patience 6 으로 5겹
- 실제 돌린 횟수를 보고한다

실행: python scripts/search_stage2.py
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
    head="bilinear", folds="1", valid_fraction=0.15, seed=11, threads=4,
    no_symmetry=False, no_sigma_weight=False, verbose=False, tag="",
)
#: 4점. coupling 가중치가 hidden³ 이라 hidden 32 → 96 이면 32k → 884k 다.
GRID = [
    dict(hidden=32, lr=1e-3, dropout=0.1, batch=1024),
    dict(hidden=64, lr=1e-3, dropout=0.1, batch=1024),
    dict(hidden=96, lr=1e-3, dropout=0.1, batch=1024),
    dict(hidden=64, lr=3e-4, dropout=0.0, batch=512),
]
STAGE1 = 0.2507


def namespace(**overrides) -> argparse.Namespace:
    return argparse.Namespace(**{**BASE, **overrides})


def main() -> int:
    data = build()
    print(f"자료 {len(data['target']):,}쌍  (머리: bilinear, 대칭 구성 보장)\n")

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
          f"dropout {best['dropout']}, batch {best['batch']}  (탐색 4회)")

    print("\n=== 선택한 설정으로 5겹 (epoch 60, patience 6) ===")
    chosen = {k: best[k] for k in ("hidden", "lr", "dropout", "batch")}
    results = []
    for fold in (1, 2, 3, 4, 5):
        args = namespace(**chosen, max_epochs=60, patience=6, tag="stage2")
        result = run_fold(data, fold, args)
        results.append(result)
        print(f"  fold {fold}: test R² {result['test_r2']:+.4f} "
              f"(valid {result['valid_r2']:+.4f}, 최적 epoch {result['best_epoch']}, "
              f"{result['seconds']:.0f}초)", flush=True)

    scores = [r["test_r2"] for r in results]
    mean, sd = float(np.mean(scores)), float(np.std(scores))
    print(f"\ntest R² {mean:+.4f} ± {sd:.4f}")
    print(f"  단계 1 (대칭 MLP, 탐색 4회) {STAGE1:.4f} 대비 {mean - STAGE1:+.4f}")
    print(f"  기준선 {BASELINE:.4f} 대비 {mean - BASELINE:+.4f}")
    print(f"  상한 {CEILING:.3f} 의 {mean / CEILING * 100:.1f}%, 목표 {TARGET:.4f}")
    print(f"\n판정: 기준선을 {'넘었다' if mean > BASELINE else '넘지 못했다'}.")

    out = ROOT / "data" / "model_runs"
    out.mkdir(exist_ok=True)
    (out / "stage2_search.json").write_text(
        json.dumps({"grid": GRID, "trials": trials, "chosen": chosen,
                    "results": results, "mean": mean, "sd": sd,
                    "stage1": STAGE1, "baseline": BASELINE, "target": TARGET},
                   ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
