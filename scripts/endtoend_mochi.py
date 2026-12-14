"""B0 — 발표된 모형(MoCHI) 대비 개선을 끝에서 끝까지 측정한다.

이틀 동안 모든 판정을 **내가 만든 기준선 0.3457** 에 대고 했다. 그것은 발표된
모델이 아니다. 기존 연구의 모델은 MoCHI 이고, 우리 잔차 모형은 그것과 경쟁하는
것이 아니라 그 **위에 얹히는** 것이다. 그러므로 논문의 표 1 이 될 숫자는
"잔차 R²" 가 아니라 **f_AB 예측 정확도: MoCHI 단독 대 MoCHI + 잔차 모형** 이다.

지금까지 그 숫자를 계산한 적이 없다. 산술 추정(0.811 + 0.3851×0.155 ≈ 0.871)만
있었고, 그것은 두 다른 평가 집합의 값을 곱해 더한 것이다.

세 가지를 구분해서 낸다.

1. **f_AB 자체**에 대한 R² — MoCHI 단독 대 MoCHI + 잔차 모형
2. **ε** 에 대한 분산 설명 — 가산 모형 대 MoCHI 대 MoCHI + 잔차 모형
3. **MoCHI 의 held-out 행만** — MoCHI 가 in-sample 인 행에서는 MoCHI 쪽이
   유리하므로, 그 행을 빼고도 개선이 남는지 본다

잔차 예측은 `baseline_frozen.py` 가 남긴 폴드별 파일을 쓴다(재적합 없음).
`+nn` (0.3851) 은 예측을 저장하지 않은 실행이라 **측정값이 아니라 추정**으로만
적는다 — 재실행 뒤에 같은 방식으로 측정한다.

실행: python scripts/endtoend_mochi.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet"
STACK = ROOT / "data" / "model_runs" / "stack_bilinear.json"


def r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    variance = float(np.mean((truth - truth.mean()) ** 2))
    return 1.0 - float(np.mean((truth - prediction) ** 2)) / variance


def report(name: str, truth: np.ndarray, columns: dict[str, np.ndarray]) -> dict:
    print(f"\n=== {name} ({len(truth):,}쌍) ===")
    out = {}
    for label, prediction in columns.items():
        value = r2(truth, prediction)
        out[label] = value
        print(f"  {label:<34} R² {value:+.4f}")
    return out


def main() -> int:
    table = pd.read_parquet(FROZEN)
    fold = table["fold"].to_numpy()

    observed = table["observed_fitness"].to_numpy()
    mochi = table["predicted_fitness"].to_numpy()
    resid = table["resid"].to_numpy()
    additive = table["f_additive"].to_numpy()
    eps = table["eps_hat"].to_numpy()

    # 정의 확인: resid 가 정말 관측 − MoCHI 인가
    gap = float(np.max(np.abs(resid - (observed - mochi))))
    print(f"자료 {len(table):,}쌍")
    print(f"resid == observed − MoCHI 최대 오차 {gap:.2e}")
    assert gap < 1e-6, "resid 의 정의가 다르다 — 아래 계산이 성립하지 않는다"

    # 폴드별 잔차 예측을 모은다 (각 행은 자신이 test 였던 폴드의 예측)
    prediction = np.full(len(table), np.nan)
    for value in sorted(np.unique(fold)):
        saved = np.load(ROOT / "data" / "frozen" / f"baseline_pred_fold{value}.npy")
        mask = fold == value
        assert len(saved) == int(mask.sum()), f"fold {value} 길이 불일치"
        prediction[mask] = saved
    assert np.isfinite(prediction).all()
    print(f"기준선 잔차 예측 결합 — 잔차에 대한 R² {r2(resid, prediction):+.4f} "
          f"(동결 기준선 0.3457 과 일치해야 한다)")

    combined = mochi + prediction

    results = {}
    results["f_AB 전체"] = report(
        "f_AB 예측 (전체)", observed,
        {"가산 모형 f_A + f_B": additive,
         "MoCHI 단독 (발표된 모형)": mochi,
         "MoCHI + 잔차 모형": combined},
    )

    # ε = f_AB − f_additive. MoCHI 가 설명하는 ε 는 (MoCHI − 가산).
    results["epsilon 전체"] = report(
        "ε 예측 (전체)", eps,
        {"0 (에피스타시스 없음)": np.zeros(len(eps)),
         "MoCHI 단독": mochi - additive,
         "MoCHI + 잔차 모형": combined - additive},
    )

    held = table["training_set"].to_numpy()
    held_mask = ~(held == True)  # noqa: E712 — True/NaN 불리언 열이다
    print(f"\nMoCHI held-out 행 {int(held_mask.sum()):,}개 "
          f"({held_mask.mean() * 100:.1f}%)")
    if held_mask.sum() > 0:
        results["f_AB held-out"] = report(
            "f_AB 예측 (MoCHI held-out 행만)", observed[held_mask],
            {"MoCHI 단독": mochi[held_mask],
             "MoCHI + 잔차 모형": combined[held_mask]},
        )
        results["epsilon held-out"] = report(
            "ε 예측 (MoCHI held-out 행만)", eps[held_mask],
            {"MoCHI 단독": (mochi - additive)[held_mask],
             "MoCHI + 잔차 모형": (combined - additive)[held_mask]},
        )

    print("\n=== 요약 ===")
    for name, block in results.items():
        keys = list(block)
        before, after = block[keys[-2]], block[keys[-1]]
        print(f"  {name:<22} {before:+.4f} → {after:+.4f}  ({after - before:+.4f})")

    # +nn 은 예측을 저장하지 않았다. 측정이 아니라 추정으로만 적는다.
    stacked = json.loads(STACK.read_text(encoding="utf-8"))["stacked"]
    base_resid = r2(resid, prediction)
    eps_block = results["epsilon 전체"]
    share = eps_block["MoCHI + 잔차 모형"] - eps_block["MoCHI 단독"]
    print(f"\n  [추정] 잔차 R² 가 {base_resid:.4f} → {stacked:.4f} 로 오르면 "
          f"ε 설명은 약 {share * stacked / base_resid:+.4f} 가 된다")
    print("         (+nn 실행이 예측을 저장하지 않았다. 재실행 뒤 측정으로 대체)")

    out = ROOT / "data" / "model_runs" / "endtoend_mochi.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
