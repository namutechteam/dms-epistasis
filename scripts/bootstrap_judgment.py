"""등록한 판정 — 위치쌍 단위 paired cluster bootstrap.

`REGISTRY.md`: "판정은 **위치쌍 cluster bootstrap** 구간이 기준선을 배제하는지로
한다." 위치쌍 분할로 평가했으므로 행은 독립이 아니다. 같은 위치쌍의 쌍들은
함께 뽑고 함께 빠져야 한다.

판정할 주장 (B0 이후 핵심이 바뀌었다):

1. **MoCHI + 잔차 모형 > MoCHI 단독** — 발표된 모형 대비 개선. ε 와 f_AB 양쪽,
   전체 행과 MoCHI held-out 행 양쪽
2. 잔차 R² 가 0 을 배제하는지

`+nn` (0.3851) 은 예측을 저장하지 않은 실행이라 판정 대상이 아니다
(`B0_ENDTOEND.md`: 추정으로 고정).

**paired** 가 핵심이다. 두 모형의 R² 를 따로 구간 내고 겹치는지 보는 것이 아니라,
재표본마다 **차이**를 구해 그 분포를 본다. 같은 쌍에 두 모형이 함께 평가되므로
공통 분산이 상쇄되고 검정력이 높다.

R² 는 재표본마다 분모가 바뀌므로 위치쌍별 집계량
(n, Σy, Σy², Σe²) 을 미리 만들어 정확히 재계산한다 — 근사가 아니다.

실행: python scripts/bootstrap_judgment.py [--draws 2000]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet"


def aggregate(cluster: np.ndarray, truth: np.ndarray,
              errors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """위치쌍별 집계량. 재표본에서 R² 를 정확히 재계산하는 데 필요한 전부."""
    codes, index = np.unique(cluster, return_inverse=True)
    block = {
        "n": np.bincount(index, minlength=len(codes)).astype(np.float64),
        "sum_y": np.bincount(index, weights=truth, minlength=len(codes)),
        "sum_y2": np.bincount(index, weights=truth ** 2, minlength=len(codes)),
    }
    for label, error in errors.items():
        block[f"sse_{label}"] = np.bincount(index, weights=error ** 2,
                                            minlength=len(codes))
    block["_codes"] = codes
    return block


def r2_from(block: dict[str, np.ndarray], label: str,
            pick: np.ndarray | None = None) -> float:
    def total(key: str) -> float:
        values = block[key]
        return float(values.sum() if pick is None else values[pick].sum())

    n, sum_y, sum_y2 = total("n"), total("sum_y"), total("sum_y2")
    sst = sum_y2 - sum_y ** 2 / n
    return 1.0 - total(f"sse_{label}") / sst


def judge(name: str, block: dict[str, np.ndarray], before: str, after: str,
          draws: int, seed: int = 0) -> dict:
    count = len(block["n"])
    point_before = r2_from(block, before)
    point_after = r2_from(block, after)
    rng = np.random.default_rng(seed)
    differences = np.empty(draws)
    for draw in range(draws):
        pick = rng.integers(0, count, size=count)
        differences[draw] = r2_from(block, after, pick) - r2_from(block, before, pick)
    low, high = np.percentile(differences, [2.5, 97.5])
    worse = float((differences <= 0.0).mean())
    print(f"\n=== {name} ===")
    print(f"  {before:<24} R² {point_before:+.4f}")
    print(f"  {after:<24} R² {point_after:+.4f}")
    print(f"  차이 {point_after - point_before:+.4f}  "
          f"95% CI [{low:+.4f}, {high:+.4f}]")
    print(f"  재표본 {draws}회 중 차이 ≤ 0 인 비율 {worse:.4f}  "
          f"(위치쌍 {count:,}개 cluster)")
    print(f"  판정: 0 을 {'배제한다' if low > 0 else '배제하지 못한다'}")
    return {"before": point_before, "after": point_after,
            "difference": point_after - point_before,
            "ci_low": float(low), "ci_high": float(high),
            "fraction_not_better": worse, "clusters": count}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=2000)
    options = parser.parse_args()

    table = pd.read_parquet(FROZEN)
    fold = table["fold"].to_numpy()
    observed = table["observed_fitness"].to_numpy()
    mochi = table["predicted_fitness"].to_numpy()
    additive = table["f_additive"].to_numpy()
    eps = table["eps_hat"].to_numpy()
    resid = table["resid"].to_numpy()
    cluster = table["pos_pair"].to_numpy()

    prediction = np.full(len(table), np.nan)
    for value in sorted(np.unique(fold)):
        saved = np.load(ROOT / "data" / "frozen" / f"baseline_pred_fold{value}.npy")
        mask = fold == value
        prediction[mask] = saved
    assert np.isfinite(prediction).all()
    combined = mochi + prediction

    print(f"자료 {len(table):,}쌍, 위치쌍 {len(np.unique(cluster)):,}개, "
          f"재표본 {options.draws}회")

    results = {}
    held = ~(table["training_set"].to_numpy() == True)  # noqa: E712

    for scope, mask in (("전체", np.ones(len(table), dtype=bool)),
                        ("MoCHI held-out", held)):
        eps_block = aggregate(
            cluster[mask], eps[mask],
            {"mochi": (mochi - additive)[mask] - eps[mask],
             "combined": (combined - additive)[mask] - eps[mask]},
        )
        results[f"ε / {scope}"] = judge(
            f"ε 분산 설명 ({scope}, {int(mask.sum()):,}쌍)",
            eps_block, "mochi", "combined", options.draws)

        fitness_block = aggregate(
            cluster[mask], observed[mask],
            {"mochi": mochi[mask] - observed[mask],
             "combined": combined[mask] - observed[mask]},
        )
        results[f"f_AB / {scope}"] = judge(
            f"f_AB 예측 ({scope}, {int(mask.sum()):,}쌍)",
            fitness_block, "mochi", "combined", options.draws)

    # 잔차 자체: 0 예측 대비
    resid_block = aggregate(
        cluster, resid,
        {"zero": -resid, "model": prediction - resid},
    )
    results["잔차 R²"] = judge(
        "잔차 R² (0 예측 대비)", resid_block, "zero", "model", options.draws)

    print("\n=== 요약 ===")
    for name, block in results.items():
        verdict = "배제" if block["ci_low"] > 0 else "미배제"
        print(f"  {name:<24} {block['difference']:+.4f} "
              f"[{block['ci_low']:+.4f}, {block['ci_high']:+.4f}]  {verdict}")

    out = ROOT / "data" / "model_runs" / "bootstrap_judgment.json"
    out.write_text(json.dumps({"draws": options.draws, "results": results},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
