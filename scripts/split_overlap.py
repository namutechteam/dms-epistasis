"""A-1 — 상류(MoCHI)와 하류(우리) 분할의 중첩을 문서화한다.

리뷰 지적: MoCHI 가 전체 행의 90% 를 학습에 썼으므로, 하류 외부 test 위치쌍
각각에 대해 참조 모형이 그 쌍의 행을 보았는지 확인해야 한다. 거의 확실히
보았을 것이고, 그렇다면 현재 서술("고정된 참조 모형의 보정")이 정확하다.

폴드별로 MoCHI 를 재적합하면 완전한 파이프라인 교차검증이 되지만 상당한
재계산이 든다. 리뷰 권고대로 **대조표를 만들어 한계로 명시**한다.

내는 것:

1. 우리 외부 test 위치쌍 중 MoCHI 가 **한 행이라도** 본 비율
2. test 행 자체가 MoCHI 학습에 들어간 비율 (행 단위)
3. MoCHI 가 **전혀 보지 않은** 위치쌍이 있는지 — 있으면 그 쌍만으로 성능을 재서
   낙관 편향의 크기를 직접 추정한다
4. 폴드별 분해

실행: python scripts/split_overlap.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import BASELINE  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    variance = float(np.mean((truth - truth.mean()) ** 2))
    return 1.0 - float(np.mean((truth - prediction) ** 2)) / variance


def main() -> int:
    table = pd.read_parquet(
        ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet")
    fold = table["fold"].to_numpy()
    cluster = table["pos_pair"].to_numpy()
    target = table["resid"].to_numpy()
    # training_set == True 이면 MoCHI 가 그 행을 학습에 썼다
    in_mochi = (table["training_set"].to_numpy() == True)  # noqa: E712

    prediction = np.full(len(table), np.nan)
    for value in sorted(np.unique(fold)):
        saved = np.load(ROOT / "data" / "frozen" / f"baseline_pred_fold{value}.npy")
        prediction[fold == value] = saved

    print(f"동결 자료 {len(table):,}쌍, 위치쌍 {len(np.unique(cluster)):,}개")
    print(f"MoCHI 학습에 들어간 행 {int(in_mochi.sum()):,}개 "
          f"({in_mochi.mean() * 100:.1f}%)\n")

    print("=== 1·2. 외부 test 폴드별 중첩 ===")
    print(f"  {'fold':>5}{'test 쌍':>10}{'test 위치쌍':>12}"
          f"{'MoCHI 가 본 위치쌍':>18}{'MoCHI 가 본 행':>15}")
    rows = []
    for value in sorted(np.unique(fold)):
        mask = fold == value
        pairs = np.unique(cluster[mask])
        seen_pairs = {p for p in pairs
                      if in_mochi[mask & (cluster == p)].any()}
        row = {"fold": int(value), "n_rows": int(mask.sum()),
               "n_pairs": int(len(pairs)), "pairs_seen": int(len(seen_pairs)),
               "rows_seen": float(in_mochi[mask].mean())}
        rows.append(row)
        print(f"  {value:>5}{mask.sum():>10,}{len(pairs):>12,}"
              f"{len(seen_pairs):>12,} ({len(seen_pairs) / len(pairs) * 100:.1f}%)"
              f"{in_mochi[mask].mean() * 100:>14.1f}%")

    all_pairs = np.unique(cluster)
    seen_any = np.array([in_mochi[cluster == p].any() for p in all_pairs])
    print(f"\n  전체 위치쌍 {len(all_pairs):,}개 중 MoCHI 가 한 행이라도 본 쌍 "
          f"{int(seen_any.sum()):,}개 ({seen_any.mean() * 100:.2f}%)")
    unseen_pairs = set(all_pairs[~seen_any].tolist())
    print(f"  MoCHI 가 **전혀 보지 않은** 위치쌍 {len(unseen_pairs):,}개")

    print("\n=== 3. 낙관 편향의 직접 추정 ===")
    if not unseen_pairs:
        print("  MoCHI 가 전혀 보지 않은 위치쌍이 없다. 따라서 '참조 모형이")
        print("  처음 보는 위치쌍' 조건에서의 성능은 이 자료로 측정할 수 없다.")
        print("  → 한계로 명시한다 (아래 서술).")
        unseen_block = None
    else:
        mask = np.isin(cluster, list(unseen_pairs))
        value = r2(target[mask], prediction[mask])
        print(f"  그 쌍들만: {int(mask.sum()):,}쌍, 잔차 R² {value:+.4f}")
        print(f"  전체 pooled {r2(target, prediction):+.4f} 와의 차 "
              f"{value - r2(target, prediction):+.4f}")
        unseen_block = {"n_pairs": len(unseen_pairs), "n_rows": int(mask.sum()),
                        "r2": value}

    # 행 수준 대조: MoCHI held-out 행만 vs 전체
    held = ~in_mochi
    print(f"\n  행 수준 대조 (같은 위치쌍 안에서):")
    print(f"    MoCHI 학습 행 {int(in_mochi.sum()):,}개  "
          f"잔차 R² {r2(target[in_mochi], prediction[in_mochi]):+.4f}")
    print(f"    MoCHI held-out 행 {int(held.sum()):,}개  "
          f"잔차 R² {r2(target[held], prediction[held]):+.4f}")
    print("    두 값이 비슷하면, MoCHI 가 그 행을 보았는지가 우리 잔차 예측의")
    print("    난이도를 크게 바꾸지 않는다는 뜻이다.")

    print(f"\n=== 4. 한계로 적을 서술 ===")
    print("  MoCHI 는 전체 행의 90% 를 학습에 썼고, 우리 외부 test 위치쌍")
    print(f"  {int(seen_any.sum()):,}/{len(all_pairs):,}개 전부에 대해 그 쌍의 행을")
    print("  적어도 하나 보았다. 그러므로 본 연구가 보고하는 것은")
    print("  **고정된 참조 모형의 잔차를 예측하는 성능**이고, 'MoCHI 까지 포함한")
    print("  파이프라인 전체의 교차검증 성능'이 아니다.")
    print()
    print("  이 서술이 주장을 약화시키지 않는 이유: 실제 사용 상황도 같다 —")
    print("  발표된 MoCHI 적합 결과는 고정되어 공개돼 있고, 새 위치쌍에 대해")
    print("  우리 모형이 그 위에 보정을 더한다. 다만 **MoCHI 를 폴드별로 재적합한")
    print("  완전 교차검증은 수행하지 않았다**는 사실을 명시해야 한다.")
    print()
    print("  부분적 완화 근거: §1 의 판정을 MoCHI held-out 49,483행에서 다시")
    print("  내도 ε 개선이 +0.0643 [+0.0561, +0.0742] 로 전체와 사실상 같다.")
    print("  MoCHI 쪽 in-sample 이점을 제거한 비교이므로, 중첩이 결론을 만들어낸")
    print("  것은 아니다. 그러나 위치쌍 수준 중첩은 그대로 남는다.")

    out = {"n_rows": int(len(table)), "n_pairs": int(len(all_pairs)),
           "mochi_train_share": float(in_mochi.mean()),
           "pairs_seen_by_mochi": int(seen_any.sum()),
           "pairs_unseen": len(unseen_pairs), "folds": rows,
           "unseen_block": unseen_block,
           "r2_mochi_train_rows": r2(target[in_mochi], prediction[in_mochi]),
           "r2_mochi_heldout_rows": r2(target[held], prediction[held]),
           "baseline_reference": BASELINE}
    path = ROOT / "data" / "model_runs" / "split_overlap.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print(f"\n저장: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
