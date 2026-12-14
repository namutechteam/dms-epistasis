"""패널 A 의 조회 규칙을 특정한다 (2026-11-26, 일회성 조사).

`ablation_frozen.py` 의 첫 실행에서 위치쌍 평균 규칙은 발표값과 맞았지만
(변이체 분할 0.2019 대 0.2018) "위치쌍과 아미노산쌍 정보를 결합한" 규칙은
맞지 않았다(0.0830 대 0.2183). 원래 어떤 규칙이었는지 모르므로, 그럴듯한
후보를 모두 재서 발표값을 재현하는 것을 찾는다.

재현하는 규칙이 없으면 그 사실을 보고하고 정의를 새로 명시한다.

실행: python scripts/lookup_rules.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet"

#: 발표된 값 — 이것을 재현하는 규칙을 찾는다.
PUBLISHED = {"Variant": 0.2183, "Position pair": 0.0144, "Position": 0.0133}


def r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    var = float(np.mean((truth - truth.mean()) ** 2))
    return 1.0 - float(np.mean((truth - prediction) ** 2)) / var


def main() -> int:
    table = pd.read_parquet(FROZEN)
    target = table["resid"].to_numpy()

    keys = {
        "pos_pair": table["pos_pair"].astype(str),
        "mut_pair": table["aa_a"] + table["aa_b"],
        "sub_pair": (table["wt_a"] + table["aa_a"] + "|"
                     + table["wt_b"] + table["aa_b"]),
        "mut_a": table["aa_a"],
        "mut_b": table["aa_b"],
    }
    frame = pd.DataFrame({k: v.to_numpy() for k, v in keys.items()})
    frame["y"] = target

    variant = np.empty(len(table), dtype=int)
    for index, (_, test) in enumerate(
            KFold(5, shuffle=True, random_state=0).split(table), start=1):
        variant[test] = index
    position = np.empty(len(table), dtype=int)
    for index, (_, test) in enumerate(GroupKFold(5).split(
            table, groups=table["pos_a"].astype(str).to_numpy()), start=1):
        position[test] = index

    splits = {"Variant": variant,
              "Position pair": table["fold"].to_numpy(),
              "Position": position}

    #: 후보 규칙 — 평균을 낼 열들의 조합
    rules = {
        "pos_pair": ["pos_pair"],
        "mut_pair": ["mut_pair"],
        "sub_pair": ["sub_pair"],
        "pos_pair + mut_pair": ["pos_pair", "mut_pair"],
        "pos_pair + sub_pair": ["pos_pair", "sub_pair"],
        "pos_pair + mut_a + mut_b": ["pos_pair", "mut_a", "mut_b"],
        "pos_pair x mut_pair (nested)": ["pos_pair|mut_pair"],
    }

    print(f"{'규칙':<30}" + "".join(f"{name:>16}" for name in splits))
    print(f"{'(발표값)':<30}"
          + "".join(f"{PUBLISHED[n]:>16.4f}" for n in splits))
    print("-" * 78)

    results: dict[str, dict[str, float]] = {}
    for label, columns in rules.items():
        row = {}
        for split_name, fold in splits.items():
            scores = []
            for value in sorted(np.unique(fold)):
                train = fold != value
                grand = float(target[train].mean())
                if "|" in columns[0]:
                    parts = columns[0].split("|")
                    group = frame[parts].agg("~".join, axis=1)
                    means = frame[train].assign(g=group[train]).groupby(
                        "g")["y"].mean()
                    prediction = group[~train].map(means).fillna(
                        grand).to_numpy()
                else:
                    prediction = np.full(int((~train).sum()), grand)
                    for column in columns:
                        means = frame[train].groupby(column)["y"].mean()
                        prediction = prediction + (
                            frame.loc[~train, column].map(means).fillna(grand)
                            .to_numpy() - grand)
                scores.append(r2(target[~train], prediction))
            row[split_name] = float(np.mean(scores))
        results[label] = row
        print(f"{label:<30}"
              + "".join(f"{row[n]:>16.4f}" for n in splits))

    print("\n발표값과의 거리 (세 분할 합계 절대오차):")
    for label, row in sorted(
            results.items(),
            key=lambda kv: sum(abs(kv[1][n] - PUBLISHED[n]) for n in splits)):
        gap = sum(abs(row[n] - PUBLISHED[n]) for n in splits)
        print(f"  {label:<30}{gap:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
