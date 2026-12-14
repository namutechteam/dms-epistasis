"""동결한 분할에서 기준선을 재현한다 (단계 0 마무리).

`CEILING_09.md` 의 최종 기준선 R² 0.3425 는 `GroupKFold` 를 그때그때 호출해서 낸
값이다. 모델과 비교하려면 **파일로 동결한 fold** 에서 같은 값이 나오는지 확인해야
한다. 재현되면 그 숫자를 모델 비교의 기준으로 쓴다.

실행: python scripts/baseline_frozen.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
AMINO = "ACDEFGHIKLMNPQRSTVWY"
EXPECTED = 0.3425


def main() -> int:
    table = pd.read_parquet(ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet")
    print(f"동결 자료 {len(table):,}행, fold {sorted(table['fold'].unique())}")

    def onehot(column: str, prefix: str) -> pd.DataFrame:
        return pd.DataFrame(
            {f"{prefix}_{c}": (table[column] == c).astype(np.int8) for c in AMINO},
            index=table.index,
        )

    structure = table[
        ["d_ca", "d_min", "separation", "rsasa_a", "rsasa_b", "depth_a", "depth_b",
         "iface_a", "iface_b"]
    ]
    identity = pd.concat(
        [onehot("aa_a", "ma"), onehot("aa_b", "mb"),
         onehot("wt_a", "wa"), onehot("wt_b", "wb")], axis=1
    )
    properties = table[
        [f"d{p}_{s}" for p in ("hydro", "volume", "charge") for s in ("a", "b")]
    ]
    observed = table[["f_a", "f_b"]]
    mochi = table[["additive_trait_folding", "additive_trait_binding"]]
    foldx = table[["foldx_a", "foldx_b"]].assign(
        foldx_sum=table["foldx_a"] + table["foldx_b"],
        foldx_max=table[["foldx_a", "foldx_b"]].max(axis=1),
    )
    eve = table[["eve_a", "eve_b"]].assign(
        eve_sum=table["eve_a"] + table["eve_b"],
        eve_min=table[["eve_a", "eve_b"]].min(axis=1),
    )
    msa = table[["cons_a", "cons_b", "freqmut_a", "freqmut_b", "freqwt_a", "freqwt_b"]]

    matrix = pd.concat(
        [structure, identity, properties, observed, mochi, foldx, eve, msa], axis=1
    ).reset_index(drop=True)
    target = table["resid"].to_numpy()
    print(f"특성 {matrix.shape[1]}개")

    scores = []
    for fold in sorted(table["fold"].unique()):
        train = (table["fold"] != fold).to_numpy()
        test = ~train
        model = XGBRegressor(
            n_estimators=400, max_depth=7, learning_rate=0.08, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, n_jobs=4, random_state=0,
            verbosity=0,
        )
        model.fit(matrix[train], target[train])
        truth = target[test]
        prediction = model.predict(matrix[test])
        var = float(np.mean((truth - truth.mean()) ** 2))
        r2 = 1.0 - float(np.mean((truth - prediction) ** 2)) / var
        scores.append(r2)
        print(f"  fold {fold}: R² {r2:+.4f}  (test {int(test.sum()):,}쌍)")
        np.save(ROOT / "data" / "frozen" / f"baseline_pred_fold{fold}.npy", prediction)

    mean, sd = float(np.mean(scores)), float(np.std(scores))
    print(f"\n동결 분할 기준선 R² {mean:.4f} ± {sd:.4f}")
    print(f"CEILING_09 값 {EXPECTED:.4f} — 차이 {mean - EXPECTED:+.4f}")
    if abs(mean - EXPECTED) > 0.01:
        print("  ** 0.01 넘게 다릅니다. 특성 구성이나 fold 가 달라진 것이므로 확인 필요")
    else:
        print("  재현됨. 이 값을 모델 비교 기준으로 쓴다")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
