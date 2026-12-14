"""특성 중요도 — gain 과 SHAP, 폴드별로 내고 묶음별로 합친다.

리뷰 지적: 묶음 단위 절제만 있고 개별 특성 기여가 없다. "어떤 구조 특성이
작동하는가" 는 방법론 논문에서 통상 요구되는 수준이고, 이미 적합된
모형에서 바로 나온다.

두 지표를 함께 낸다. 하나만으로는 오해를 만든다.

- **gain**: 그 특성으로 분기했을 때 줄어든 손실의 합. 트리 안에서의 쓸모이고,
  상관된 특성들 사이에서 임의로 한쪽에 몰린다.
- **SHAP**: 각 행의 예측에 그 특성이 기여한 양의 절대값 평균. 예측 단위(잔차
  R² 와 같은 척도)로 읽히고, 상관된 특성에 기여를 나눠 준다.

둘이 어긋나는 자리가 해석에서 중요하므로 순위를 나란히 적는다.

평가 분할은 동결된 위치쌍 5겹이고, 각 폴드의 **test 행에서만** SHAP 를 낸다
(학습에 쓰인 행에서 내면 과적합분이 섞인다).

실행: python scripts/feature_importance.py [--shap-rows 20000]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stack_bilinear import baseline_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "model_runs"

#: A-8 의 집계와 같은 묶음. `review_definitions.py` 가 113개를 이 묶음으로 센다.
GROUPS = {
    "구조 (쌍)": ["d_ca", "d_min", "separation"],
    "구조 (자리)": ["rsasa_a", "rsasa_b", "depth_a", "depth_b",
                 "iface_a", "iface_b"],
    "관측 단일효과": ["f_a", "f_b"],
    "MoCHI 잠재형질": ["additive_trait_folding", "additive_trait_binding"],
    "FoldX": ["foldx_a", "foldx_b", "foldx_sum", "foldx_max"],
    "EVE": ["eve_a", "eve_b", "eve_sum", "eve_min"],
    "MSA": ["cons_a", "cons_b", "freqmut_a", "freqmut_b",
            "freqwt_a", "freqwt_b"],
    "물성 변화": ["dhydro_a", "dhydro_b", "dvolume_a", "dvolume_b",
              "dcharge_a", "dcharge_b"],
}


def grouping(columns: list[str]) -> dict[str, str]:
    """열 이름 → 묶음. one-hot 은 접두사로 묶는다."""
    table = {}
    for group, members in GROUPS.items():
        for name in members:
            table[name] = group
    out = {}
    for name in columns:
        if name in table:
            out[name] = table[name]
        elif name.startswith(("ma_", "mb_")):
            out[name] = "돌연변이 아미노산 one-hot"
        elif name.startswith(("wa_", "wb_")):
            out[name] = "야생형 아미노산 one-hot"
        else:
            raise KeyError(f"묶음을 모르는 열: {name}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shap-rows", type=int, default=20_000,
                        help="폴드마다 SHAP 를 낼 test 행 수 (전수는 느리다)")
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()

    import shap

    matrix, target, fold = baseline_matrix()
    columns = list(matrix.columns)
    group_of = grouping(columns)
    folds = sorted(np.unique(fold))
    print(f"자료 {len(target):,}쌍, 특성 {len(columns)}개, 폴드 {len(folds)}겹")

    gains, shaps, scores = [], [], []
    generator = np.random.default_rng(options.seed)
    for value in folds:
        test = fold == value
        train = ~test
        model = XGBRegressor(
            n_estimators=400, max_depth=7, learning_rate=0.08, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, n_jobs=4, random_state=0,
            verbosity=0)
        model.fit(matrix[train], target[train])

        prediction = model.predict(matrix[test])
        truth = target[test]
        r2 = 1.0 - float(np.mean((truth - prediction) ** 2)) / float(
            np.var(truth))
        scores.append(r2)

        booster = model.get_booster()
        raw = booster.get_score(importance_type="gain")
        gains.append(pd.Series(
            {name: raw.get(name, 0.0) for name in columns}, dtype=float))

        index = np.flatnonzero(test)
        if len(index) > options.shap_rows:
            index = generator.choice(index, options.shap_rows, replace=False)
        values = shap.TreeExplainer(model).shap_values(matrix.iloc[index])
        shaps.append(pd.Series(np.abs(values).mean(axis=0), index=columns))
        print(f"  fold {value}: 잔차 R² {r2:+.4f}, SHAP {len(index):,}행",
              flush=True)

    gain = pd.concat(gains, axis=1)
    mean_shap = pd.concat(shaps, axis=1)
    # 폴드 간 gain 의 절대 크기는 비교할 수 없으므로 폴드마다 합 1 로 맞춘다.
    gain_share = (gain / gain.sum()).mean(axis=1)
    shap_mean = mean_shap.mean(axis=1)
    shap_share = shap_mean / shap_mean.sum()

    summary = pd.DataFrame({
        "group": [group_of[c] for c in columns],
        "gain_share": gain_share, "shap_mean": shap_mean,
        "shap_share": shap_share,
        "shap_sd_across_folds": mean_shap.std(axis=1, ddof=0),
    }).sort_values("shap_share", ascending=False)
    summary["gain_rank"] = summary["gain_share"].rank(ascending=False).astype(int)
    summary["shap_rank"] = summary["shap_share"].rank(ascending=False).astype(int)

    print(f"\n폴드 평균 잔차 R² {np.mean(scores):+.4f}")
    print(f"\n{'=' * 78}\n개별 특성 상위 20 (SHAP 기준)\n{'=' * 78}")
    print(f"  {'특성':<26}{'묶음':<22}{'SHAP몫':>9}{'gain몫':>9}"
          f"{'순위차':>8}")
    for name, row in summary.head(20).iterrows():
        shift = row["gain_rank"] - row["shap_rank"]
        print(f"  {name:<26}{row['group']:<22}{row['shap_share']:>8.1%}"
              f"{row['gain_share']:>9.1%}{shift:>+8d}")

    grouped = summary.groupby("group")[["gain_share", "shap_share"]].sum()
    grouped["features"] = summary.groupby("group").size()
    grouped = grouped.sort_values("shap_share", ascending=False)
    print(f"\n{'=' * 78}\n묶음별 합계\n{'=' * 78}")
    print(f"  {'묶음':<26}{'특성수':>7}{'SHAP몫':>10}{'gain몫':>10}")
    for name, row in grouped.iterrows():
        print(f"  {name:<26}{int(row['features']):>7}"
              f"{row['shap_share']:>10.1%}{row['gain_share']:>10.1%}")

    # 두 지표가 가장 크게 어긋나는 자리 — 해석에서 조심할 곳
    summary["rank_shift"] = summary["gain_rank"] - summary["shap_rank"]
    diverging = summary.reindex(
        summary["rank_shift"].abs().sort_values(ascending=False).index).head(8)
    print(f"\n{'=' * 78}\ngain 과 SHAP 의 순위가 가장 어긋나는 특성\n{'=' * 78}")
    print(f"  {'특성':<26}{'gain순위':>9}{'SHAP순위':>10}{'차':>7}")
    for name, row in diverging.iterrows():
        print(f"  {name:<26}{row['gain_rank']:>9}{row['shap_rank']:>10}"
              f"{row['rank_shift']:>+7d}")

    out = RUNS / "feature_importance.json"
    out.write_text(json.dumps({
        "fold_r2": scores, "mean_r2": float(np.mean(scores)),
        "shap_rows": options.shap_rows,
        "features": summary.reset_index(names="feature").to_dict("records"),
        "groups": grouped.reset_index().to_dict("records"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    summary.to_csv(RUNS / "feature_importance.csv", encoding="utf-8")
    print(f"\n저장: {out}")
    print(f"저장: {RUNS / 'feature_importance.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
