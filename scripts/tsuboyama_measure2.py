"""넓힌 표(쌍 665개)에서 기준·상한·예측을 **한 번에, 같은 구성으로** 잰다.

`tsuboyama_build2.py` 가 만든 표를 쓴다. 1차(쌍 473개, Fig 4 기반) 대비 바뀐 것:

* 위치쌍 473 → **665**, 도메인 182 → **250**, 변이체 138,656 → **233,788**
* 목표와 상한의 **구성이 같다** — 둘 다 쌍별 가산 최소제곱 적합의 잔차다
* 아미노산이 **글자**로 있으므로 물성 특성을 붙일 수 있다

재는 것:

1. **기준** — corr(거리, 쌍별 잔차 sd), 도메인 단위 cluster bootstrap
2. **상한** — corr(resid_t, resid_c) → Spearman-Brown 2r/(1+r)
3. **예측** — 특성 두 벌 x 분할 두 가지 + 섞은 대조군

   * `base` 13개: 1차와 **같은 구성** → 위치쌍 개수만 늘린 효과를 분리한다
   * `full` 57개: 글자 one-hot 40개 + 물성 차이 6개를 더한 것 (one-hot 은 교환
     대칭을 지키려고 네 자리가 아니라 두 자리의 **합**으로 넣는다)
     (GB1 의 113개 중 rsasa/depth/iface/FoldX/EVE/보존도는 없다)
   * 분할: 위치쌍 / **도메인** (처음 보는 단백질)

실행: python scripts/tsuboyama_measure2.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
CELLS = ROOT / "data" / "tsuboyama" / "cells2.parquet"
PAIRS = ROOT / "data" / "tsuboyama" / "pairs2.parquet"
OUT = ROOT / "data" / "model_runs" / "tsuboyama_measure2.json"

AMINO = "ACDEFGHIKLMNPQRSTVWY"
FOLDS = 5
SEED = 20261206
DRAWS = 2000

BASE = ["single_lo", "single_hi", "single_sum", "single_prod",
        "d_ca", "d_nn", "d_min", "sep", "burial_lo", "burial_hi",
        "length", "aa_lo", "aa_hi"]
EXTRA = ["dhydro1", "dhydro2", "dvolume1", "dvolume2",
         "dcharge1", "dcharge2"]

PARAMS = dict(n_estimators=600, max_depth=6, learning_rate=0.05,
              subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
              reg_lambda=1.0, n_jobs=8, random_state=SEED,
              tree_method="hist")


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """대칭 특성과 글자 one-hot 을 만든다. 단일 효과는 이미 쌍별 평균 0 이다."""
    low = np.minimum(frame["single1"], frame["single2"])
    high = np.maximum(frame["single1"], frame["single2"])
    frame["single_lo"], frame["single_hi"] = low, high
    frame["single_sum"] = frame["single1"] + frame["single2"]
    frame["single_prod"] = frame["single1"] * frame["single2"]
    #: 아미노산 지표 — 1차 빌드의 `aa1`/`aa2` 자리를 글자의 알파벳 순서로 메운다.
    code1 = frame["mut1"].map({c: i for i, c in enumerate(AMINO)})
    code2 = frame["mut2"].map({c: i for i, c in enumerate(AMINO)})
    frame["aa_lo"] = np.minimum(code1, code2)
    frame["aa_hi"] = np.maximum(code1, code2)
    #: 교환 대칭을 지키려고 두 자리의 one-hot 을 **합**으로 넣는다.
    for column, prefix in (("mut", "m"), ("wt", "w")):
        for letter in AMINO:
            frame[f"{prefix}_{letter}"] = (
                (frame[f"{column}1"] == letter).astype(np.int8)
                + (frame[f"{column}2"] == letter).astype(np.int8))
    for name in ("dhydro", "dvolume", "dcharge"):
        pair = frame[[f"{name}1", f"{name}2"]].to_numpy()
        frame[f"{name}1"] = pair.min(axis=1)
        frame[f"{name}2"] = pair.max(axis=1)
    return frame


def full_columns() -> list[str]:
    return ([c for c in BASE if c not in ("aa_lo", "aa_hi")]
            + [f"m_{c}" for c in AMINO] + [f"w_{c}" for c in AMINO] + EXTRA)


def run(frame: pd.DataFrame, columns: list[str], groups: np.ndarray,
        label: str, shuffle: np.ndarray | None = None) -> dict:
    x = frame[columns].to_numpy(np.float32)
    y = frame["resid"].to_numpy(np.float64)
    if shuffle is not None:
        rng = np.random.default_rng(SEED)
        y = y.copy()
        for key in np.unique(shuffle):
            mask = shuffle == key
            y[mask] = rng.permutation(y[mask])
    guess = np.empty_like(y)
    scores = []
    for train, test in GroupKFold(n_splits=FOLDS).split(x, y, groups):
        model = XGBRegressor(**PARAMS)
        model.fit(x[train], y[train])
        guess[test] = model.predict(x[test])
        scores.append(1.0 - np.mean((y[test] - guess[test]) ** 2)
                      / y[test].var())
    overall = 1.0 - np.mean((y - guess) ** 2) / y.var()
    scores = np.asarray(scores)
    print(f"  {label:<30}R2 {overall:.4f}   폴드 {scores.mean():.4f} "
          f"+- {scores.std(ddof=0):.4f}   특성 {len(columns)}개")
    return {"label": label, "r2": float(overall),
            "fold_mean": float(scores.mean()),
            "fold_sd": float(scores.std(ddof=0)),
            "folds": [float(v) for v in scores],
            "features": len(columns)}


def main() -> int:
    cells = prepare(pd.read_parquet(CELLS))
    pairs = pd.read_parquet(PAIRS)
    rng = np.random.default_rng(SEED)
    print(f"쌍 {len(pairs)}개, 도메인 {pairs['domain'].nunique()}개, "
          f"변이체 {len(cells):,}개, 목표 sd "
          f"{cells['resid'].std(ddof=1):.4f}\n")

    print("1. 기준 — corr(거리, 쌍별 잔차 sd)")
    for column, name in (("d_ca", "CA-CA"), ("d_nn", "N-N"),
                         ("d_min", "최소 무거운 원자")):
        r = stats.pearsonr(pairs[column], pairs["resid_sd"]).statistic
        rho = stats.spearmanr(pairs[column], pairs["resid_sd"]).statistic
        print(f"  {name:<20}Pearson {r:+.3f}   Spearman {rho:+.3f}")
    groups = [g for _, g in pairs.groupby("domain")]
    point = stats.pearsonr(pairs["d_ca"], pairs["resid_sd"]).statistic
    draws = np.empty(DRAWS)
    for index in range(DRAWS):
        sample = pd.concat([groups[i] for i in
                            rng.integers(0, len(groups), len(groups))],
                           ignore_index=True)
        draws[index] = stats.pearsonr(sample["d_ca"],
                                      sample["resid_sd"]).statistic
    low, high = np.percentile(draws, [2.5, 97.5])
    print(f"  CA-CA, 도메인 cluster bootstrap: {point:.3f} "
          f"[{low:.3f}, {high:.3f}]  0 배제 {'예' if high < 0 else '아니오'}")

    print("\n2. 상한 — 두 프로테아제 채널의 잔차 상관")
    both = cells.dropna(subset=["resid_t", "resid_c"])
    single = stats.pearsonr(both["resid_t"], both["resid_c"]).statistic
    ceiling = 2 * single / (1 + single)
    print(f"  변이체 {len(both):,}개, 도메인 {both['domain'].nunique()}개")
    print(f"  한 채널 {single:.4f}  ->  합친 값 {ceiling:.4f}")
    groups = [g for _, g in both.groupby("domain")]
    draws = np.empty(DRAWS)
    for index in range(DRAWS):
        sample = pd.concat([groups[i] for i in
                            rng.integers(0, len(groups), len(groups))],
                           ignore_index=True)
        value = stats.pearsonr(sample["resid_t"], sample["resid_c"]).statistic
        draws[index] = 2 * value / (1 + value)
    ceiling_ci = np.percentile(draws, [2.5, 97.5])
    print(f"  도메인 cluster bootstrap [{ceiling_ci[0]:.4f}, "
          f"{ceiling_ci[1]:.4f}]")

    print("\n3. 예측")
    columns = full_columns()
    pair_groups = cells["pair_id"].to_numpy()
    domain_groups = cells["domain"].to_numpy()
    arms = [
        run(cells, BASE, pair_groups, "base 13개 / 위치쌍 분할"),
        run(cells, BASE, domain_groups, "base 13개 / 도메인 분할"),
        run(cells, columns, pair_groups, "full 57개 / 위치쌍 분할"),
        run(cells, columns, domain_groups, "full 57개 / 도메인 분할"),
        run(cells, columns, domain_groups, "섞은 대조군 / 도메인 분할",
            shuffle=domain_groups),
    ]

    print("\n4. 상한에 대고")
    print(f"  {'':<30}{'R2':>9}{'상한의 몇 %':>14}")
    for arm in arms[:4]:
        print(f"  {arm['label']:<30}{arm['r2']:>9.4f}"
              f"{arm['r2'] / ceiling:>13.1%}")
    print(f"  {'1차 빌드 (쌍 473개, base, 도메인)':<30}{0.0659:>9.4f}"
          f"{0.0659 / 0.747:>13.1%}")
    print(f"  {'GB1 전체 1,485쌍':<30}{0.3457:>9.4f}{0.3457 / 0.809:>13.1%}")
    print(f"  {'GB1 쌍 수 맞춤 265쌍':<30}{0.1335:>9.4f}"
          f"{0.1335 / 0.809:>13.1%}")

    OUT.write_text(json.dumps(
        {"pairs": int(len(pairs)), "domains": int(pairs["domain"].nunique()),
         "cells": int(len(cells)),
         "criterion": {"d_ca": float(point),
                       "ci": [float(low), float(high)]},
         "ceiling": float(ceiling), "reliability_single": float(single),
         "ceiling_ci": [float(v) for v in ceiling_ci],
         "arms": arms,
         "achievement": {a["label"]: float(a["r2"] / ceiling)
                         for a in arms[:4]}},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
