"""기준의 예측을 **한 자료 안에서** 직접 검사한다 (2026-12-06).

`tsuboyama_measure2.py` 의 통합 상관은 −0.143 인데, 쌍의 **출처**로 나누면 갈린다.

* 1차 빌드에 있던 쌍 (설계명에 위치가 있던 `dmutv*` 계열): corr **−0.240**
* 2차에서 새로 들어온 쌍 (설계명에 위치가 없던 `hnet*` 수소결합 네트워크):
  corr **+0.003**, 8 Å 이내 72.9%

기준은 "corr 이 음수로 크면 학습 가능"이라고 말한다. 그러면 **같은 자료·같은 모형
안에서** 두 층의 학습 가능성이 달라야 한다. 그것이 기준의 가장 직접적인 검사다.

도메인 분할로 한 번 학습하고(층을 섞지 않는다 — 두 층이 한 도메인에 같이 있을 수
있으므로 분할은 도메인 단위를 유지한다), **층별로 R² 를 따로** 낸다. 목표 분산도
층마다 다르므로 각 층의 자기 분산으로 나눈다.

대조군: 층 이름을 섞어 같은 크기의 두 집단으로 나눠 R² 차이가 0 에 가까운지 본다.
층 사이의 차이가 단지 크기·도메인 구성 때문이 아님을 보려는 것이다.

실행: python scripts/tsuboyama_strata.py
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
PAIRS1 = ROOT / "data" / "tsuboyama" / "pairs.parquet"
PAIRS2 = ROOT / "data" / "tsuboyama" / "pairs2.parquet"
OUT = ROOT / "data" / "model_runs" / "tsuboyama_strata.json"

SEED = 20261206
FOLDS = 5


def main() -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "m2", str(ROOT / "scripts" / "tsuboyama_measure2.py"))
    measure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(measure)

    cells = measure.prepare(pd.read_parquet(CELLS))
    pairs = pd.read_parquet(PAIRS2)
    first = pd.read_parquet(PAIRS1)
    known = (set(zip(first["domain"], first["pos1"], first["pos2"]))
             | set(zip(first["domain"], first["pos2"], first["pos1"])))

    def stratum(frame: pd.DataFrame) -> np.ndarray:
        return np.where([(d, a, b) in known for d, a, b
                         in zip(frame["domain"], frame["pos1"],
                                frame["pos2"])], "dmutv", "hnet")

    pairs["stratum"] = stratum(pairs)
    cells["stratum"] = stratum(cells)

    print("1. 층별 기준과 거리 분포")
    print(f"  {'층':<8}{'쌍':>6}{'변이체':>10}{'corr':>9}"
          f"{'거리 sd':>10}{'8 A 이내':>10}{'잔차 sd':>10}")
    criterion = {}
    for name, group in pairs.groupby("stratum"):
        rows = cells[cells["stratum"] == name]
        r = stats.pearsonr(group["d_ca"], group["resid_sd"]).statistic
        criterion[name] = float(r)
        print(f"  {name:<8}{len(group):>6}{len(rows):>10,}{r:>+9.3f}"
              f"{group['d_ca'].std(ddof=1):>10.2f}"
              f"{(group['d_ca'] <= 8).mean():>9.1%}"
              f"{rows['resid'].std(ddof=1):>10.4f}")

    print("\n2. 도메인 분할로 한 번 학습하고 층별 R2")
    columns = measure.full_columns()
    x = cells[columns].to_numpy(np.float32)
    y = cells["resid"].to_numpy(np.float64)
    groups = cells["domain"].to_numpy()
    guess = np.empty_like(y)
    for train, test in GroupKFold(n_splits=FOLDS).split(x, y, groups):
        model = XGBRegressor(**measure.PARAMS)
        model.fit(x[train], y[train])
        guess[test] = model.predict(x[test])

    def score(mask: np.ndarray) -> float:
        return float(1.0 - np.mean((y[mask] - guess[mask]) ** 2)
                     / y[mask].var())

    layers = cells["stratum"].to_numpy()
    result = {}
    print(f"  {'층':<8}{'R2':>9}{'목표 sd':>10}")
    for name in ("dmutv", "hnet"):
        mask = layers == name
        result[name] = score(mask)
        print(f"  {name:<8}{result[name]:>9.4f}{y[mask].std(ddof=1):>10.4f}")
    print(f"  전체       {score(np.ones(len(y), bool)):>9.4f}")
    difference = result["dmutv"] - result["hnet"]
    print(f"  차이 (dmutv - hnet) {difference:+.4f}")

    print("\n3. 대조군 — 층 이름을 섞어 같은 크기로 나눈다")
    rng = np.random.default_rng(SEED)
    share = (layers == "dmutv").mean()
    ids = pairs["pair_id"].to_numpy()
    gaps = []
    for _ in range(200):
        left = set(rng.choice(ids, int(round(share * len(ids))),
                              replace=False))
        mask = np.isin(cells["pair_id"].to_numpy(), list(left))
        gaps.append(score(mask) - score(~mask))
    gaps = np.asarray(gaps)
    print(f"  섞은 분할 200회: 차이 {gaps.mean():+.4f} +- {gaps.std(ddof=1):.4f}, "
          f"95% [{np.percentile(gaps, 2.5):+.4f}, "
          f"{np.percentile(gaps, 97.5):+.4f}]")
    outside = float((np.abs(gaps) >= abs(difference)).mean())
    print(f"  실제 차이 {difference:+.4f} 보다 큰 섞은 차이의 비율 {outside:.3f}")
    print("  -> " + ("층 차이가 크기·도메인 구성으로 설명되지 않는다"
                     if outside < 0.05 else "구분되지 않는다"))

    OUT.write_text(json.dumps(
        {"criterion": criterion, "r2": result,
         "difference": float(difference),
         "shuffle_mean": float(gaps.mean()),
         "shuffle_sd": float(gaps.std(ddof=1)),
         "shuffle_p": outside,
         "pairs": {k: int(v) for k, v in
                   pairs["stratum"].value_counts().items()}},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
