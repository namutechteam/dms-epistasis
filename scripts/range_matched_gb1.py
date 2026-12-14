"""GB1 을 Tsuboyama 의 거리 분포로 줄여서 다시 잰다 (2026-12-06).

**왜.** Tsuboyama 도메인 분할 잔차 R² 가 0.0659 로 상한의 8.8% 였다 (GB1 42.9%).
왜 작은지에 후보가 둘이고 갈리지 않았다:

1. **거리 범위가 좁다** — Tsuboyama 쌍은 저자들이 커플링을 보려고 고른 접촉 쌍이라
   8 Å 이내가 64.7% 다 (GB1 16.2%, 최대 20.4 Å 대 28.9 Å).
2. **특성이 13개뿐이다** — GB1 기준선은 113개다.

①은 가진 자료로 바로 검사된다. GB1 위치쌍을 Tsuboyama 의 거리 분포에 맞춰
뽑고, **같은 동결 분할·같은 113개 특성**으로 다시 재면 된다.

**미리 적어 둔 판정 (재기 전에 정했다):**

* 범위를 맞춘 GB1 이 ≈0.07 로 무너지면 → ①이 설명을 다 한다. 기준은 멀쩡하고,
  크기가 안 맞은 것은 쌍 선택의 측정 가능한 치우침이다. Tsuboyama 를 논문에 넣는다.
* 0.2 이상 유지되면 → ①로는 설명되지 않는다. ② 또는 표현형 차이다. 넣지 않는다.

**대조군이 핵심이다.** 범위를 맞추면 쌍 수가 1,485 → 약 370 으로 줄므로, 떨어진
것이 범위 때문인지 **크기** 때문인지 갈라야 한다. 그래서 쌍 수가 같고 거리는
전 범위에서 뽑은 대조군을 같은 횟수로 돌린다 (절차 교훈 4).

실행: python scripts/range_matched_gb1.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet"
TSUBOYAMA = ROOT / "data" / "tsuboyama" / "pairs.parquet"
OUT = ROOT / "data" / "model_runs" / "range_matched_gb1.json"

AMINO = "ACDEFGHIKLMNPQRSTVWY"
DRAWS = 5
#: 거리 분포를 맞출 때 쓰는 구간 폭 (Å)
BIN = 2.0

PARAMS = dict(n_estimators=400, max_depth=7, learning_rate=0.08, subsample=0.8,
              colsample_bytree=0.8, min_child_weight=5, n_jobs=8,
              random_state=0, verbosity=0)


def features(table: pd.DataFrame) -> pd.DataFrame:
    """`baseline_frozen.py` 와 **같은** 113개 특성. 구성이 바뀌면 전체 실행에서
    기준선 값이 재현되지 않으므로 바로 드러난다."""
    def onehot(column: str, prefix: str) -> pd.DataFrame:
        return pd.DataFrame(
            {f"{prefix}_{c}": (table[column] == c).astype(np.int8)
             for c in AMINO}, index=table.index)

    structure = table[["d_ca", "d_min", "separation", "rsasa_a", "rsasa_b",
                       "depth_a", "depth_b", "iface_a", "iface_b"]]
    identity = pd.concat([onehot("aa_a", "ma"), onehot("aa_b", "mb"),
                          onehot("wt_a", "wa"), onehot("wt_b", "wb")], axis=1)
    properties = table[[f"d{p}_{s}" for p in ("hydro", "volume", "charge")
                        for s in ("a", "b")]]
    observed = table[["f_a", "f_b"]]
    mochi = table[["additive_trait_folding", "additive_trait_binding"]]
    foldx = table[["foldx_a", "foldx_b"]].assign(
        foldx_sum=table["foldx_a"] + table["foldx_b"],
        foldx_max=table[["foldx_a", "foldx_b"]].max(axis=1))
    eve = table[["eve_a", "eve_b"]].assign(
        eve_sum=table["eve_a"] + table["eve_b"],
        eve_min=table[["eve_a", "eve_b"]].min(axis=1))
    msa = table[["cons_a", "cons_b", "freqmut_a", "freqmut_b",
                 "freqwt_a", "freqwt_b"]]
    return pd.concat([structure, identity, properties, observed, mochi,
                      foldx, eve, msa], axis=1).reset_index(drop=True)


def evaluate(table: pd.DataFrame, label: str, quiet: bool = False) -> dict:
    """동결 fold 로 5겹을 돌린다. `baseline_frozen.py` 와 같은 계산."""
    matrix = features(table)
    target = table["resid"].to_numpy()
    folds = table["fold"].to_numpy()
    scores = []
    for fold in sorted(np.unique(folds)):
        train, test = folds != fold, folds == fold
        if test.sum() < 500 or train.sum() < 2000:
            continue
        model = XGBRegressor(**PARAMS)
        model.fit(matrix[train], target[train])
        truth, guess = target[test], model.predict(matrix[test])
        spread = float(np.mean((truth - truth.mean()) ** 2))
        scores.append(1.0 - float(np.mean((truth - guess) ** 2)) / spread)
    scores = np.asarray(scores)
    if not quiet:
        print(f"  {label:<34}R2 {scores.mean():.4f} +- "
              f"{scores.std(ddof=0):.4f}   쌍 "
              f"{table['pos_pair'].nunique():>5}  변이체 {len(table):>7,}")
    return {"label": label, "mean": float(scores.mean()),
            "sd": float(scores.std(ddof=0)),
            "folds": [float(v) for v in scores],
            "pairs": int(table["pos_pair"].nunique()), "rows": int(len(table))}


def plan(target: np.ndarray, source: np.ndarray) -> dict[float, int]:
    """Tsuboyama 의 거리 분포를 GB1 에서 최대한 크게 재현하는 구간별 쌍 수.

    각 구간의 **비율**을 맞추면서 전체를 가장 크게 잡는다. 어느 구간이 모자라면
    그 구간이 전체 크기를 묶는다.
    """
    edges = np.arange(0.0, target.max() + BIN, BIN)
    want = np.histogram(target, bins=edges)[0] / len(target)
    have = np.histogram(source, bins=edges)[0]
    total = min(h / w for h, w in zip(have, want) if w > 0)
    return {float(edges[i]): int(round(total * want[i]))
            for i in range(len(want)) if want[i] > 0}


def main() -> int:
    table = pd.read_parquet(FROZEN)
    pairs = table.drop_duplicates("pos_pair")[["pos_pair", "d_ca"]]
    reference = pd.read_parquet(TSUBOYAMA)["d_ca"].to_numpy()
    print(f"GB1 {len(table):,}행, 위치쌍 {len(pairs)}개")
    print(f"Tsuboyama 기준 분포: 쌍 {len(reference)}개, "
          f"8 A 이내 {(reference <= 8).mean():.1%}, 최대 {reference.max():.1f} A")
    print(f"GB1: 8 A 이내 {(pairs['d_ca'] <= 8).mean():.1%}, "
          f"최대 {pairs['d_ca'].max():.1f} A\n")

    quota = plan(reference, pairs["d_ca"].to_numpy())
    print("구간별로 뽑을 쌍 수 (구간 폭 2 A)")
    for low, count in sorted(quota.items()):
        pool = int(((pairs["d_ca"] >= low) & (pairs["d_ca"] < low + BIN)).sum())
        print(f"  {low:4.0f}-{low + BIN:4.0f} A   뽑기 {count:4d} / 있는 것 {pool:4d}")
    wanted = sum(quota.values())
    print(f"  합계 {wanted}쌍\n")

    print("1. 전체 GB1 (특성 구성이 그대로인지 확인한다)")
    whole = evaluate(table, "전체 1,485쌍")

    print("\n2. 거리 범위를 Tsuboyama 에 맞춘 GB1")
    matched = []
    for seed in range(DRAWS):
        rng = np.random.default_rng(1000 + seed)
        chosen: list[str] = []
        for low, count in quota.items():
            pool = pairs[(pairs["d_ca"] >= low) & (pairs["d_ca"] < low + BIN)]
            take = min(count, len(pool))
            chosen += list(rng.choice(pool["pos_pair"].to_numpy(), take,
                                      replace=False))
        subset = table[table["pos_pair"].isin(chosen)]
        matched.append(evaluate(subset, f"범위 맞춤 draw {seed}"))

    print("\n3. 대조군 — 쌍 수만 같고 거리는 전 범위")
    control = []
    for seed in range(DRAWS):
        rng = np.random.default_rng(2000 + seed)
        chosen = rng.choice(pairs["pos_pair"].to_numpy(), wanted, replace=False)
        subset = table[table["pos_pair"].isin(chosen)]
        control.append(evaluate(subset, f"크기만 맞춤 draw {seed}"))

    left = np.array([r["mean"] for r in matched])
    right = np.array([r["mean"] for r in control])
    print("\n4. 판정")
    print(f"  전체 GB1                      {whole['mean']:.4f}")
    print(f"  범위 맞춤 ({DRAWS}회)             "
          f"{left.mean():.4f} +- {left.std(ddof=1):.4f}")
    print(f"  크기만 맞춤 ({DRAWS}회)           "
          f"{right.mean():.4f} +- {right.std(ddof=1):.4f}")
    print(f"  범위가 깎은 몫                 "
          f"{left.mean() - right.mean():+.4f}")
    print(f"  Tsuboyama 도메인 분할          0.0659")
    verdict = ("범위가 설명한다 — Tsuboyama 를 넣는다" if left.mean() < 0.12
               else "범위로는 설명되지 않는다 — 특성부터 올려야 한다"
               if left.mean() > 0.20 else "구간 사이 — 판정 보류")
    print(f"  -> {verdict}")

    OUT.write_text(json.dumps(
        {"whole": whole, "matched": matched, "control": control,
         "quota": {str(k): v for k, v in quota.items()},
         "bin": BIN, "draws": DRAWS,
         "matched_mean": float(left.mean()), "matched_sd": float(left.std(ddof=1)),
         "control_mean": float(right.mean()), "control_sd": float(right.std(ddof=1)),
         "verdict": verdict}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
