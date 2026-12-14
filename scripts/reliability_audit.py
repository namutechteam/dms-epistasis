"""A-4 — 상한 추정의 공유 오차·정의·구간을 감사한다.

리뷰 지적: 0.957 과 0.822 가 점추정뿐이고, ε 계산에 쓰인 f_A·f_B 가 반복 간
공유되면 상관이 인위적으로 높아진다.

**코드를 확인한 결과 두 경로가 다르다.**

ε 신뢰도(0.957)는 반복마다 **그 반복의** 단일효과로 ε 를 계산했으므로 공유
오차가 없다 (`epsilon_table` 이 `fitness{rep}_uncorr` 로 singles 를 만든다).

잔차 신뢰도(0.822)는 다르다. 세 스크립트 모두

    resid_i = ε̂_i − shift,   shift = MoCHI_pred − f_additive(합쳐진 fitness)

를 썼다. 전개하면

    resid_i = f_AB,i − f_A,i − f_B,i + f_WT,i − MoCHI_pred + f_A,m + f_B,m

**합쳐진 단일효과 f_A,m + f_B,m 가 두 반복에 같은 값으로 들어간다** — 그 잡음은
반복 간 공유되므로 상관을 부풀린다.

그리고 그 양은 **실제 목표 변수가 아니다.** 동결 자료의 목표는

    resid = f_AB(관측) − MoCHI_pred(f_AB)

로 단일효과가 들어가지 않는다. 그러므로 반복별 대응량은 `f_AB,i − MoCHI_pred`
이고, MoCHI_pred 는 고정 참조 모형의 결정론적 출력이므로 공유해도 잡음이 생기지
않는다.

세 정의를 모두 내고 비교한다.

| | 정의 | 공유 잡음 |
|---|---|---|
| A | ε̂_i (반복별 단일효과) | 없음 |
| B | ε̂_i − (MoCHI_pred − f_additive,merged) — **기존 방식** | 있음 |
| C | f_AB,i − MoCHI_pred — **실제 목표 변수** | 없음 |

함께 보고하는 것:

- 상관 통계량의 종류 (Pearson, Spearman 교차 확인)
- 반복 짝짓기 절차와 짝별 공통 쌍 수
- 위치쌍 cluster bootstrap 95% 구간
- 반복별 포함 범위 차이

실행: python scripts/reliability_audit.py [--draws 2000]
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
KEY = ["pos_a", "aa_a", "pos_b", "aa_b"]
REPLICATES = (1, 2, 3)


def epsilon(frame: pd.DataFrame, wt: str, column: str) -> pd.DataFrame:
    """ε̂ = f_AB − f_A − f_B + f_WT. **같은 column** 에서 단일효과를 만든다."""
    value = float(frame[frame["WT"].eq(True)].iloc[0][column])
    f_wt = 0.0 if not np.isfinite(value) else value
    usable = frame[frame[column].notna()]
    muts = [
        tuple((i, a) for i, (a, w) in enumerate(zip(s, wt, strict=True)) if a != w)
        for s in usable["aa_seq"].to_numpy()
    ]
    usable = usable.assign(muts=muts, n_mut=[len(m) for m in muts])
    singles = {
        row.muts[0]: float(getattr(row, column))
        for row in usable[usable["n_mut"] == 1].itertuples()
    }
    rows = []
    for row in usable[usable["n_mut"] == 2].itertuples():
        a, b = row.muts
        if a in singles and b in singles:
            rows.append((a[0], a[1], b[0], b[1], float(getattr(row, column)),
                         singles[a] + singles[b] - f_wt))
    table = pd.DataFrame(rows, columns=[*KEY, "f_double", "f_additive"])
    return table.assign(eps_hat=table["f_double"] - table["f_additive"])


def cluster_bootstrap(
    left: np.ndarray, right: np.ndarray, cluster: np.ndarray, draws: int, seed: int
) -> tuple[float, float]:
    """위치쌍 단위 복원추출로 Pearson 상관의 95% 구간."""
    codes, index = np.unique(cluster, return_inverse=True)
    buckets = [np.flatnonzero(index == k) for k in range(len(codes))]
    rng = np.random.default_rng(seed)
    values = np.empty(draws)
    for draw in range(draws):
        pick = rng.integers(0, len(buckets), size=len(buckets))
        rows = np.concatenate([buckets[i] for i in pick])
        values[draw] = np.corrcoef(left[rows], right[rows])[0, 1]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def spearman_brown(r1: float, k: int) -> float:
    return k * r1 / (1 + (k - 1) * r1)


def assess(name: str, series: dict[int, pd.Series], draws: int) -> dict:
    """반복 짝마다 Pearson·Spearman 과 cluster bootstrap 구간."""
    print(f"\n=== {name} ===")
    print(f"  반복별 쌍 수: {({k: len(v) for k, v in series.items()})}")
    pairs, spearmans = [], []
    for i, j in itertools.combinations(sorted(series), 2):
        joined = pd.concat([series[i], series[j]], axis=1, join="inner").dropna()
        joined.columns = ["left", "right"]
        if len(joined) < 100:
            print(f"  반복 {i}-{j}: 공통 {len(joined)}쌍 — 건너뜀")
            continue
        left = joined["left"].to_numpy()
        right = joined["right"].to_numpy()
        pearson = float(np.corrcoef(left, right)[0, 1])
        rho_s = float(spearmanr(left, right).statistic)
        cluster = np.asarray(
            [f"{a}_{c}" for a, c in zip(
                joined.index.get_level_values("pos_a"),
                joined.index.get_level_values("pos_b"), strict=True)])
        low, high = cluster_bootstrap(left, right, cluster, draws, seed=100 + i * 10 + j)
        pairs.append({"i": i, "j": j, "n": int(len(joined)), "pearson": pearson,
                      "spearman": rho_s, "ci_low": low, "ci_high": high})
        spearmans.append(rho_s)
        print(f"  반복 {i}-{j}: 공통 {len(joined):>7,}쌍  "
              f"Pearson {pearson:.3f} [{low:.3f}, {high:.3f}]  "
              f"Spearman {rho_s:.3f}")

    r1 = float(np.mean([p["pearson"] for p in pairs]))
    k = len(series)
    merged = spearman_brown(r1, k)
    # 짝별 구간의 평균을 Spearman–Brown 으로 변환해 합쳐진 값의 구간을 근사한다
    low = spearman_brown(float(np.mean([p["ci_low"] for p in pairs])), k)
    high = spearman_brown(float(np.mean([p["ci_high"] for p in pairs])), k)
    print(f"  단일 반복 신호 비율 r₁ = {r1:.3f}")
    print(f"  {k}개 반복 평균 (Spearman–Brown) = **{merged:.3f}**  "
          f"[{low:.3f}, {high:.3f}]")
    return {"name": name, "r1": r1, "merged": merged,
            "ci_low": low, "ci_high": high,
            "spearman_r1": float(np.mean(spearmans)), "pairs": pairs}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=2000)
    options = parser.parse_args()

    frame = pyreadr.read_r(str(ROOT / "data" / "fitness" / "GB1__Binding.RData"))[
        "all_variants"]
    frame = frame[~frame["STOP"].eq(True) & ~frame["indel"].eq(True)]
    wt = str(frame[frame["WT"].eq(True)].iloc[0]["aa_seq"])
    print(f"GB1 Binding: 변이체 {len(frame):,}개, 야생형 {len(wt)}자리")
    print(f"반복 짝짓기: 위치쌍·아미노산 키 {KEY} 로 inner join, 양쪽 결측 제거")

    # 고정 참조 모형의 예측 (동결 자료에서 가져온다 — 재적합하지 않는다)
    frozen = pd.read_parquet(
        ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet")
    reference = frozen.set_index(KEY)["predicted_fitness"]
    additive_merged = frozen.set_index(KEY)["f_additive"]
    print(f"고정 참조 모형 예측 {len(reference):,}쌍 (동결 자료)")

    per_rep = {}
    for rep in REPLICATES:
        column = f"fitness{rep}_uncorr"
        table = epsilon(frame, wt, column).set_index(KEY)
        per_rep[rep] = table
        print(f"  반복 {rep}: ε {len(table):,}쌍 ({column})")

    counts = {k: len(v) for k, v in per_rep.items()}
    print(f"\n반복별 포함 범위: {counts}  "
          f"최대-최소 차 {max(counts.values()) - min(counts.values()):,}쌍")
    common = set.intersection(*[set(v.index) for v in per_rep.values()])
    print(f"  세 반복 공통 {len(common):,}쌍 "
          f"(짝별 상관은 그 짝의 공통 집합에서만 계산한다)")

    results = {}

    # A: ε 자체 (반복별 단일효과 — 공유 잡음 없음)
    results["A"] = assess(
        "A. ε̂ 자체 — 반복별 단일효과, 공유 잡음 없음 (보고값 0.957)",
        {k: v["eps_hat"] for k, v in per_rep.items()}, options.draws)

    # B: 기존 잔차 정의 (합쳐진 단일효과가 공유된다)
    shift = (reference - additive_merged).dropna()
    results["B"] = assess(
        "B. ε̂_i − (MoCHI_pred − f_additive,merged) — 기존 방식, 공유 잡음 **있음** (보고값 0.822)",
        {k: (v["eps_hat"] - shift.reindex(v.index)).dropna()
         for k, v in per_rep.items()}, options.draws)

    # C: 실제 목표 변수 (단일효과가 들어가지 않는다)
    results["C"] = assess(
        "C. f_AB,i − MoCHI_pred — **실제 목표 변수**, 공유 잡음 없음",
        {k: (v["f_double"] - reference.reindex(v.index)).dropna()
         for k, v in per_rep.items()}, options.draws)

    print(f"\n{'=' * 68}\n=== 요약\n{'=' * 68}")
    print(f"  {'정의':<46}{'r₁':>7}{'합쳐진':>9}  95% 구간")
    for key in ("A", "B", "C"):
        block = results[key]
        short = block["name"].split(" — ")[0]
        print(f"  {short:<46}{block['r1']:>7.3f}{block['merged']:>9.3f}  "
              f"[{block['ci_low']:.3f}, {block['ci_high']:.3f}]")

    inflation = results["B"]["merged"] - results["C"]["merged"]
    print(f"\n  공유 잡음으로 인한 부풀림 (B − C) = {inflation:+.3f}")
    print(f"  **상한으로 보고해야 하는 값은 C = {results['C']['merged']:.3f}** 다")
    print(f"  Spearman 교차 확인 (단일 반복): "
          f"A {results['A']['spearman_r1']:.3f} / "
          f"B {results['B']['spearman_r1']:.3f} / "
          f"C {results['C']['spearman_r1']:.3f}")

    out = ROOT / "data" / "model_runs" / "reliability_audit.json"
    out.write_text(json.dumps({"draws": options.draws, "counts": counts,
                               "n_common": len(common), "results": results},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
