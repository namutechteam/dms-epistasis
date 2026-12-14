"""A-6·A-9 — 섞은 대조군의 귀무분포와 적층 모형의 끝에서 끝까지 ε 점수.

리뷰 지적 두 개를 한 번에 처리한다. 둘 다 `stack_bilinear.py` 가 저장한 신경망
특성(`stack_nn_fold*.npy`)과 예측(`stack_pred_fold*.npy`)을 쓴다.

**A-6.** 섞은 대조군이 1회 치환뿐이어서 순 기여 +0.0421 에 구간이 없다.
치환을 여러 번 해 **귀무분포**를 만들고 p값과 구간을 붙인다.

치환 방식도 기록한다. nn 열을 **위치쌍 단위로** 섞되, 위치쌍 그룹 크기가
불균등하므로(쌍당 135~700여 개) 두 방식을 모두 낸다.

- `within`: 행 단위로 train/test 각각 안에서 섞는다 — 값의 분포는 보존되고
  "어느 쌍의 값인지"만 깨진다 (원래 방식)
- `cluster`: 위치쌍 **라벨**을 섞는다 — 같은 위치쌍의 값 묶음이 통째로 다른
  위치쌍에 붙는다. 위치쌍 내부 구조는 보존되므로 더 보수적인 귀무가설이다

**A-9.** 적층 모형(+nn)의 ε 설명을 추정이 아니라 측정으로 낸다.
`endtoend_mochi.py` 와 같은 방식, 같은 cluster bootstrap 으로.

두 단계는 비용이 크게 다르다 — A-9 는 적합이 없어 몇 분이고 A-6 는 적합
150회로 세 시간이다. `--stage` 로 갈라 돌릴 수 있고, A-6 는 치환 하나를
끝낼 때마다 폴드별 파일에 적으므로 중단되어도 남은 것만 다시 돈다
(2026-11-18 첫 실행이 fold 5 치환 도중 죽어 세 시간을 잃은 뒤 추가).

실행: python scripts/permutation_null.py [--stage a9] [--permutations 20]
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
from bootstrap_judgment import aggregate, judge  # noqa: E402
from stack_bilinear import baseline_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "model_runs"


def r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    variance = float(np.mean((truth - truth.mean()) ** 2))
    return 1.0 - float(np.mean((truth - prediction) ** 2)) / variance


def fit_fold(matrix: pd.DataFrame, target: np.ndarray,
             train: np.ndarray, test: np.ndarray) -> tuple[float, np.ndarray]:
    model = XGBRegressor(
        n_estimators=400, max_depth=7, learning_rate=0.08, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, n_jobs=4, random_state=0,
        verbosity=0)
    model.fit(matrix[train], target[train])
    prediction = model.predict(matrix[test])
    return r2(target[test], prediction), prediction


def shuffle_within(feature: np.ndarray, masks: list[np.ndarray],
                   rng: np.random.Generator) -> np.ndarray:
    """train/test 각각 안에서 행 단위로 섞는다 (원래 방식)."""
    out = feature.copy()
    for mask in masks:
        index = np.flatnonzero(mask)
        out[index] = feature[rng.permutation(index)]
    return out


def shuffle_cluster(feature: np.ndarray, cluster: np.ndarray,
                    masks: list[np.ndarray],
                    rng: np.random.Generator) -> np.ndarray:
    """위치쌍 라벨을 섞는다 — 같은 크기의 그룹끼리만 바꿀 수는 없으므로
    값 묶음을 순환 배치하고 길이가 다른 부분은 잘라 쓴다. 더 보수적이다."""
    out = feature.copy()
    for mask in masks:
        index = np.flatnonzero(mask)
        groups = pd.Series(index).groupby(cluster[index])
        buckets = [g.to_numpy() for _, g in groups]
        order = rng.permutation(len(buckets))
        for target_bucket, source in zip(buckets, order, strict=True):
            donor = buckets[source]
            take = rng.choice(donor, size=len(target_bucket),
                              replace=len(donor) < len(target_bucket))
            out[target_bucket] = feature[take]
    return out


def run_a6(options, matrix, target, fold, cluster, folds) -> dict:
    """섞은 대조군의 귀무분포. **폴드별 체크포인트**를 남긴다.

    치환 하나를 끝낼 때마다 `permnull_fold{n}.json` 에 적는다. 재실행은 이미
    적힌 것을 읽고 남은 것만 돈다.
    """
    print(f"\n{'=' * 68}\n=== A-6  섞은 대조군의 귀무분포 "
          f"(치환 {options.permutations}회 × 2방식)\n{'=' * 68}")
    plain, stacked, nulls = [], [], {"within": [], "cluster": []}
    for value in folds:
        test = fold == value
        train = ~test
        feature = np.load(RUNS / f"stack_nn_fold{value}.npy")
        assert len(feature) == len(target), f"fold {value} 특성 길이 불일치"

        stamp = RUNS / f"permnull_fold{value}.json"
        done = (json.loads(stamp.read_text(encoding="utf-8"))
                if stamp.exists() else {})

        def save(store=done, path=stamp) -> None:
            path.write_text(json.dumps(store, ensure_ascii=False),
                            encoding="utf-8")

        if "plain" not in done:
            done["plain"] = fit_fold(matrix, target, train, test)[0]
            done["stacked"] = fit_fold(
                matrix.assign(nn=feature), target, train, test)[0]
            save()
        plain.append(done["plain"])
        stacked.append(done["stacked"])
        print(f"  fold {value}: 기준선 {plain[-1]:+.4f} → "
              f"+nn {stacked[-1]:+.4f}", flush=True)

        for kind, count in (("within", options.permutations),
                            ("cluster", options.cluster_permutations)):
            values = done.setdefault(kind, [])
            reused = min(len(values), count)
            for step in range(len(values), count):
                rng = np.random.default_rng(9000 + value * 100 + step)
                shuffled = (shuffle_within(feature, [train, test], rng)
                            if kind == "within"
                            else shuffle_cluster(feature, cluster,
                                                 [train, test], rng))
                values.append(
                    fit_fold(matrix.assign(nn=shuffled), target, train, test)[0])
                save()
                del shuffled
            kept = values[:count]
            nulls[kind].append(kept)
            note = f", 저장분 {reused}회 재사용" if reused else ""
            print(f"    {kind:<8} 귀무 {np.mean(kept):+.4f} ± "
                  f"{np.std(kept):.4f}  (치환 {count}회{note})", flush=True)

    plain_mean = float(np.mean(plain))
    stacked_mean = float(np.mean(stacked))
    print(f"\n  기준선 {plain_mean:+.4f}   +nn {stacked_mean:+.4f}")
    a6 = {"plain": plain_mean, "stacked": stacked_mean,
          "plain_folds": plain, "stacked_folds": stacked}
    for kind in ("within", "cluster"):
        # 치환마다 5겹 평균을 만들어 귀무분포를 구성한다
        per_permutation = np.mean(np.asarray(nulls[kind]), axis=0)
        low, high = np.percentile(per_permutation, [2.5, 97.5])
        net = stacked_mean - float(per_permutation.mean())
        extreme = int((per_permutation >= stacked_mean).sum())
        p_value = (extreme + 1) / (len(per_permutation) + 1)
        print(f"\n  [{kind}] 귀무분포 평균 {per_permutation.mean():+.4f}, "
              f"95% 범위 [{low:+.4f}, {high:+.4f}]")
        print(f"    순 기여 {net:+.4f}   관측값 이상인 치환 "
              f"{extreme}/{len(per_permutation)} → p = {p_value:.4f}")
        a6[kind] = {"null_mean": float(per_permutation.mean()),
                    "null_sd": float(per_permutation.std()),
                    "null_low": float(low), "null_high": float(high),
                    "net": net, "p_value": p_value,
                    "permutations": len(per_permutation),
                    "values": per_permutation.tolist()}
    return a6


def run_a9(options, table, target, fold, cluster, folds) -> dict:
    """적층 모형의 끝에서 끝까지 ε 점수. 적합이 없어 몇 분이면 끝난다."""
    print(f"\n{'=' * 68}\n=== A-9  적층 모형의 끝에서 끝까지 ε 점수"
          f"\n{'=' * 68}")
    prediction = np.full(len(target), np.nan)
    for value in folds:
        saved = np.load(RUNS / f"stack_pred_fold{value}.npy")
        mask = fold == value
        assert len(saved) == int(mask.sum()), f"fold {value} 예측 길이 불일치"
        prediction[mask] = saved
    assert np.isfinite(prediction).all()
    print(f"  적층 예측 결합 — 잔차 pooled R² {r2(target, prediction):+.4f}")

    observed = table["observed_fitness"].to_numpy()
    mochi = table["predicted_fitness"].to_numpy()
    additive = table["f_additive"].to_numpy()
    eps = table["eps_hat"].to_numpy()
    combined = mochi + prediction
    held = ~(table["training_set"].to_numpy() == True)  # noqa: E712

    a9 = {}
    for scope, mask in (("전체", np.ones(len(table), dtype=bool)),
                        ("MoCHI held-out", held)):
        block = aggregate(cluster[mask], eps[mask],
                          {"mochi": (mochi - additive)[mask] - eps[mask],
                           "combined": (combined - additive)[mask] - eps[mask]})
        a9[f"eps_{scope}"] = judge(
            f"적층(+nn) ε 설명 ({scope}, {int(mask.sum()):,}쌍)",
            block, "mochi", "combined", options.draws)
        block = aggregate(cluster[mask], observed[mask],
                          {"mochi": mochi[mask] - observed[mask],
                           "combined": combined[mask] - observed[mask]})
        a9[f"fab_{scope}"] = judge(
            f"적층(+nn) f_AB ({scope}, {int(mask.sum()):,}쌍)",
            block, "mochi", "combined", options.draws)

    print(f"\n  기준선만(측정) 0.8767 → 적층(+nn) "
          f"{a9['eps_전체']['after']:.4f}  (앞서의 추정값은 0.884 였다)")
    return a9


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--permutations", type=int, default=20,
                        help="within 방식 치환 횟수. p = 1/(n+1) 이 하한이므로 "
                             "20회면 p ≥ 0.048 을 말할 수 있다")
    parser.add_argument("--cluster-permutations", type=int, default=10,
                        help="cluster 방식은 더 보수적인 확인용이라 적게 돈다")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--stage", choices=("a6", "a9", "both"), default="both",
                        help="a9 는 적합이 없어 몇 분이면 끝난다. a6 는 폴드별 "
                             "체크포인트를 남기고 재실행 시 남은 것만 돈다")
    options = parser.parse_args()

    missing = [f for f in ("stack_nn_fold1.npy", "stack_pred_fold1.npy")
               if not (RUNS / f).exists()]
    if missing:
        raise SystemExit(
            f"{missing} 가 없습니다 — `python scripts/stack_bilinear.py` 를 먼저 "
            "돌려 신경망 특성과 예측을 저장해야 합니다 (약 2.5시간).")

    table = pd.read_parquet(
        ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet")
    matrix, target, fold = baseline_matrix()
    cluster = table["pos_pair"].to_numpy()
    folds = sorted(np.unique(fold))
    print(f"동결 자료 {len(target):,}쌍, 위치쌍 {len(np.unique(cluster)):,}개")

    # 단계를 따로 돌릴 수 있으므로 이전 결과를 지우지 않고 합친다.
    out = RUNS / "permutation_null.json"
    result = (json.loads(out.read_text(encoding="utf-8"))
              if out.exists() else {})
    if options.stage in ("a6", "both"):
        result["A-6"] = run_a6(options, matrix, target, fold, cluster, folds)
    if options.stage in ("a9", "both"):
        result["A-9"] = run_a9(options, table, target, fold, cluster, folds)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
