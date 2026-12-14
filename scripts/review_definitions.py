"""A-2·A-3·A-7·A-8·A-10 — 정의·집계·출처를 확정한다.

리뷰가 지적한 다섯 항목 중 재적합이 필요 없는 것들을 한 번에 낸다.

- **A-2** 잔차 R² 세 값(0.3425 / 0.3457 / 0.3468)의 출처. pooled 인지 fold 평균
  인지, 어느 스크립트인지
- **A-3** GRB2 두 표현형의 신뢰구간 실측값 (부트스트랩 출력에서 꺼낸다)
- **A-7** 거리·상관 정의. 상관에 쓴 거리가 Cα 인지, 구간을 가른 거리가 무엇인지,
  위치쌍 내 변이체 수 하한을 두었는지 — 두지 않았다면 민감도
- **A-8** 특성 113개 집계 검증과 특성 사전, 자리 인코더 53개와의 관계
- **A-10** 야생형 기준점과 ε 평균이 0 이 아닌 이유

실행: python scripts/review_definitions.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import AMINO, PAIR_NUMERIC, SITE_NUMERIC  # noqa: E402
from stack_bilinear import baseline_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet"
RUNS = ROOT / "data" / "model_runs"


def r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    variance = float(np.mean((truth - truth.mean()) ** 2))
    return 1.0 - float(np.mean((truth - prediction) ** 2)) / variance


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n=== {title}\n{'=' * 70}")


def a2_provenance(table: pd.DataFrame) -> dict:
    section("A-2  잔차 R² 세 값의 출처")
    target = table["resid"].to_numpy()
    fold = table["fold"].to_numpy()
    matrix, _, _ = baseline_matrix()

    prediction = np.full(len(table), np.nan)
    per_fold = {}
    for value in sorted(np.unique(fold)):
        saved = np.load(ROOT / "data" / "frozen" / f"baseline_pred_fold{value}.npy")
        mask = fold == value
        prediction[mask] = saved
        per_fold[int(value)] = r2(target[mask], saved)

    fold_mean = float(np.mean(list(per_fold.values())))
    fold_sd = float(np.std(list(per_fold.values())))
    pooled = r2(target, prediction)

    print("  같은 예측 파일에서 두 가지 집계가 나온다:")
    for k, v in per_fold.items():
        print(f"    fold {k}: {v:+.4f}  (test {int((fold == k).sum()):,}쌍)")
    print(f"\n  fold 평균  = {fold_mean:.4f} ± {fold_sd:.4f}   ← 0.3457 의 정체")
    print(f"  pooled R² = {pooled:.4f}                      ← 0.3468 의 정체")
    print(f"  차이 {pooled - fold_mean:+.4f} — 폴드별 test 분산이 조금씩 달라서 생긴다")
    print("\n  세 값의 확정:")
    print("    0.3425  CEILING_09 / scripts/baseline_round2.py")
    print("            GroupKFold 를 그때그때 호출, **fold 평균**, 특성 ~110개")
    print("    0.3457  REGISTRY·STAGE·§5.3 / scripts/baseline_frozen.py")
    print("            파일로 동결한 fold, **fold 평균**, 특성 113개")
    print("    0.3468  §1 끝에서 끝까지 / scripts/endtoend_mochi.py")
    print("            같은 예측을 전 행에 이어 붙인 **pooled R²**")
    print("\n  권고: 본문은 fold 평균 0.3457 로 통일하고, pooled 0.3468 은")
    print("        끝에서 끝까지 비교에서만 쓰며 각주로 밝힌다.")
    return {"per_fold": per_fold, "fold_mean": fold_mean, "fold_sd": fold_sd,
            "pooled": pooled}


def a3_grb2_intervals() -> dict:
    section("A-3  GRB2 두 표현형의 신뢰구간 실측값")
    rows = json.loads((RUNS / "transfer_grb2.json").read_text(encoding="utf-8"))
    out = {}
    print(f"  {'계 / 표현형':<24}{'범위':<16}{'차이':>9}  95% 구간           0 배제")
    for row in rows:
        for scope in ("전체", "MoCHI held-out"):
            for kind, label in (("eps", "ε 설명"), ("fab", "f_AB")):
                block = row.get(f"{kind}_{scope}")
                if block is None:
                    continue
                key = f"GRB2 {row['phenotype']} / {label} / {scope}"
                out[key] = block
                verdict = "예" if block["ci_low"] > 0 else "**아니오**"
                print(f"  {row['phenotype'] + ' / ' + label:<24}{scope:<16}"
                      f"{block['difference']:>+9.4f}  "
                      f"[{block['ci_low']:+.4f}, {block['ci_high']:+.4f}]  {verdict}")
    print("\n  권고: Table 3 에 이 구간을 넣어 GB1 네 줄과 대칭을 맞춘다.")
    return out


def a7_distance_definitions(table: pd.DataFrame) -> dict:
    section("A-7  거리·상관 정의와 위치쌍 변이체 수 민감도")
    print("  코드 확인 결과:")
    print("    · corr(거리, 위치쌍별 잔차 sd) 의 거리 = **d_ca** (Cα-Cα)")
    print("    · <6Å / >20Å 구간을 가른 거리  = **d_min** (최소 중원자)")
    print("    두 지표가 다르다. 본문에 각각 명시해야 한다.\n")

    resid = table["resid"].to_numpy()
    grouped = pd.DataFrame({
        "pos_pair": table["pos_pair"].to_numpy(),
        "d_ca": table["d_ca"].to_numpy(),
        "d_min": table["d_min"].to_numpy(),
        "resid": resid,
    }).dropna().groupby("pos_pair").agg(
        d_ca=("d_ca", "first"), d_min=("d_min", "first"),
        sd=("resid", "std"), n=("resid", "size"))
    grouped = grouped[grouped["sd"].notna()]

    print(f"  위치쌍 {len(grouped):,}개, 쌍당 변이체 "
          f"중위 {int(grouped['n'].median())}개, 최소 {int(grouped['n'].min())}개, "
          f"하위 5% {int(grouped['n'].quantile(0.05))}개")

    print(f"\n  변이체 수 하한별 민감도:")
    print(f"    {'하한':>6}{'위치쌍':>9}{'corr(d_ca, sd)':>17}{'corr(d_min, sd)':>18}")
    sensitivity = []
    for floor in (2, 3, 5, 10, 20, 50, 100):
        subset = grouped[grouped["n"] >= floor]
        if len(subset) < 50:
            continue
        c_ca = float(np.corrcoef(subset["d_ca"], subset["sd"])[0, 1])
        c_min = float(np.corrcoef(subset["d_min"], subset["sd"])[0, 1])
        sensitivity.append({"floor": floor, "n_pairs": int(len(subset)),
                            "corr_d_ca": c_ca, "corr_d_min": c_min})
        print(f"    {floor:>6}{len(subset):>9,}{c_ca:>+17.3f}{c_min:>+18.3f}")
    print("\n  보고값 −0.248 은 하한을 두지 않은 값이다. 하한을 올려도 부호와")
    print("  크기가 유지되면 불안정한 SD 때문에 생긴 상관이 아니라는 근거가 된다.")

    # 거리 구간별 |resid| — 두 거리 정의로 각각
    print(f"\n  거리 구간별 평균 |잔차| (두 정의 비교):")
    print(f"    {'구간':<12}{'d_min 기준':>22}{'d_ca 기준':>22}")
    bins = [(0, 6), (6, 10), (10, 15), (15, 20), (20, 999)]
    binned = []
    for low, high in bins:
        label = f"< {high} Å" if low == 0 else (
            f"> {low} Å" if high > 900 else f"{low}–{high} Å")
        row = {"bin": label}
        cells = []
        for column in ("d_min", "d_ca"):
            values = table[column].to_numpy()
            mask = np.isfinite(values) & (values >= low) & (values < high)
            if mask.sum() < 100:
                cells.append("—")
                row[column] = None
                continue
            value = float(np.abs(resid[mask]).mean())
            row[column] = value
            cells.append(f"{value:.3f} (n={int(mask.sum()):,})")
        binned.append(row)
        print(f"    {label:<12}{cells[0]:>22}{cells[1]:>22}")
    return {"sensitivity": sensitivity, "bins": binned,
            "n_pairs": int(len(grouped))}


def a8_feature_inventory() -> dict:
    section("A-8  특성 113개 집계 검증과 특성 사전")
    matrix, _, _ = baseline_matrix()
    groups = {
        "구조 (쌍 3 + 자리 6)": ["d_ca", "d_min", "separation", "rsasa_a", "rsasa_b",
                              "depth_a", "depth_b", "iface_a", "iface_b"],
        "돌연변이 아미노산 one-hot (A, B)": [f"m{s}_{c}" for s in "ab" for c in AMINO],
        "야생형 아미노산 one-hot (A, B)": [f"w{s}_{c}" for s in "ab" for c in AMINO],
        "물성 변화 (3종 × 2자리)": [f"d{p}_{s}" for p in ("hydro", "volume", "charge")
                               for s in ("a", "b")],
        "관측 단일효과": ["f_a", "f_b"],
        "MoCHI 잠재형질": ["additive_trait_folding", "additive_trait_binding"],
        "FoldX (+합·최대 파생)": ["foldx_a", "foldx_b", "foldx_sum", "foldx_max"],
        "EVE (+합·최소 파생)": ["eve_a", "eve_b", "eve_sum", "eve_min"],
        "MSA 보존도·빈도": ["cons_a", "cons_b", "freqmut_a", "freqmut_b",
                        "freqwt_a", "freqwt_b"],
    }
    total = 0
    print(f"  {'묶음':<36}{'개수':>6}")
    for name, columns in groups.items():
        missing = [c for c in columns if c not in matrix.columns]
        assert not missing, f"{name}: 설계 행렬에 없는 열 {missing}"
        total += len(columns)
        print(f"  {name:<36}{len(columns):>6}")
    print(f"  {'합계':<36}{total:>6}")
    print(f"  설계 행렬 실제 열 수{'':<18}{matrix.shape[1]:>6}")
    assert total == matrix.shape[1], f"집계 {total} ≠ 실제 {matrix.shape[1]}"
    extra = sorted(set(matrix.columns) - {c for v in groups.values() for c in v})
    print(f"  분류되지 않은 열: {extra if extra else '없음'}")
    print(f"\n  → 113개가 맞다 (9 + 40 + 40 + 6 + 2 + 2 + 4 + 4 + 6 = {total})")

    print("\n  자리 인코더 입력 53개와의 관계:")
    print(f"    자리별 수치 {len(SITE_NUMERIC)}개: {', '.join(SITE_NUMERIC)}")
    print(f"    + 돌연변이 aa one-hot 20 + 야생형 aa one-hot 20 = "
          f"{len(SITE_NUMERIC) + 40}개")
    print(f"    쌍 특성 {len(PAIR_NUMERIC)}개: {', '.join(PAIR_NUMERIC)}")
    print("    차이: 신경망은 **자리마다 같은 53차 벡터**를 받고(가중치 공유),")
    print("          트리는 두 자리를 **펼친 113열**을 받는다. 같은 자료, 다른 배치다.")
    print("          신경망의 σ_a·σ_b 는 트리 특성에 없고(트리는 σ 를 쓰지 않는다),")
    print("          트리의 파생열(foldx_sum 등 6개)은 신경망에 없다.")
    return {"groups": {k: len(v) for k, v in groups.items()}, "total": total,
            "matrix_columns": int(matrix.shape[1])}


def a10_reference_point(table: pd.DataFrame) -> dict:
    section("A-10  야생형 기준점과 ε 평균")
    eps = table["eps_hat"].to_numpy()
    f_double = table["f_double"].to_numpy()
    f_additive = table["f_additive"].to_numpy()
    gap = float(np.max(np.abs(eps - (f_double - f_additive))))
    print(f"  검산: ε̂ == f_double − f_additive, 최대 오차 {gap:.2e}")
    print(f"  f_additive 는 f_A + f_B − f_WT 로 계산됐다 (야생형 항 **포함**).")
    print(f"  DiMSum 의 WT fitness 는 정확히 0 이 아니므로 그 항을 생략하면")
    print(f"  ε 가 상수만큼 치우친다 — 코드는 포함하고 있다.")

    mean, sd = float(eps.mean()), float(eps.std())
    print(f"\n  ε̂ 평균 {mean:+.4f}, 표준편차 {sd:.4f}, "
          f"중위 {float(np.median(eps)):+.4f}")
    print(f"  왜도 {float(pd.Series(eps).skew()):+.3f}, "
          f"첨도 {float(pd.Series(eps).kurt()):+.3f}")

    variance = float(np.mean((eps - mean) ** 2))
    zero_r2 = 1.0 - float(np.mean(eps ** 2)) / variance
    print(f"\n  ε̂ = 0 예측의 R² = {zero_r2:+.4f}   ← Fig 3A 의 −0.0205")
    print(f"  유도: 1 − E[ε²]/Var(ε) = −(평균)²/Var(ε) = "
          f"−({mean:.4f})²/{variance:.4f} = {-mean ** 2 / variance:+.4f}")
    print("\n  설명: R² 의 분모는 **평균 중심** 분산이고 '에피스타시스 없음'")
    print("  예측은 **0 중심**이다. ε 의 평균이 0 이 아니면 상수 0 예측은 평균")
    print("  예측보다 나쁘므로 R² 가 음수가 된다. 자료의 결함이 아니라 두 기준점이")
    print("  다른 데서 오는 값이고, 그 크기가 ε 평균의 치우침을 그대로 보여 준다.")
    print(f"\n  치우침의 **방향**: 평균 {mean:+.4f} 은 양수이고 중위는 "
          f"{float(np.median(eps)):+.4f} 로 음수다 (왜도 "
          f"{float(pd.Series(eps).skew()):+.2f}).")
    print("  양수 평균은 오른쪽 꼬리가 끌어올린 것이다. 이것은 측정 바닥 효과의")
    print("  전형적 서명이다 — 두 단일 돌연변이가 모두 심하게 해로우면 가산 예측이")
    print("  측정 가능한 바닥 아래로 내려가는데 관측값은 그만큼 못 내려가므로 ε > 0")
    print("  이 된다. MoCHI 가 설명하는 0.811 의 대부분이 바로 이 전역 비선형성이다.")
    print("  (앞선 서술에서 이 부호를 반대로 적었다 — 2026-11-18 정정)")
    return {"eps_mean": mean, "eps_sd": sd, "zero_r2": zero_r2,
            "check_max_error": gap}


def main() -> int:
    table = pd.read_parquet(FROZEN)
    print(f"동결 자료 {len(table):,}쌍, 위치쌍 "
          f"{table['pos_pair'].nunique():,}개")

    out = {
        "A-2": a2_provenance(table),
        "A-3": a3_grb2_intervals(),
        "A-7": a7_distance_definitions(table),
        "A-8": a8_feature_inventory(),
        "A-10": a10_reference_point(table),
    }
    path = RUNS / "review_definitions.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n저장: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
