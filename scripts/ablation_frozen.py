"""그림 2 의 세 패널을 **동결 분할에서** 다시 계산한다 (2026-11-26).

패널 B·C 의 사다리는 평가 폴드를 파일로 동결하기 전의 개발 실행값이었다.
같은 위치쌍 분할을 쓰지만 동결 폴드 파일을 쓰지 않았으므로 본문 기준선
0.3457 과 직접 비교할 수 없었고, 그 사실을 본문과 보조파일에 주석으로
달아 두었다. 이 스크립트가 그 주석을 없앤다.

세 패널 모두 `data/frozen/gb1_binding_frozen.parquet` 하나에서 나온다.

- **A. 조회 기준선** — 분할 종류를 바꿔 가며, 예측 내용이 없는 암기 규칙이
  얼마를 먹는지. 세 가지 규칙을 재고 그중 최고를 보고한다.
- **B. 분해** — 단일효과만 → +구조 전부 → +아미노산 정체성
- **C. 3라운드** — 초기 특성 → 구조·물성·단일효과·잠재형질 확장 → FoldX·EVE·MSA

B·C 의 마지막 칸은 특성 113개 전부이므로 **기준선 0.3457 과 같아야 한다.**
스크립트가 그것을 단언으로 확인한다.

실행: python scripts/ablation_frozen.py [--only {all,a}]
출력: data/model_runs/ablation_frozen.json

`--only a` 는 패널 A 만 다시 재고 B·C 는 기존 결과를 그대로 둔다. 패널 A 는
평균 조회라 비용이 없고 B·C 는 적합 30회라 한 시간쯤 걸리기 때문이다.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet"
OUT = ROOT / "data" / "model_runs" / "ablation_frozen.json"
AMINO = "ACDEFGHIKLMNPQRSTVWY"
BASELINE = 0.3457

#: 특성 묶음. 이름이 곧 사다리의 칸이다.
STRUCTURE_EARLY = ["d_ca", "separation", "rsasa_a", "rsasa_b"]
STRUCTURE_LATE = ["d_min", "depth_a", "depth_b", "iface_a", "iface_b"]
PROPERTIES = [f"d{p}_{s}" for p in ("hydro", "volume", "charge")
              for s in ("a", "b")]
OBSERVED = ["f_a", "f_b"]
LATENT = ["additive_trait_folding", "additive_trait_binding"]
MSA = ["cons_a", "cons_b", "freqmut_a", "freqmut_b", "freqwt_a", "freqwt_b"]


def onehot(table: pd.DataFrame, column: str, prefix: str) -> pd.DataFrame:
    return pd.DataFrame(
        {f"{prefix}_{c}": (table[column] == c).astype(np.int8) for c in AMINO},
        index=table.index)


def build(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """사다리에 쓰는 특성 묶음들. 전부 합치면 기준선의 113개다."""
    derived_foldx = table[["foldx_a", "foldx_b"]].assign(
        foldx_sum=table["foldx_a"] + table["foldx_b"],
        foldx_max=table[["foldx_a", "foldx_b"]].max(axis=1))
    derived_eve = table[["eve_a", "eve_b"]].assign(
        eve_sum=table["eve_a"] + table["eve_b"],
        eve_min=table[["eve_a", "eve_b"]].min(axis=1))
    return {
        "structure_early": table[STRUCTURE_EARLY],
        "structure_late": table[STRUCTURE_LATE],
        "mutant_identity": pd.concat(
            [onehot(table, "aa_a", "ma"), onehot(table, "aa_b", "mb")],
            axis=1),
        "wildtype_identity": pd.concat(
            [onehot(table, "wt_a", "wa"), onehot(table, "wt_b", "wb")],
            axis=1),
        "properties": table[PROPERTIES],
        "observed": table[OBSERVED],
        "latent": table[LATENT],
        "foldx": derived_foldx,
        "eve": derived_eve,
        "msa": table[MSA],
    }


#: 패널 B — 분해. (칸 이름, 쓰는 묶음)
PANEL_B = [
    ("Measured single-mutant effects", ["observed"]),
    ("+ structural descriptors",
     ["observed", "structure_early", "structure_late"]),
    ("+ amino-acid identity",
     ["observed", "structure_early", "structure_late", "mutant_identity",
      "wildtype_identity", "properties", "latent", "foldx", "eve", "msa"]),
]

#: 패널 C — 3라운드.
PANEL_C = [
    ("Round 1", ["structure_early", "mutant_identity"]),
    ("Round 2",
     ["structure_early", "structure_late", "mutant_identity",
      "wildtype_identity", "properties", "observed", "latent"]),
    ("Round 3",
     ["structure_early", "structure_late", "mutant_identity",
      "wildtype_identity", "properties", "observed", "latent", "foldx",
      "eve", "msa"]),
]


def r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    """본문 관례 — 분모는 평균제곱편차, 분자는 평균제곱잔차."""
    var = float(np.mean((truth - truth.mean()) ** 2))
    return 1.0 - float(np.mean((truth - prediction) ** 2)) / var


def run_rung(matrix: pd.DataFrame, target: np.ndarray,
             fold: np.ndarray) -> dict:
    scores = []
    for value in sorted(np.unique(fold)):
        train = fold != value
        model = XGBRegressor(
            n_estimators=400, max_depth=7, learning_rate=0.08, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, n_jobs=4,
            random_state=0, verbosity=0)
        model.fit(matrix[train], target[train])
        scores.append(r2(target[~train], model.predict(matrix[~train])))
    return {"folds": scores, "mean": float(np.mean(scores)),
            "sd": float(np.std(scores)), "n_features": int(matrix.shape[1])}


def ladder(name: str, rungs: list, blocks: dict, target: np.ndarray,
           fold: np.ndarray) -> list[dict]:
    rows = []
    for label, keys in rungs:
        matrix = pd.concat([blocks[k] for k in keys],
                           axis=1).reset_index(drop=True)
        start = time.time()
        result = run_rung(matrix, target, fold)
        result.update(panel=name, label=label,
                      seconds=round(time.time() - start, 1))
        rows.append(result)
        print(f"  {name} {label:<34}특성 {result['n_features']:>3}개  "
              f"R² {result['mean']:+.4f} ± {result['sd']:.4f}  "
              f"({result['seconds']:.0f}초)")
    return rows


# --------------------------------------------------------------- 패널 A
def lookup_scores(table: pd.DataFrame, target: np.ndarray,
                  fold: np.ndarray) -> dict[str, float]:
    """암기 규칙 셋. 학습 폴드의 평균만 쓰고, 없는 조합은 전체 평균으로.

    - pair      : 그 위치쌍의 평균 잔차 (어느 두 자리인가)
    - mut_pair  : 그 돌연변이 아미노산 쌍의 평균 잔차 (어느 두 아미노산인가)
    - combined  : 두 평균을 더하고 전체 평균을 한 번 뺀다

    `aa_pair` 를 야생형까지 넣은 네 글자 키로 두면 집단이 너무 잘게 쪼개져
    학습 폴드의 평균이 잡음이 된다(측정값 −0.10 ~ −0.17). 그래서 돌연변이
    아미노산 두 글자를 쓴다. 어느 규칙도 구조·물성 입력을 쓰지 않는다.
    """
    pair_key = table["pos_pair"].astype(str).to_numpy()
    mut_key = (table["aa_a"] + table["aa_b"]).to_numpy()
    out: dict[str, list[float]] = {"pair": [], "mut_pair": [], "combined": []}
    frame = pd.DataFrame({"pair": pair_key, "mut": mut_key, "y": target})
    for value in sorted(np.unique(fold)):
        train = fold != value
        grand = float(target[train].mean())
        pair_mean = frame[train].groupby("pair")["y"].mean()
        mut_mean = frame[train].groupby("mut")["y"].mean()
        p = frame.loc[~train, "pair"].map(pair_mean).fillna(grand).to_numpy()
        m = frame.loc[~train, "mut"].map(mut_mean).fillna(grand).to_numpy()
        truth = target[~train]
        out["pair"].append(r2(truth, p))
        out["mut_pair"].append(r2(truth, m))
        out["combined"].append(r2(truth, p + m - grand))
    return {k: float(np.mean(v)) for k, v in out.items()}


def panel_a(table: pd.DataFrame, target: np.ndarray,
            frozen_fold: np.ndarray) -> list[dict]:
    rows = []

    variant = np.empty(len(table), dtype=int)
    for index, (_, test) in enumerate(
            KFold(5, shuffle=True, random_state=0).split(table), start=1):
        variant[test] = index

    position = np.empty(len(table), dtype=int)
    groups = table["pos_a"].astype(str).to_numpy()
    for index, (_, test) in enumerate(
            GroupKFold(5).split(table, groups=groups), start=1):
        position[test] = index

    for name, fold in (("Variant", variant), ("Position pair", frozen_fold),
                       ("Position", position)):
        scores = lookup_scores(table, target, fold)
        best = max(scores.values())
        rows.append({"panel": "A", "label": name, "best": best, **scores})
        print(f"  A {name:<16}pair {scores['pair']:+.4f}  "
              f"mut_pair {scores['mut_pair']:+.4f}  "
              f"combined {scores['combined']:+.4f}  → 최고 {best:+.4f}")
    return rows


def main() -> int:
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("all", "a"), default="all")
    options = parser.parse_args()

    table = pd.read_parquet(FROZEN)
    target = table["resid"].to_numpy()
    fold = table["fold"].to_numpy()
    blocks = build(table)
    print(f"동결 자료 {len(table):,}행, 위치쌍 "
          f"{table['pos_pair'].nunique():,}개, 폴드 {len(np.unique(fold))}개\n")

    print("패널 A — 조회 기준선 (암기 규칙)")
    rows_a = panel_a(table, target, fold)

    if options.only == "a":
        payload = json.loads(OUT.read_text(encoding="utf-8"))
        payload["panel_a"] = rows_a
        OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        print(f"\n패널 A 만 갱신했습니다: {OUT}")
        return 0

    print("\n패널 B — 분해")
    rows_b = ladder("B", PANEL_B, blocks, target, fold)

    print("\n패널 C — 3라운드")
    rows_c = ladder("C", PANEL_C, blocks, target, fold)

    full_b, full_c = rows_b[-1], rows_c[-1]
    for row in (full_b, full_c):
        if row["n_features"] != 113:
            raise SystemExit(f"{row['panel']} 마지막 칸이 특성 "
                             f"{row['n_features']}개입니다 (113이어야 합니다)")
        if abs(row["mean"] - BASELINE) > 5e-4:
            raise SystemExit(f"{row['panel']} 마지막 칸 {row['mean']:.4f} 가 "
                             f"기준선 {BASELINE} 와 다릅니다")
    print(f"\n두 사다리의 마지막 칸이 기준선 {BASELINE} 와 일치합니다.")

    payload = {"baseline": BASELINE, "panel_a": rows_a,
               "panel_b": rows_b, "panel_c": rows_c}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"저장: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
