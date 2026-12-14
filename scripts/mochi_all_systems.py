"""MoCHI 대조를 세 계 전부에서 한다 (유보 ② 정리).

5차의 MoCHI 대조는 GB1 Binding 에서만 했다. 3차에서 PDZ3 한 계로 일반화해 결론을
냈다가 4차에서 정정한 일이 있으므로, 같은 실수를 막기 위해 나머지 계에서도 낸다.

GRB2-SH3·PSD95-PDZ3 는 두 표현형(abundance=folding, binding)을 **함께** 적합했고,
`predicted_fitness_0.txt` 에 두 표현형 행이 섞여 있다. 어느 행이 어느 표현형인지는
같은 순서로 저장된 `model_data.txt` 의 ``dataset_folding``/``dataset_binding`` 로
가른다. 정합은 ``observed_fitness`` 와 RData ``fitness`` 의 상관으로 확인하고,
깨지면 그 계는 보고하지 않는다.

실행: python scripts/mochi_all_systems.py
"""

from __future__ import annotations

import itertools
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "data" / "doubledeepms_raw" / "Data.zip"
KEY = ["pos_a", "aa_a", "pos_b", "aa_b"]
REPLICATES = (1, 2, 3)
#: (계, 표현형, RData 파일, model_data 의 표현형 표식 컬럼)
TARGETS = [
    ("GB1", "Binding", "GB1__Binding.RData", None),
    ("GRB2-SH3", "Abundance", "GRB2-SH3__Abundance.RData", "dataset_folding"),
    ("GRB2-SH3", "Binding", "GRB2-SH3__Binding.RData", "dataset_binding"),
    ("PSD95-PDZ3", "Abundance", "PSD95-PDZ3__Abundance.RData", "dataset_folding"),
    ("PSD95-PDZ3", "Binding", "PSD95-PDZ3__Binding.RData", "dataset_binding"),
]


def epsilon(frame: pd.DataFrame, wt: str, column: str) -> pd.DataFrame:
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
            rows.append(
                (a[0], a[1], b[0], b[1], float(getattr(row, column)),
                 singles[a] + singles[b] - f_wt)
            )
    table = pd.DataFrame(rows, columns=[*KEY, "f_double", "f_additive"])
    return table.assign(eps_hat=table["f_double"] - table["f_additive"])


def reliability(series: list[pd.Series]) -> tuple[float, int]:
    values, n = [], 0
    for left, right in itertools.combinations(series, 2):
        joined = pd.concat([left, right], axis=1, join="inner").dropna()
        if len(joined) < 200:
            continue
        values.append(float(np.corrcoef(joined.iloc[:, 0], joined.iloc[:, 1])[0, 1]))
        n = max(n, len(joined))
    if not values:
        return float("nan"), 0
    r1 = float(np.mean(values))
    k = len(series)
    return k * r1 / (1 + (k - 1) * r1), n


def load_mochi(system: str, flag: str | None) -> pd.DataFrame:
    base = f"Data/mochi/{system}/mochi__fit_tmodel_3state_sparse_dimsum128/"
    with zipfile.ZipFile(ARCHIVE) as archive:
        predicted = pd.read_csv(archive.open(base + "predicted_fitness_0.txt"), sep="\t")
        data = pd.read_csv(archive.open(base + "model_data.txt"), sep="\t")
    if len(predicted) != len(data):
        raise RuntimeError(
            f"predicted({len(predicted):,}) 와 model_data({len(data):,}) 행 수가 다릅니다"
        )
    predicted = predicted.reset_index(drop=True)
    data = data.reset_index(drop=True)
    if flag is not None:
        mask = data[flag].eq(1) | data[flag].eq(True)
        predicted = predicted[mask.to_numpy()].reset_index(drop=True)
    return predicted


def main() -> int:
    print(f"{'계 / 표현형':<24}{'ε쌍':>9}{'정합':>8}{'ρ(ε)':>8}"
          f"{'R²(MoCHI)':>11}{'ρ옛(B)':>9}{'ρ정정(C)':>11}{'차':>8}{'여지':>8}")
    rows = []
    for system, phenotype, rdata, flag in TARGETS:
        label = f"{system} / {phenotype}"
        frame = pyreadr.read_r(str(ROOT / "data" / "fitness" / rdata))["all_variants"]
        frame = frame[~frame["STOP"].eq(True) & ~frame["indel"].eq(True)]
        wt = str(frame[frame["WT"].eq(True)].iloc[0]["aa_seq"])

        merged = epsilon(frame, wt, "fitness").set_index(KEY)
        per_rep = {}
        for rep in REPLICATES:
            table = epsilon(frame, wt, f"fitness{rep}_uncorr")
            if len(table):
                per_rep[rep] = table.set_index(KEY)
        rho_eps, _ = reliability([t["eps_hat"] for t in per_rep.values()])

        try:
            mochi = load_mochi(system, flag)
        except Exception as exc:  # noqa: BLE001
            print(f"{label:<24} MoCHI 읽기 실패: {exc}")
            continue
        mochi = mochi[
            mochi["seq"].str.replace("0", "", regex=False).str.len() == 2
        ].copy()
        if mochi.empty:
            print(f"{label:<24} 이중 예측이 없습니다")
            continue
        keys = [tuple((i, c) for i, c in enumerate(s) if c != "0") for s in mochi["seq"]]
        mochi["pos_a"] = [k[0][0] for k in keys]
        mochi["aa_a"] = [k[0][1] for k in keys]
        mochi["pos_b"] = [k[1][0] for k in keys]
        mochi["aa_b"] = [k[1][1] for k in keys]
        mochi = mochi.groupby(KEY).first()

        joined = merged.join(
            mochi[["observed_fitness", "predicted_fitness"]], how="inner"
        ).dropna(subset=["observed_fitness"])
        if len(joined) < 200:
            print(f"{label:<24} 맞춰진 쌍 {len(joined)}개 — 너무 적습니다")
            continue
        agreement = float(
            np.corrcoef(joined["f_double"], joined["observed_fitness"])[0, 1]
        )
        shift = joined["predicted_fitness"] - joined["f_additive"]
        var_eps = float(np.var(joined["eps_hat"]))
        var_resid = float(np.var(joined["eps_hat"] - shift))
        explained = 1.0 - var_resid / var_eps
        # 정의 B (옛 방식) — `shift` 안의 **합쳐진** 단일효과 f_A,m + f_B,m 가 두
        # 반복에 같은 값으로 들어가 상관을 부풀린다. GB1 에서 +0.012 가 확인됐다.
        resid_reps = [
            (table["eps_hat"] - shift.reindex(table.index)).dropna()
            for table in per_rep.values()
        ]
        rho_resid, _ = reliability(resid_reps)
        headroom = rho_resid * var_resid / var_eps

        # 정의 C (정정) — 실제 목표 변수 f_AB,i − MoCHI_pred. 단일효과가 들어가지
        # 않고 MoCHI_pred 는 고정 참조 모형의 결정론적 출력이라 공유해도 잡음이
        # 생기지 않는다. `reliability_audit.py` A-4 가 GB1 에서 쓴 것과 같은 정의.
        reference = joined["predicted_fitness"]
        resid_reps_c = [
            (table["f_double"] - reference.reindex(table.index)).dropna()
            for table in per_rep.values()
        ]
        rho_resid_c, _ = reliability(resid_reps_c)
        headroom_c = rho_resid_c * var_resid / var_eps

        flagged = "" if agreement > 0.99 else "  ** 정합 깨짐"
        print(f"{label:<24}{len(joined):>9,}{agreement:>8.4f}{rho_eps:>8.3f}"
              f"{explained:>+11.3f}{rho_resid:>9.3f}{rho_resid_c:>11.3f}"
              f"{rho_resid_c - rho_resid:>+8.3f}{headroom_c:>8.3f}{flagged}")
        rows.append(
            {
                "system": label, "n_pairs": len(joined), "agreement": agreement,
                "rho_eps": rho_eps, "r2_mochi": explained,
                "rho_resid_old": rho_resid, "headroom_old": headroom,
                "rho_resid": rho_resid_c, "headroom": headroom_c,
                "shared_noise_inflation": rho_resid - rho_resid_c,
            }
        )

    out = ROOT / "data" / "mochi_all_systems.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\n저장: {out}")
    print()
    print("ρ옛(B) 은 합쳐진 단일효과가 두 반복에 공유되어 부풀려진 값이고,")
    print("ρ정정(C) 은 실제 목표 변수 f_AB,i − MoCHI_pred 로 다시 잰 값이다.")
    print("여지 = ρ정정 × Var(잔차)/Var(ε̂) — 보고에는 정정값만 쓴다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
