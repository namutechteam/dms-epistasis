"""단계 0 — 특성·잡음·분할을 한 파일로 동결한다.

왜 동결하는가: 기준선(R² 0.3425)과 모델이 **같은 분할, 같은 특성**을 보지 않으면
비교가 성립하지 않는다. EpiSAR-X 에서 제안 모델이 등록 예산을 못 받고 기준선은
받은 상태로 판정이 나간 일이 있었다. 여기서는 양쪽이 같은 parquet 을 읽는다.

동결하는 것:

- 특성 110여 개 (`CEILING_09.md` 의 최종 기준선과 **같은 구성**)
- 변이체별 잡음 분산 `var_pair = σ²_AB + σ²_A + σ²_B` (모델의 역가중 손실용)
- 위치쌍 단위 5겹 fold 번호 (`GroupKFold(5)`, 입력 순서에 의존하므로 파일로 고정)
- 목표 `resid`, 참고용 `eps_hat`·`f_additive`·`f_double`·MoCHI 예측

실행: python scripts/freeze_dataset.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strong_baseline import (  # noqa: E402
    AMINO,
    OFFSET,
    PROPERTIES,
    atoms_by_residue,
    ca_bfactor,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "frozen"
KEY = ["pos_a", "aa_a", "pos_b", "aa_b"]
MSA_OFFSET = 228
EVE_OFFSET = 228


def epsilon_with_sigma(frame: pd.DataFrame, wt: str) -> pd.DataFrame:
    """ε̂ 와 잡음 분산. σ 는 DiMSum 의 반복 기반 추정이다."""
    wt_row = frame[frame["WT"].eq(True)].iloc[0]
    f_wt = float(wt_row["fitness"])
    f_wt = 0.0 if not np.isfinite(f_wt) else f_wt

    usable = frame[frame["fitness"].notna() & frame["sigma"].notna()]
    muts = [
        tuple((i, a) for i, (a, w) in enumerate(zip(s, wt, strict=True)) if a != w)
        for s in usable["aa_seq"].to_numpy()
    ]
    usable = usable.assign(muts=muts, n_mut=[len(m) for m in muts])
    singles = {
        row.muts[0]: (float(row.fitness), float(row.sigma))
        for row in usable[usable["n_mut"] == 1].itertuples()
    }
    rows = []
    for row in usable[usable["n_mut"] == 2].itertuples():
        a, b = row.muts
        if a not in singles or b not in singles:
            continue
        fa, sa = singles[a]
        fb, sb = singles[b]
        rows.append(
            (a[0], a[1], b[0], b[1], float(row.fitness), float(row.sigma),
             fa, sa, fb, sb, fa + fb - f_wt,
             float(row.sigma) ** 2 + sa**2 + sb**2)
        )
    table = pd.DataFrame(
        rows,
        columns=[*KEY, "f_double", "sigma_double", "f_a", "sigma_a", "f_b", "sigma_b",
                 "f_additive", "var_pair"],
    )
    return table.assign(eps_hat=table["f_double"] - table["f_additive"])


def ca_coordinates(path: Path, chains: set[str]) -> dict[int, np.ndarray]:
    """잔기별 **Cα** 좌표. 원자명을 명시적으로 확인한다.

    2026-11-18: 이전에는 ``atoms_by_residue`` 의 첫 원소를 Cα 로 썼는데 그것은
    파일 순서상 **N** 이다 (2gb1 의 56잔기 모두 N 이 먼저 온다). 그래서 특성
    ``d_ca`` 가 실제로는 N–N 거리였다. 두 값의 상관은 0.976 이고 최대 차는
    2.95 Å 다.
    """
    out: dict[int, np.ndarray] = {}
    seen_model = False
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            seen_model = True
            continue
        if seen_model or not line.startswith("ATOM"):
            continue
        if line[21] not in chains or line[12:16].strip() != "CA":
            continue
        number = int(line[22:26])
        if number not in out:
            out[number] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pyreadr.read_r(str(ROOT / "data" / "fitness" / "GB1__Binding.RData"))[
        "all_variants"
    ]
    frame = frame[~frame["STOP"].eq(True) & ~frame["indel"].eq(True)]
    wt = str(frame[frame["WT"].eq(True)].iloc[0]["aa_seq"])
    table = epsilon_with_sigma(frame, wt)
    print(f"ε쌍 {len(table):,} (σ 결측 제외)")

    mochi = pd.read_csv(
        ROOT / "data" / "mochi_fits" / "GB1_predicted_fitness.txt", sep="\t"
    )
    mochi = mochi[mochi["seq"].str.replace("0", "", regex=False).str.len() == 2].copy()
    keys = [tuple((i, c) for i, c in enumerate(s) if c != "0") for s in mochi["seq"]]
    mochi["pos_a"] = [k[0][0] for k in keys]
    mochi["aa_a"] = [k[0][1] for k in keys]
    mochi["pos_b"] = [k[1][0] for k in keys]
    mochi["aa_b"] = [k[1][1] for k in keys]
    table = table.merge(
        mochi[[*KEY, "observed_fitness", "predicted_fitness", "additive_trait_folding",
               "additive_trait_binding", "training_set"]],
        on=KEY, how="inner",
    )
    agreement = float(np.corrcoef(table["f_double"], table["observed_fitness"])[0, 1])
    print(f"정합 검사 corr {agreement:.4f} (1.0000 이어야 한다)")
    if agreement < 0.999:
        raise SystemExit("정합이 깨졌습니다 — 키 매핑을 고치기 전에는 동결하지 않습니다.")
    table["resid"] = table["f_double"] - table["predicted_fitness"]

    pdb = ROOT / "data" / "pdb"
    free = atoms_by_residue(pdb / "2gb1.pdb", {"A", " "})
    rsasa = ca_bfactor(pdb / "2gb1_RSASA.pdb", {"A", " "})
    depth = ca_bfactor(pdb / "2gb1_residue_depth.pdb", {"A", " "})
    ca_atom = ca_coordinates(pdb / "2gb1.pdb", {"A", " "})
    gb1c = atoms_by_residue(pdb / "1fcc.pdb", {"C"})
    fc = np.vstack(list(atoms_by_residue(pdb / "1fcc.pdb", {"A", "B"}).values()))

    pairs = table[["pos_a", "pos_b"]].drop_duplicates()
    d_min, d_ca, d_nn = {}, {}, {}
    for i, j in pairs.itertuples(index=False):
        a, b = free.get(i + OFFSET), free.get(j + OFFSET)
        if a is None or b is None:
            d_min[(i, j)] = d_ca[(i, j)] = d_nn[(i, j)] = np.nan
            continue
        d_min[(i, j)] = float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)))
        # a[0]·b[0] 는 파일 순서상 첫 중원자, 즉 **N** 이다 (CA 가 아니다).
        # 2026-11-18 수정: 진짜 Cα 를 쓴다. 이전 값은 d_nn 으로 남긴다.
        d_nn[(i, j)] = float(np.linalg.norm(a[0] - b[0]))
        ca_i, ca_j = ca_atom.get(i + OFFSET), ca_atom.get(j + OFFSET)
        d_ca[(i, j)] = (float(np.linalg.norm(ca_i - ca_j))
                        if ca_i is not None and ca_j is not None else np.nan)
    interface = {}
    for position in sorted(set(table["pos_a"]) | set(table["pos_b"])):
        atoms = gb1c.get(position + OFFSET)
        interface[position] = (
            np.nan if atoms is None
            else float(np.min(np.linalg.norm(atoms[:, None, :] - fc[None, :, :], axis=-1)))
        )

    keys = list(zip(table["pos_a"], table["pos_b"], strict=True))
    table["d_ca"] = [d_ca[k] for k in keys]
    table["d_min"] = [d_min[k] for k in keys]
    table["d_nn"] = [d_nn[k] for k in keys]
    table["separation"] = (table["pos_b"] - table["pos_a"]).abs()

    foldx: dict[tuple[int, str], float] = {}
    pattern = re.compile(r"^([A-Z]{3})([A-Za-z])(\d+)([A-Z])\s+(-?[\d.eE+]+)$")
    for line in (ROOT / "data" / "extra" / "gb1_foldx.txt").read_text().splitlines():
        match = pattern.match(line.strip())
        if match:
            foldx[(int(match.group(3)), match.group(4))] = float(match.group(5))
    eve = pd.read_csv(ROOT / "data" / "extra" / "gb1_eve.csv", low_memory=False)
    eve = eve.dropna(subset=["pos"])
    eve_score = {
        (int(row.pos), str(row.subs)): float(row.prediction_epistatic)
        for row in eve.itertuples()
        if np.isfinite(row.prediction_epistatic)
    }
    msa = pd.read_csv(ROOT / "data" / "extra" / "gb1_msa_frequencies.csv")
    conservation = dict(zip(msa["i"], msa["conservation"], strict=True))
    frequency = {
        (int(row.i), aa): float(getattr(row, aa))
        for row in msa.itertuples()
        for aa in AMINO
        if hasattr(row, aa)
    }

    for side in ("a", "b"):
        position = table[f"pos_{side}"]
        mutant = table[f"aa_{side}"]
        table[f"wt_{side}"] = position.map(lambda p: wt[p])
        table[f"rsasa_{side}"] = position.map(lambda p: rsasa.get(p + OFFSET, np.nan))
        table[f"depth_{side}"] = position.map(lambda p: depth.get(p + OFFSET, np.nan))
        table[f"iface_{side}"] = position.map(lambda p: interface.get(p, np.nan))
        table[f"foldx_{side}"] = [
            foldx.get((p + OFFSET, m), np.nan) for p, m in zip(position, mutant, strict=True)
        ]
        table[f"eve_{side}"] = [
            eve_score.get((p + EVE_OFFSET, m), np.nan)
            for p, m in zip(position, mutant, strict=True)
        ]
        table[f"cons_{side}"] = position.map(
            lambda p: conservation.get(p + MSA_OFFSET, np.nan)
        )
        table[f"freqmut_{side}"] = [
            frequency.get((p + MSA_OFFSET, m), np.nan)
            for p, m in zip(position, mutant, strict=True)
        ]
        table[f"freqwt_{side}"] = [
            frequency.get((p + MSA_OFFSET, w), np.nan)
            for p, w in zip(position, table[f"wt_{side}"], strict=True)
        ]
        for index, label in enumerate(("hydro", "volume", "charge")):
            table[f"d{label}_{side}"] = [
                PROPERTIES[m][index] - PROPERTIES[w][index] if w in PROPERTIES else np.nan
                for m, w in zip(mutant, table[f"wt_{side}"], strict=True)
            ]

    table["pos_pair"] = table["pos_a"].astype(str) + "_" + table["pos_b"].astype(str)
    table = table.sort_values([*KEY]).reset_index(drop=True)
    table["fold"] = -1
    for fold, (_, test_idx) in enumerate(
        GroupKFold(n_splits=5).split(table, groups=table["pos_pair"]), start=1
    ):
        table.loc[test_idx, "fold"] = fold
    if (table["fold"] < 0).any():
        raise SystemExit("fold 가 배정되지 않은 행이 있습니다.")
    counts = table.groupby("fold").agg(
        쌍=("resid", "size"), 위치쌍=("pos_pair", "nunique")
    )
    print(counts.to_string())
    overlap = 0
    for fold in range(1, 6):
        train = set(table.loc[table["fold"] != fold, "pos_pair"])
        test = set(table.loc[table["fold"] == fold, "pos_pair"])
        overlap += len(train & test)
    print(f"fold 간 위치쌍 교집합 {overlap}개 (0 이어야 한다)")
    if overlap:
        raise SystemExit("분할이 위치쌍을 가르지 못했습니다.")

    path = OUT / "gb1_binding_frozen.parquet"
    table.to_parquet(path, index=False)
    print(f"\n동결: {path}  ({len(table):,}행 × {table.shape[1]}열)")
    print(f"목표 resid: 평균 {table['resid'].mean():+.4f}, sd {table['resid'].std():.4f}")
    print(f"var_pair 중위 {table['var_pair'].median():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
