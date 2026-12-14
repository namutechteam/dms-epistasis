"""기준선을 최대로 올린다 — 모델을 만들기 **전에**.

7차(`CEILING_07.md`)에서 구조+아미노산 XGBoost 가 pair 분할에서 R² 0.0734 였다.
그건 Cα 거리·서열 간격·RSASA·돌연변이 아미노산 one-hot 만 쓴 값이고, 넣을 수 있는
정보가 더 있다. EpiSAR-X 에서 전체 지표로 뽑은 강자(B2)와 비교하다가 cliff 의
진짜 강자(B1)를 늦게 안 실수를 여기서 미리 막는다.

추가하는 정보 (전부 공개 자료 또는 관측값):

- **야생형 아미노산** — 7차에서 빠져 있었다. 무엇을 무엇으로 바꿨는지가 ε 를 정한다.
- **최소 중원자 거리** (2gb1) — Cα 거리보다 접촉을 잘 나타낸다
- **잔기 깊이** (`2gb1_residue_depth.pdb` 의 B-factor)
- **계면까지 거리** (1fcc 의 GB1 사슬 C 에서 IgG Fc 사슬 A/B 까지 최소 거리)
  — 표현형이 **binding** 이므로 자유 도메인 구조만으로는 부족하다
- **아미노산 물성 변화** (소수성·부피·전하의 WT→mut 차이)
- **관측된 단일 돌연변이 효과** f_A, f_B — 시나리오 A 에서 주어지는 값이다
- **MoCHI 잠재 형질** (`additive_trait_folding`, `additive_trait_binding`)
  — 발표된 모델이 내놓은 ΔΔG 다. 쓸 수 있으면 기준선은 써야 한다
- **자리 수준 목표 인코딩** (train 에서만) — pair 분할에서 그 자리는 train 의 다른
  쌍에 나오므로 합법이다

분할은 7차와 같다: 위치쌍 단위 5겹 `GroupKFold`.

실행: python scripts/strong_baseline.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
KEY = ["pos_a", "aa_a", "pos_b", "aa_b"]
RESIDUAL_CEILING = 0.822
PREVIOUS_BASELINE = 0.0734
OFFSET = 2
AMINO = "ACDEFGHIKLMNPQRSTVWY"
THREE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
#: Kyte–Doolittle 소수성, 잔기 부피(Å³), 형식 전하
PROPERTIES = {
    "A": (1.8, 88.6, 0), "C": (2.5, 108.5, 0), "D": (-3.5, 111.1, -1),
    "E": (-3.5, 138.4, -1), "F": (2.8, 189.9, 0), "G": (-0.4, 60.1, 0),
    "H": (-3.2, 153.2, 0), "I": (4.5, 166.7, 0), "K": (-3.9, 168.6, 1),
    "L": (3.8, 166.7, 0), "M": (1.9, 162.9, 0), "N": (-3.5, 114.1, 0),
    "P": (-1.6, 112.7, 0), "Q": (-3.5, 143.8, 0), "R": (-4.5, 173.4, 1),
    "S": (-0.8, 89.0, 0), "T": (-0.7, 116.1, 0), "V": (4.2, 140.0, 0),
    "W": (-0.9, 227.8, 0), "Y": (-1.3, 193.6, 0),
}


def atoms_by_residue(path: Path, chains: set[str]) -> dict[int, np.ndarray]:
    """사슬 필터를 걸어 잔기별 중원자 좌표. NMR 다중 모형은 첫 모형만."""
    out: dict[int, list[list[float]]] = {}
    seen_model = False
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            seen_model = True
            continue
        if seen_model or not line.startswith("ATOM"):
            continue
        if line[21] not in chains or line[76:78].strip() == "H":
            continue
        out.setdefault(int(line[22:26]), []).append(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        )
    return {k: np.asarray(v) for k, v in out.items()}


def ca_bfactor(path: Path, chains: set[str]) -> dict[int, float]:
    values: dict[int, float] = {}
    for line in path.read_text().splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() != "CA":
            continue
        if line[21] not in chains:
            continue
        number = int(line[22:26])
        if number not in values:
            values[number] = float(line[60:66])
    return values


def wt_and_residual() -> tuple[str, pd.DataFrame]:
    frame = pyreadr.read_r(str(ROOT / "data" / "fitness" / "GB1__Binding.RData"))[
        "all_variants"
    ]
    frame = frame[~frame["STOP"].eq(True) & ~frame["indel"].eq(True)]
    wt = str(frame[frame["WT"].eq(True)].iloc[0]["aa_seq"])
    f_wt = float(frame[frame["WT"].eq(True)].iloc[0]["fitness"])
    f_wt = 0.0 if not np.isfinite(f_wt) else f_wt

    usable = frame[frame["fitness"].notna()]
    muts = [
        tuple((i, a) for i, (a, w) in enumerate(zip(s, wt, strict=True)) if a != w)
        for s in usable["aa_seq"].to_numpy()
    ]
    usable = usable.assign(muts=muts, n_mut=[len(m) for m in muts])
    singles = {
        row.muts[0]: float(row.fitness)
        for row in usable[usable["n_mut"] == 1].itertuples()
    }
    rows = []
    for row in usable[usable["n_mut"] == 2].itertuples():
        a, b = row.muts
        if a in singles and b in singles:
            rows.append(
                (a[0], a[1], b[0], b[1], float(row.fitness),
                 singles[a], singles[b], singles[a] + singles[b] - f_wt)
            )
    table = pd.DataFrame(
        rows, columns=[*KEY, "f_double", "f_a", "f_b", "f_additive"]
    )

    mochi = pd.read_csv(
        ROOT / "data" / "mochi_fits" / "GB1_predicted_fitness.txt", sep="\t"
    )
    mochi = mochi[mochi["seq"].str.replace("0", "", regex=False).str.len() == 2].copy()
    keys = [tuple((i, c) for i, c in enumerate(s) if c != "0") for s in mochi["seq"]]
    mochi["pos_a"] = [k[0][0] for k in keys]
    mochi["aa_a"] = [k[0][1] for k in keys]
    mochi["pos_b"] = [k[1][0] for k in keys]
    mochi["aa_b"] = [k[1][1] for k in keys]
    merged = table.merge(
        mochi[[*KEY, "predicted_fitness", "additive_trait_folding",
               "additive_trait_binding"]],
        on=KEY, how="inner",
    )
    merged["resid"] = merged["f_double"] - merged["predicted_fitness"]
    return wt, merged


def main() -> int:
    wt, frame = wt_and_residual()
    pdb = ROOT / "data" / "pdb"
    free_atoms = atoms_by_residue(pdb / "2gb1.pdb", {"A", " "})
    rsasa = ca_bfactor(pdb / "2gb1_RSASA.pdb", {"A", " "})
    depth = ca_bfactor(pdb / "2gb1_residue_depth.pdb", {"A", " "})
    gb1_in_complex = atoms_by_residue(pdb / "1fcc.pdb", {"C"})
    fc_atoms = atoms_by_residue(pdb / "1fcc.pdb", {"A", "B"})
    fc_stack = np.vstack(list(fc_atoms.values()))
    print(f"잔차 {len(frame):,}쌍 | 2gb1 잔기 {len(free_atoms)} | RSASA {len(rsasa)}"
          f" | depth {len(depth)} | 1fcc GB1 {len(gb1_in_complex)} | Fc 원자 {len(fc_stack):,}")

    def min_distance(i: int, j: int) -> float:
        a, b = free_atoms.get(i + OFFSET), free_atoms.get(j + OFFSET)
        if a is None or b is None:
            return np.nan
        return float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)))

    def ca(i: int) -> np.ndarray | None:
        atoms = free_atoms.get(i + OFFSET)
        return None if atoms is None else atoms[0]

    def interface(i: int) -> float:
        atoms = gb1_in_complex.get(i + OFFSET)
        if atoms is None:
            return np.nan
        return float(
            np.min(np.linalg.norm(atoms[:, None, :] - fc_stack[None, :, :], axis=-1))
        )

    positions = sorted(set(frame["pos_a"]) | set(frame["pos_b"]))
    iface = {p: interface(p) for p in positions}
    pairs = frame[["pos_a", "pos_b"]].drop_duplicates()
    dmin = {
        (i, j): min_distance(i, j) for i, j in pairs.itertuples(index=False)
    }
    dca = {}
    for i, j in pairs.itertuples(index=False):
        a, b = ca(i), ca(j)
        dca[(i, j)] = np.nan if a is None or b is None else float(np.linalg.norm(a - b))

    pair_keys = list(zip(frame["pos_a"], frame["pos_b"], strict=True))
    frame["d_ca"] = [dca[k] for k in pair_keys]
    frame["d_min"] = [dmin[k] for k in pair_keys]
    frame["separation"] = (frame["pos_b"] - frame["pos_a"]).abs()
    for side in ("a", "b"):
        pos = frame[f"pos_{side}"]
        frame[f"rsasa_{side}"] = pos.map(lambda p: rsasa.get(p + OFFSET, np.nan))
        frame[f"depth_{side}"] = pos.map(lambda p: depth.get(p + OFFSET, np.nan))
        frame[f"iface_{side}"] = pos.map(lambda p: iface.get(p, np.nan))
        frame[f"wt_{side}"] = pos.map(lambda p: wt[p])
        mut = frame[f"aa_{side}"]
        for k, label in enumerate(("hydro", "volume", "charge")):
            frame[f"d{label}_{side}"] = [
                PROPERTIES[m][k] - PROPERTIES[w][k] if w in PROPERTIES else np.nan
                for m, w in zip(mut, frame[f"wt_{side}"], strict=True)
            ]

    def onehot(column: str, prefix: str) -> pd.DataFrame:
        return pd.DataFrame(
            {f"{prefix}_{c}": (frame[column] == c).astype(np.int8) for c in AMINO},
            index=frame.index,
        )

    structure_old = frame[["d_ca", "separation", "rsasa_a", "rsasa_b"]]
    structure_new = frame[
        ["d_ca", "d_min", "separation", "rsasa_a", "rsasa_b",
         "depth_a", "depth_b", "iface_a", "iface_b"]
    ]
    properties = frame[
        [f"d{p}_{s}" for p in ("hydro", "volume", "charge") for s in ("a", "b")]
    ]
    mut_oh = pd.concat([onehot("aa_a", "ma"), onehot("aa_b", "mb")], axis=1)
    wt_oh = pd.concat([onehot("wt_a", "wa"), onehot("wt_b", "wb")], axis=1)
    singles = frame[["f_a", "f_b"]]
    mochi_traits = frame[["additive_trait_folding", "additive_trait_binding"]]

    sets = {
        "7차 기준선 (구조+돌연변이)": [structure_old, mut_oh],
        "+ 야생형 아미노산": [structure_old, mut_oh, wt_oh],
        "+ 구조 확장 (중원자·깊이·계면)": [structure_new, mut_oh, wt_oh],
        "+ 아미노산 물성": [structure_new, mut_oh, wt_oh, properties],
        "+ 관측 단일효과 f_A·f_B": [structure_new, mut_oh, wt_oh, properties, singles],
        "+ MoCHI 잠재형질 (최대)": [
            structure_new, mut_oh, wt_oh, properties, singles, mochi_traits
        ],
    }

    target = frame["resid"].to_numpy()
    groups = (frame["pos_a"].astype(str) + "_" + frame["pos_b"].astype(str)).to_numpy()
    print(f"\n{'특성 집합':<34}{'R²':>10}{'±':>9}{'상한의':>9}{'7차 대비':>10}")
    best = 0.0
    for name, parts in sets.items():
        matrix = pd.concat(parts, axis=1).reset_index(drop=True)
        scores = []
        for train_idx, test_idx in GroupKFold(n_splits=5).split(matrix, groups=groups):
            model = XGBRegressor(
                n_estimators=400, max_depth=7, learning_rate=0.08,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                n_jobs=4, random_state=0, verbosity=0,
            )
            model.fit(matrix.iloc[train_idx], target[train_idx])
            truth = target[test_idx]
            pred = model.predict(matrix.iloc[test_idx])
            var = float(np.mean((truth - truth.mean()) ** 2))
            scores.append(1.0 - float(np.mean((truth - pred) ** 2)) / var)
        mean, sd = float(np.mean(scores)), float(np.std(scores))
        best = max(best, mean)
        print(f"{name:<34}{mean:>+10.4f}{sd:>9.4f}"
              f"{mean / RESIDUAL_CEILING * 100:>8.1f}%{mean / PREVIOUS_BASELINE:>9.2f}배")

    print(f"\n최대 기준선 R² {best:.4f} — 상한 {RESIDUAL_CEILING:.3f} 의 "
          f"{best / RESIDUAL_CEILING * 100:.1f}%")
    print("사전 등록 목표는 이 값을 기준으로 다시 적어야 한다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
