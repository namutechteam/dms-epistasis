"""B2 — 부 목표: 같은 파이프라인을 GRB2-SH3 두 표현형으로 옮긴다.

`REGISTRY.md` 부 목표. `B1_BOOTSTRAP.md` 가 GB1 Binding 에서 "발표 모형(MoCHI)
대비 ε 설명 +0.066, CI 가 0 을 배제"를 확정했다. 남은 질문은 그것이 **한 계의
성질인가**다. GRB2-SH3 는 잔차 신뢰도가 0.637(Abundance) / 0.474(Binding) 로
GB1(0.822)보다 낮으니 달성 가능한 상한 자체가 낮다 — 그 차이를 감안해 읽는다.
PSD95-PDZ3 는 0.383/0.302 이므로 `CEILING_10.md` 의 결정대로 목표에서 뺐다.

**특성 동등성을 지킨다.** GB1 과 같은 자료 계열을 모두 쓴다:
구조(2vwf: Cα·최소 중원자 거리, 서열 간격, RSASA, 잔기 깊이, 리간드 계면 거리)
+ 야생형·돌연변이 아미노산 one-hot + 물성 변화 + 관측 단일효과 f_A·f_B
+ MoCHI 잠재형질 + FoldX + EVE + MSA 보존도·빈도.

**offset 은 계마다 다르다.** GB1 은 PDB 가 +2, MSA/EVE 가 +228 이었다. GRB2 는
모른다. 틀리면 구조 특성 전체가 조용히 어긋나므로 **야생형 아미노산 일치율로
자동 탐지하고 0.9 미만이면 중단한다**. 추정하지 않는다.

평가·판정은 GB1 과 같다: 위치쌍 단위 5겹 GroupKFold, XGBoost 같은 설정,
MoCHI 단독 대 MoCHI + 잔차 모형, 위치쌍 paired cluster bootstrap.

실행: python scripts/transfer_grb2.py [--draws 2000]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_judgment import aggregate, judge  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "data" / "doubledeepms_raw" / "Data.zip"
KEY = ["pos_a", "aa_a", "pos_b", "aa_b"]
AMINO = "ACDEFGHIKLMNPQRSTVWY"
THREE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F", "GLY": "G",
    "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L", "MET": "M", "ASN": "N",
    "PRO": "P", "GLN": "Q", "ARG": "R", "SER": "S", "THR": "T", "VAL": "V",
    "TRP": "W", "TYR": "Y",
}
#: `aa_properties.txt` 대신 8차에서 쓴 세 값만 쓴다 (같은 출처).
PROPERTIES = {
    "hydro": {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
              "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
              "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
              "Y": -1.3, "V": 4.2},
    "volume": {"A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
               "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
               "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
               "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0},
    "charge": {a: 0.0 for a in AMINO} | {"D": -1.0, "E": -1.0, "K": 1.0,
                                         "R": 1.0, "H": 0.5},
}
PHENOTYPES = [("Abundance", "dataset_folding"), ("Binding", "dataset_binding")]


# ---------------------------------------------------------------- 구조

def atoms_by_residue(text: str, chain: str) -> dict[int, np.ndarray]:
    out: dict[int, list[list[float]]] = {}
    for line in text.splitlines():
        if not line.startswith("ATOM") or line[21] != chain:
            continue
        element = line[76:78].strip() or line[12:16].strip()[:1]
        if element == "H":
            continue
        number = int(line[22:26])
        out.setdefault(number, []).append(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return {k: np.asarray(v) for k, v in out.items()}


def ca_values(text: str, chain: str) -> tuple[dict[int, str], dict[int, np.ndarray],
                                              dict[int, float]]:
    residues, coords, bfactor = {}, {}, {}
    for line in text.splitlines():
        if not line.startswith("ATOM") or line[21] != chain:
            continue
        if line[12:16].strip() != "CA":
            continue
        number = int(line[22:26])
        residues[number] = THREE.get(line[17:20].strip(), "X")
        coords[number] = np.array(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])])
        bfactor[number] = float(line[60:66])
    return residues, coords, bfactor


def detect_offset(wt: str, reference: dict[int, str], label: str,
                  span: range = range(-300, 301)) -> int:
    """야생형 아미노산 일치율이 최대인 offset. 0.9 미만이면 중단한다."""
    best, best_rate, best_hits, best_cover = None, -1.0, 0, 0
    for offset in span:
        hits = cover = 0
        for index, amino in enumerate(wt):
            key = index + offset
            if key in reference:
                cover += 1
                hits += reference[key] == amino
        if cover < 20:
            continue
        rate = hits / cover
        if rate > best_rate:
            best, best_rate, best_hits, best_cover = offset, rate, hits, cover
    if best is None or best_rate < 0.9:
        raise RuntimeError(
            f"{label}: offset 을 찾지 못했습니다 (최선 {best} 일치율 "
            f"{best_rate:.3f}). 추정하지 않고 중단합니다")
    print(f"    {label:<18} offset {best:+d}  야생형 일치 "
          f"{best_hits}/{best_cover} ({best_rate:.3f})")
    return best


# ---------------------------------------------------------------- 자료

def epsilon(frame: pd.DataFrame, wt: str, column: str) -> pd.DataFrame:
    value = float(frame[frame["WT"].eq(True)].iloc[0][column])
    f_wt = 0.0 if not np.isfinite(value) else value
    usable = frame[frame[column].notna()]
    muts = [
        tuple((i, a) for i, (a, w) in enumerate(zip(s, wt, strict=True)) if a != w)
        for s in usable["aa_seq"].to_numpy()
    ]
    usable = usable.assign(muts=muts, n_mut=[len(m) for m in muts])
    singles, sigma = {}, {}
    for row in usable[usable["n_mut"] == 1].itertuples():
        singles[row.muts[0]] = float(getattr(row, column))
        sigma[row.muts[0]] = float(row.sigma) if hasattr(row, "sigma") else np.nan
    rows = []
    for row in usable[usable["n_mut"] == 2].itertuples():
        a, b = row.muts
        if a in singles and b in singles:
            rows.append((a[0], a[1], b[0], b[1], float(getattr(row, column)),
                         singles[a] + singles[b] - f_wt,
                         singles[a], singles[b],
                         sigma.get(a, np.nan), sigma.get(b, np.nan),
                         float(row.sigma) if hasattr(row, "sigma") else np.nan))
    table = pd.DataFrame(rows, columns=[*KEY, "f_double", "f_additive",
                                        "f_a", "f_b", "sigma_a", "sigma_b",
                                        "sigma_double"])
    return table.assign(eps_hat=table["f_double"] - table["f_additive"])


def load_mochi(flag: str) -> pd.DataFrame:
    base = ("Data/mochi/GRB2-SH3/mochi__fit_tmodel_3state_sparse_dimsum128/")
    with zipfile.ZipFile(ARCHIVE) as archive:
        predicted = pd.read_csv(archive.open(base + "predicted_fitness_0.txt"),
                                sep="\t")
        data = pd.read_csv(archive.open(base + "model_data.txt"), sep="\t")
    if len(predicted) != len(data):
        raise RuntimeError("predicted 와 model_data 행 수가 다릅니다")
    predicted = predicted.reset_index(drop=True)
    mask = data.reset_index(drop=True)[flag]
    predicted = predicted[(mask.eq(1) | mask.eq(True)).to_numpy()]
    predicted = predicted[
        predicted["seq"].str.replace("0", "", regex=False).str.len() == 2].copy()
    keys = [tuple((i, c) for i, c in enumerate(s) if c != "0")
            for s in predicted["seq"]]
    predicted["pos_a"] = [k[0][0] for k in keys]
    predicted["aa_a"] = [k[0][1] for k in keys]
    predicted["pos_b"] = [k[1][0] for k in keys]
    predicted["aa_b"] = [k[1][1] for k in keys]
    return predicted.groupby(KEY).first()


def read_archive(name: str) -> str:
    with zipfile.ZipFile(ARCHIVE) as archive:
        return archive.read(name).decode("utf8", "replace")


def foldx_table() -> tuple[dict[tuple[int, str], float], dict[int, str]]:
    text = read_archive(
        "Data/foldx/GRB2-SH3/"
        "PS_2vwf_nowater_noligand_restrict_scanning_output.txt")
    pattern = re.compile(r"^([A-Z]{3})([A-Za-z])(\d+)([A-Z])\s+(-?[\d.eE+]+)$")
    values: dict[tuple[int, str], float] = {}
    wild: dict[int, str] = {}
    for line in text.splitlines():
        match = pattern.match(line.strip())
        if match:
            three, _, position, mutant, value = match.groups()
            values[(int(position), mutant)] = float(value)
            if three in THREE:
                wild[int(position)] = THREE[three]
    return values, wild


# ---------------------------------------------------------------- 특성

def build_features(pairs: pd.DataFrame, wt: str) -> pd.DataFrame:
    print("  offset 탐지 (야생형 아미노산 일치율):")
    structure = read_archive("Data/pdb/2vwf.pdb")
    residues, coords, _ = ca_values(structure, "A")
    pdb_offset = detect_offset(wt, residues, "2vwf chain A", range(-20, 21))

    rsasa = ca_values(read_archive("Data/pdb/2vwf_RSASA.pdb"), "A")[2]
    depth = ca_values(read_archive("Data/pdb/2vwf_residue_depth.pdb"), "A")[2]
    heavy = atoms_by_residue(structure, "A")
    ligand = np.vstack(list(atoms_by_residue(structure, "B").values()))

    foldx, foldx_wild = foldx_table()
    foldx_offset = detect_offset(wt, foldx_wild, "FoldX 2vwf", range(-20, 21))

    eve = pd.read_csv(
        ROOT / "data" / "extra" / "grb2_eve.csv", low_memory=False
    ) if (ROOT / "data" / "extra" / "grb2_eve.csv").exists() else pd.read_csv(
        zipfile.ZipFile(ARCHIVE).open(
            "Data/EVE/GRB2-SH3/"
            "GRB2_HUMAN_149-217_11-26-2021_b02_single_mutant_matrix.csv"),
        low_memory=False)
    eve = eve.dropna(subset=["pos", "wt", "subs"])
    eve_wild = {int(p): str(w) for p, w in zip(eve["pos"], eve["wt"], strict=True)}
    eve_offset = detect_offset(wt, eve_wild, "EVE", range(-300, 301))
    eve_value = {
        (int(row.pos), str(row.subs)): float(row.prediction_epistatic)
        for row in eve.itertuples() if np.isfinite(row.prediction_epistatic)
    }

    msa = pd.read_csv(zipfile.ZipFile(ARCHIVE).open(
        "Data/MSA/GRB2-SH3/frequencies.csv"))
    msa_wild = {int(i): str(a) for i, a in zip(msa["i"], msa["A_i"], strict=True)}
    msa_offset = detect_offset(wt, msa_wild, "MSA", range(-300, 301))
    msa = msa.set_index("i")

    def site(frame: pd.DataFrame, side: str) -> dict[str, np.ndarray]:
        position = frame[f"pos_{side}"].to_numpy()
        mutant = frame[f"aa_{side}"].to_numpy()
        wild = np.array([wt[p] for p in position])
        pdb = position + pdb_offset
        out = {
            f"wt_{side}": wild,
            f"rsasa_{side}": np.array([rsasa.get(p, np.nan) for p in pdb]),
            f"depth_{side}": np.array([depth.get(p, np.nan) for p in pdb]),
            f"iface_{side}": np.array([
                float(np.min(np.linalg.norm(
                    heavy[p][:, None, :] - ligand[None, :, :], axis=-1)))
                if p in heavy else np.nan for p in pdb]),
            f"foldx_{side}": np.array([
                foldx.get((p + foldx_offset, m), np.nan)
                for p, m in zip(position, mutant, strict=True)]),
            f"eve_{side}": np.array([
                eve_value.get((p + eve_offset, m), np.nan)
                for p, m in zip(position, mutant, strict=True)]),
        }
        rows = position + msa_offset
        out[f"cons_{side}"] = np.array([
            float(msa.loc[r, "conservation"]) if r in msa.index else np.nan
            for r in rows])
        out[f"freqmut_{side}"] = np.array([
            float(msa.loc[r, m]) if r in msa.index and m in msa.columns else np.nan
            for r, m in zip(rows, mutant, strict=True)])
        out[f"freqwt_{side}"] = np.array([
            float(msa.loc[r, w]) if r in msa.index and w in msa.columns else np.nan
            for r, w in zip(rows, wild, strict=True)])
        for name, scale in PROPERTIES.items():
            out[f"d{name}_{side}"] = np.array([
                scale.get(m, np.nan) - scale.get(w, np.nan)
                for m, w in zip(mutant, wild, strict=True)])
        return out

    frame = pairs.copy()
    for side in ("a", "b"):
        for name, values in site(frame, side).items():
            frame[name] = values

    pos_a = frame["pos_a"].to_numpy() + pdb_offset
    pos_b = frame["pos_b"].to_numpy() + pdb_offset
    frame["separation"] = np.abs(frame["pos_a"] - frame["pos_b"])
    frame["d_ca"] = [
        float(np.linalg.norm(coords[a] - coords[b]))
        if a in coords and b in coords else np.nan
        for a, b in zip(pos_a, pos_b, strict=True)]
    frame["d_min"] = [
        float(np.min(np.linalg.norm(
            heavy[a][:, None, :] - heavy[b][None, :, :], axis=-1)))
        if a in heavy and b in heavy else np.nan
        for a, b in zip(pos_a, pos_b, strict=True)]
    return frame


def design(table: pd.DataFrame) -> pd.DataFrame:
    def onehot(column: str, prefix: str) -> pd.DataFrame:
        return pd.DataFrame(
            {f"{prefix}_{c}": (table[column] == c).astype(np.int8) for c in AMINO},
            index=table.index)

    blocks = [
        table[["d_ca", "d_min", "separation", "rsasa_a", "rsasa_b", "depth_a",
               "depth_b", "iface_a", "iface_b"]],
        onehot("aa_a", "ma"), onehot("aa_b", "mb"),
        onehot("wt_a", "wa"), onehot("wt_b", "wb"),
        table[[f"d{p}_{s}" for p in ("hydro", "volume", "charge")
               for s in ("a", "b")]],
        table[["f_a", "f_b"]],
        table[["additive_trait_folding", "additive_trait_binding"]],
        table[["foldx_a", "foldx_b"]].assign(
            foldx_sum=table["foldx_a"] + table["foldx_b"],
            foldx_max=table[["foldx_a", "foldx_b"]].max(axis=1)),
        table[["eve_a", "eve_b"]].assign(
            eve_sum=table["eve_a"] + table["eve_b"],
            eve_min=table[["eve_a", "eve_b"]].min(axis=1)),
        table[["cons_a", "cons_b", "freqmut_a", "freqmut_b",
               "freqwt_a", "freqwt_b"]],
    ]
    return pd.concat(blocks, axis=1).reset_index(drop=True)


# ---------------------------------------------------------------- 실행

def r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    variance = float(np.mean((truth - truth.mean()) ** 2))
    return 1.0 - float(np.mean((truth - prediction) ** 2)) / variance


def run(phenotype: str, flag: str, draws: int) -> dict:
    print(f"\n{'=' * 64}\n=== GRB2-SH3 / {phenotype}\n{'=' * 64}")
    frame = pyreadr.read_r(
        str(ROOT / "data" / "fitness" / f"GRB2-SH3__{phenotype}.RData")
    )["all_variants"]
    frame = frame[~frame["STOP"].eq(True) & ~frame["indel"].eq(True)]
    # 야생형 서열은 끝에 종결자 '*' 가 붙어 있다. `aa_seq` 와 자리를 맞춰야
    # 하므로 그대로 쓰고, 그 자리가 쌍에 들어오지 않는지는 아래에서 단언한다.
    wt = str(frame[frame["WT"].eq(True)].iloc[0]["aa_seq"])

    pairs = epsilon(frame, wt, "fitness").set_index(KEY)
    mochi = load_mochi(flag)
    joined = pairs.join(
        mochi[["observed_fitness", "predicted_fitness", "additive_trait_folding",
               "additive_trait_binding", "training_set"]], how="inner"
    ).dropna(subset=["observed_fitness"]).reset_index()

    agreement = float(np.corrcoef(joined["f_double"], joined["observed_fitness"])[0, 1])
    print(f"  맞춰진 쌍 {len(joined):,}개, 정합 corr {agreement:.4f}")
    if agreement <= 0.99:
        raise RuntimeError(f"정합 {agreement:.4f} — 0.99 이하면 쓰지 않습니다")

    joined["resid"] = joined["observed_fitness"] - joined["predicted_fitness"]
    joined["pos_pair"] = (joined["pos_a"].astype(str) + "_"
                          + joined["pos_b"].astype(str))
    touched = set(joined["pos_a"]) | set(joined["pos_b"])
    bad = {p for p in touched if wt[p] not in AMINO}
    assert not bad, f"아미노산이 아닌 야생형 자리가 쌍에 들어왔습니다: {bad}"
    table = build_features(joined, wt)

    matrix = design(table)
    target = table["resid"].to_numpy()
    cluster = table["pos_pair"].to_numpy()
    print(f"  특성 {matrix.shape[1]}개, 위치쌍 {len(np.unique(cluster)):,}개")

    prediction = np.full(len(table), np.nan)
    splitter = GroupKFold(n_splits=5)
    scores = []
    for index, (train, test) in enumerate(
            splitter.split(matrix, target, groups=cluster), start=1):
        model = XGBRegressor(
            n_estimators=400, max_depth=7, learning_rate=0.08, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, n_jobs=4, random_state=0,
            verbosity=0)
        model.fit(matrix.iloc[train], target[train])
        prediction[test] = model.predict(matrix.iloc[test])
        scores.append(r2(target[test], prediction[test]))
        print(f"    fold {index}: 잔차 R² {scores[-1]:+.4f} "
              f"(test {len(test):,}쌍)", flush=True)
    print(f"  잔차 R² {np.mean(scores):+.4f} ± {np.std(scores):.4f}")

    observed = table["observed_fitness"].to_numpy()
    mochi_pred = table["predicted_fitness"].to_numpy()
    additive = table["f_additive"].to_numpy()
    eps = table["eps_hat"].to_numpy()
    combined = mochi_pred + prediction

    out = {"phenotype": phenotype, "n_pairs": int(len(table)),
           "agreement": agreement, "resid_r2": float(np.mean(scores)),
           "resid_sd": float(np.std(scores)),
           "clusters": int(len(np.unique(cluster)))}

    held = ~(table["training_set"].to_numpy() == True)  # noqa: E712
    for scope, mask in (("전체", np.ones(len(table), dtype=bool)),
                        ("MoCHI held-out", held)):
        if mask.sum() < 500:
            continue
        block = aggregate(cluster[mask], eps[mask],
                          {"mochi": (mochi_pred - additive)[mask] - eps[mask],
                           "combined": (combined - additive)[mask] - eps[mask]})
        out[f"eps_{scope}"] = judge(
            f"GRB2 {phenotype} — ε 설명 ({scope}, {int(mask.sum()):,}쌍)",
            block, "mochi", "combined", draws)
        block = aggregate(cluster[mask], observed[mask],
                          {"mochi": mochi_pred[mask] - observed[mask],
                           "combined": combined[mask] - observed[mask]})
        out[f"fab_{scope}"] = judge(
            f"GRB2 {phenotype} — f_AB ({scope}, {int(mask.sum()):,}쌍)",
            block, "mochi", "combined", draws)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=2000)
    options = parser.parse_args()

    results = [run(name, flag, options.draws) for name, flag in PHENOTYPES]

    print(f"\n{'=' * 64}\n=== 요약 (GB1 Binding: 잔차 R² 0.3457, "
          f"ε +0.0659 [+0.0576, +0.0754])\n{'=' * 64}")
    for row in results:
        block = row.get("eps_MoCHI held-out") or row.get("eps_전체")
        print(f"  GRB2 / {row['phenotype']:<10} 쌍 {row['n_pairs']:>7,}  "
              f"잔차 R² {row['resid_r2']:+.4f}  "
              f"ε {block['before']:+.4f} → {block['after']:+.4f} "
              f"({block['difference']:+.4f}) "
              f"[{block['ci_low']:+.4f}, {block['ci_high']:+.4f}]  "
              f"{'배제' if block['ci_low'] > 0 else '미배제'}")

    out = ROOT / "data" / "model_runs" / "transfer_grb2.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
