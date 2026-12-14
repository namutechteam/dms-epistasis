"""Tsuboyama 2023 이중 돌연변이 표를 쌍 에피스타시스 분석용 표로 바꾼다.

원 자료는 압축 파일 안에서만 읽는다 (풀지 않는다). 두 묶음:

* `Data_tables_for_figs.zip` → `dG_for_double_mutants_Fig4.csv`
  열: `aa1, aa2, dG, recon_dG, thermo_dynamics, dboule_mut_name`
  - `dG` 측정 접힘 자유에너지 (kcal/mol), **[-1, 5] 로 절단**되어 있다
  - `recon_dG` 단일 효과를 더한 가산 참조. 쌍마다 **정확히 가산적**이다
    (확인: 모든 쌍에서 recon[i][j] - recon[i0][j] 가 j 에 무관, 편차 0.0)
  - `thermo_dynamics` = dG - recon_dG → **우리가 예측하려는 잔차**
  - `dboule_mut_name` = `<PDB>.pdb_<설계명>`

* `AlphaFold_model_PDBs.zip` → 도메인별 구조 (체인 A, 1 부터 번호)

위치는 설계명에서 읽는다:

* `dmutv5_4S:54T`          → 위치 4(WT S), 54(WT T)
* `hnet0_3x_|D46X|T51Z`    → 위치 46(WT D), 51(WT T)
* `hnet0` / `hnet1` / ...   → 위치가 없다 (235쌍, 버린다)

**490쌍 전부에서 두 WT 글자가 PDB 서열과 일치한다** — 위치 해석은 구조로 검증했다.

`aa1`/`aa2` 는 0~19 정수인데 아미노산 글자로 해독되지 않았다 (Fig 4 히트맵의
행·열 순서로 보인다). 분석에는 글자가 필요하지 않다 — 단일 효과는 `recon_dG`
분해로 정확히 얻고, 지표는 범주로만 쓴다.

출력: `data/tsuboyama/pairs.parquet` (쌍 단위), `cells.parquet` (변이체 단위)

실행: python scripts/tsuboyama_build.py
"""

from __future__ import annotations

import collections
import csv
import io
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "tsuboyama_raw"
OUT = ROOT / "data" / "tsuboyama"

#: dG 의 측정 한계. 여기 닿은 칸은 실제 값이 아니므로 버린다.
BOUNDS = (-1.0, 5.0)

DMUT = re.compile(r"^dmutv\d+_(\d+)([A-Z]):(\d+)([A-Z])$")
HNET = re.compile(r"^hnet\d+_\d+x_\|([A-Z])(\d+)[XZ]\|([A-Z])(\d+)[XZ]$")

THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
         "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
         "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
         "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def positions(design: str) -> tuple[int, str, int, str] | None:
    """설계명에서 (위치1, WT1, 위치2, WT2) 를 읽는다. 없으면 None."""
    match = DMUT.match(design)
    if match:
        return (int(match.group(1)), match.group(2),
                int(match.group(3)), match.group(4))
    match = HNET.match(design)
    if match:
        return (int(match.group(2)), match.group(1),
                int(match.group(4)), match.group(3))
    return None


def structures() -> dict[str, dict]:
    """도메인별로 잔기 번호 → {글자, 원자 좌표} 를 읽는다."""
    book = zipfile.ZipFile(RAW / "AlphaFold_model_PDBs.zip")
    out: dict[str, dict] = {}
    for name in book.namelist():
        if not name.startswith("AlphaFold_model_PDBs/"):
            continue
        if not name.endswith(".pdb") or "/._" in name:
            continue
        domain = name.split("/")[-1][: -len(".pdb")]
        residues: dict[int, dict] = {}
        for line in book.read(name).decode("utf-8", "replace").splitlines():
            if not line.startswith("ATOM"):
                continue
            atom = line[12:16].strip()
            number = int(line[22:26])
            point = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            slot = residues.setdefault(
                number, {"aa": THREE.get(line[17:20].strip(), "X"),
                         "atoms": {}, "heavy": []})
            slot["atoms"][atom] = point
            if not atom.startswith("H"):
                slot["heavy"].append(point)
        for number, slot in residues.items():
            slot["burial"] = burial(residues, number)
        out[domain] = residues
    return out


def burial(residues: dict[int, dict], number: int) -> int:
    """다른 잔기의 무거운 원자 중 이 잔기 CA 에서 10 A 안에 있는 개수.

    상대 용매 접근 면적 대신 쓰는 값이다. GB1 파이프라인에서 쓴 것과 같은
    정의이므로 두 자료의 특성이 같은 뜻을 갖는다.
    """
    centre = residues[number]["atoms"].get("CA")
    if centre is None:
        return 0
    return sum(1 for other, slot in residues.items() if other != number
               for point in slot["heavy"] if math.dist(centre, point) <= 10.0)


def gap(one: dict, two: dict) -> tuple[float, float, float]:
    """(CA-CA, N-N, 가장 가까운 무거운 원자) 거리."""
    def between(a, b):
        return math.dist(a, b) if a and b else float("nan")

    closest = min((math.dist(a, b) for a in one["heavy"] for b in two["heavy"]),
                  default=float("nan"))
    return (between(one["atoms"].get("CA"), two["atoms"].get("CA")),
            between(one["atoms"].get("N"), two["atoms"].get("N")),
            closest)


def singles(cells: dict[tuple[int, int], float]) -> tuple[dict, dict]:
    """가산 참조를 쌍마다 분해한다 — recon = c + u(aa1) + v(aa2).

    `recon_dG` 가 정확히 가산적임을 확인했으므로, 가장 칸이 많은 행·열을
    기준으로 삼으면 u, v 가 상수 하나를 빼고 결정된다.
    """
    rows = collections.defaultdict(dict)
    for (i, j), value in cells.items():
        rows[i][j] = value
    base = max(rows, key=lambda i: len(rows[i]))
    column = rows[base]                       # v(j) + (c + u(base))
    anchor = max(column, key=lambda j: sum(1 for i in rows if j in rows[i]))
    u = {i: rows[i][anchor] - rows[base][anchor]
         for i in rows if anchor in rows[i]}  # u(i) - u(base)
    v = {j: value - column[anchor] for j, value in column.items()}
    return u, v


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    book = zipfile.ZipFile(RAW / "Data_tables_for_figs.zip")
    text = book.read("Data_tables_for_figs/dG_for_double_mutants_Fig4.csv")
    table = list(csv.DictReader(io.StringIO(text.decode("utf-8"))))
    print(f"원 표 {len(table):,}행")

    grouped: dict[str, list[dict]] = collections.defaultdict(list)
    for row in table:
        grouped[row["dboule_mut_name"]].append(row)
    print(f"쌍 식별자 {len(grouped)}개")

    models = structures()
    print(f"구조 모델 {len(models)}개")

    cell_rows: list[dict] = []
    pair_rows: list[dict] = []
    dropped_design = dropped_struct = 0

    for pair_id, rows in sorted(grouped.items()):
        domain, _, design = pair_id.partition(".pdb_")
        read = positions(design)
        if read is None:
            dropped_design += 1
            continue
        first, wt1, second, wt2 = read
        residues = models.get(domain)
        if residues is None or first not in residues or second not in residues:
            dropped_struct += 1
            continue
        assert residues[first]["aa"] == wt1, (pair_id, first)
        assert residues[second]["aa"] == wt2, (pair_id, second)

        clean = [r for r in rows
                 if float(r["dG"]) not in BOUNDS
                 and float(r["recon_dG"]) not in BOUNDS]
        if len(clean) < 30:
            continue

        reference = {(int(r["aa1"]), int(r["aa2"])): float(r["recon_dG"])
                     for r in clean}
        u, v = singles(reference)

        d_ca, d_nn, d_min = gap(residues[first], residues[second])
        residuals = []
        for row in clean:
            i, j = int(row["aa1"]), int(row["aa2"])
            if i not in u or j not in v:
                continue
            residual = float(row["dG"]) - float(row["recon_dG"])
            residuals.append(residual)
            cell_rows.append({
                "pair_id": pair_id, "domain": domain,
                "pos1": first, "pos2": second, "aa1": i, "aa2": j,
                "dG": float(row["dG"]), "recon_dG": float(row["recon_dG"]),
                "resid": residual,
                "single1": u[i], "single2": v[j],
                "d_ca": d_ca, "d_nn": d_nn, "d_min": d_min,
                "sep": abs(second - first),
                "length": len(residues),
                "burial_lo": min(residues[first]["burial"],
                                 residues[second]["burial"]),
                "burial_hi": max(residues[first]["burial"],
                                 residues[second]["burial"]),
            })
        if not residuals:
            continue
        values = np.asarray(residuals)
        pair_rows.append({
            "pair_id": pair_id, "domain": domain,
            "pos1": first, "pos2": second, "wt1": wt1, "wt2": wt2,
            "n": len(values), "resid_sd": float(values.std(ddof=1)),
            "resid_mean": float(values.mean()),
            "d_ca": d_ca, "d_nn": d_nn, "d_min": d_min,
            "sep": abs(second - first), "length": len(residues),
            "burial_lo": min(residues[first]["burial"],
                             residues[second]["burial"]),
            "burial_hi": max(residues[first]["burial"],
                             residues[second]["burial"]),
        })

    cells = pd.DataFrame(cell_rows)
    pairs = pd.DataFrame(pair_rows)
    cells.to_parquet(OUT / "cells.parquet", index=False)
    pairs.to_parquet(OUT / "pairs.parquet", index=False)

    print(f"\n설계명에 위치가 없어 버린 쌍 {dropped_design}개")
    print(f"구조에 잔기가 없어 버린 쌍 {dropped_struct}개")
    print(f"남은 쌍 {len(pairs)}개, 도메인 {pairs['domain'].nunique()}개, "
          f"변이체 {len(cells):,}개")
    print(f"쌍당 변이체: 중앙값 {pairs['n'].median():.0f}, "
          f"최소 {pairs['n'].min()}, 최대 {pairs['n'].max()}")
    print(f"잔차: sd {cells['resid'].std(ddof=1):.4f}, "
          f"범위 [{cells['resid'].min():.3f}, {cells['resid'].max():.3f}]")
    print(f"쌍별 잔차 sd: 중앙값 {pairs['resid_sd'].median():.4f}, "
          f"[{pairs['resid_sd'].min():.4f}, {pairs['resid_sd'].max():.4f}]")
    print(f"CA-CA 거리: 중앙값 {pairs['d_ca'].median():.1f} A, "
          f"[{pairs['d_ca'].min():.1f}, {pairs['d_ca'].max():.1f}]")
    print(f"\n{OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
