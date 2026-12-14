"""Tsuboyama 도메인의 상대 용매접근도와 잔기 깊이를 잰다 (2026-12-06).

GB1 기준선의 113개 특성 중 Tsuboyama 쪽에 없던 것이 상대 용매접근도(`rsasa`),
잔기 깊이(`depth`), 계면 거리(`iface`) 였다. 앞 둘을 여기서 만든다.

**`iface` 는 만들지 않는다.** GB1 의 `iface` 는 1fcc.pdb 의 Fc 결합 파트너까지의
최소 거리다. Tsuboyama 의 측정은 단백질분해 저항성이고 **결합 파트너가 없다** —
계면이 존재하지 않으므로 정의할 수 없다. 대신 넣을 것을 지어내지 않는다.

**정의를 여기 적는다. GB1 과 같지 않다.**

GB1 의 `rsasa`/`depth` 는 외부 도구가 미리 계산해 B-factor 열에 넣어 둔 PDB
(`2gb1_RSASA.pdb`, `2gb1_residue_depth.pdb`) 에서 읽은 값이다. 그 도구를 도메인
862개에 돌릴 수 없으므로 여기서는 직접 구현한다. **따라서 두 자료의 같은 이름
특성이 정확히 같은 양은 아니다.** 보고할 때 적는다.

* **SASA** — Shrake-Rupley. 원자 반지름 C 1.70 / N 1.55 / O 1.52 / S 1.80 A,
  탐침 1.4 A, 원자마다 황금나선 점 100개. 잔기 SASA 는 그 잔기 중원자의 합이다.
* **rsasa** — 잔기 SASA / 잔기 종류별 이론 최대값 (Tien 2013).
* **depth** — 그 잔기의 중원자마다 **분자 표면까지의 최소 거리**를 구해 평균한 값.
  표면은 SASA 계산에서 가려지지 않은 탐침점들로 나타낸다 (MSMS 의 표면 꼭짓점을
  대신한다). 노출된 잔기는 1~2 A, 묻힌 잔기는 커진다.
  첫 구현은 '노출된 중원자까지의 거리'로 했는데 **그 잔기 자신의 원자가 노출
  집합에 들어가** 중앙값이 0.00 A 로 붕괴했다. 표면점으로 바꿔 고쳤다.

출력: `data/tsuboyama/surface.parquet` (domain, resi, rsasa, depth, sasa)

실행: python scripts/tsuboyama_surface.py
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "tsuboyama_raw"
OUT = ROOT / "data" / "tsuboyama" / "surface.parquet"

PROBE = 1.4
POINTS = 100
RADIUS = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
         "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
         "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
         "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}

#: Tien et al. 2013, PLoS ONE 8:e80635 — 이론 최대 용매접근 면적 (A^2)
MAX_SASA = {"A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
            "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
            "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
            "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0}


def sphere(count: int) -> np.ndarray:
    """황금나선으로 구면에 점을 고르게 뿌린다."""
    index = np.arange(count) + 0.5
    phi = np.arccos(1.0 - 2.0 * index / count)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * index
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


UNIT = sphere(POINTS)


def atom_sasa(points: np.ndarray, radii: np.ndarray,
              keep: list | None = None) -> np.ndarray:
    """원자별 SASA. 이웃 원자에 가려지지 않은 시험점의 비율 x 구 면적.

    `keep` 을 주면 가려지지 않은 탐침점을 거기 담는다 — 분자 표면이 된다.
    """
    grown = radii + PROBE
    out = np.empty(len(points))
    #: 가릴 수 있는 이웃은 두 반지름의 합 안에 있는 것뿐이다.
    reach = grown[:, None] + grown[None, :]
    gap = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    close = (gap < reach) & ~np.eye(len(points), dtype=bool)
    for index in range(len(points)):
        neighbours = np.flatnonzero(close[index])
        probes = points[index] + UNIT * grown[index]
        if len(neighbours):
            distance = np.linalg.norm(
                probes[:, None, :] - points[neighbours][None, :, :], axis=-1)
            free = np.all(distance >= grown[neighbours][None, :], axis=1)
        else:
            free = np.ones(POINTS, bool)
        out[index] = (4.0 * np.pi * grown[index] ** 2 * free.mean())
        if keep is not None and free.any():
            keep.append(probes[free])
    return out


def main() -> int:
    book = zipfile.ZipFile(RAW / "AlphaFold_model_PDBs.zip")
    names = [n for n in book.namelist()
             if n.endswith(".pdb") and "/._" not in n]
    print(f"구조 {len(names)}개")

    rows: list[dict] = []
    for count, member in enumerate(sorted(names), 1):
        domain = member.split("/")[-1][: -len(".pdb")]
        points, radii, owner, kind = [], [], [], {}
        for line in book.read(member).decode("utf-8", "replace").splitlines():
            if not line.startswith("ATOM"):
                continue
            atom = line[12:16].strip()
            if atom.startswith("H") or atom[0] not in RADIUS:
                continue
            number = int(line[22:26])
            points.append((float(line[30:38]), float(line[38:46]),
                           float(line[46:54])))
            radii.append(RADIUS[atom[0]])
            owner.append(number)
            kind[number] = THREE.get(line[17:20].strip(), "X")
            if atom == "CA":
                kind[(number, "ca")] = len(points) - 1
        if not points:
            continue
        points = np.asarray(points)
        owner = np.asarray(owner)
        surface: list = []
        values = atom_sasa(points, np.asarray(radii), keep=surface)
        skin = np.vstack(surface) if surface else np.empty((0, 3))
        for number in sorted(set(owner.tolist())):
            letter = kind[number]
            if letter == "X":
                continue
            mine = owner == number
            total = float(values[mine].sum())
            if len(skin) == 0:
                depth = np.nan
            else:
                gap = np.linalg.norm(
                    points[mine][:, None, :] - skin[None, :, :], axis=-1)
                depth = float(gap.min(axis=1).mean())
            rows.append({"domain": domain, "resi": int(number),
                         "sasa": total,
                         "rsasa": total / MAX_SASA[letter],
                         "depth": depth})
        if count % 150 == 0:
            print(f"  {count}/{len(names)}")

    frame = pd.DataFrame(rows)
    frame.to_parquet(OUT, index=False)
    print(f"\n잔기 {len(frame):,}개, 도메인 {frame['domain'].nunique()}개")
    print(f"  rsasa 중앙값 {frame['rsasa'].median():.3f}, "
          f"[{frame['rsasa'].min():.3f}, {frame['rsasa'].max():.3f}]")
    print(f"  depth 중앙값 {frame['depth'].median():.2f} A, "
          f"최대 {frame['depth'].max():.2f}")
    print(f"  rsasa < 0.1 (묻힌 잔기) {(frame['rsasa'] < 0.1).mean():.1%}")
    print(f"\n{OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
