"""Tsuboyama 분석표를 K50 표에서 **직접** 다시 만든다 (2026-12-06).

**왜 다시.** `tsuboyama_build.py` 는 Fig 4 표를 썼고, 거기에는 세 가지 제약이 있었다.

1. 설계명에 위치가 없는 `hnet*` 쌍 235개를 버려야 했다 → 위치쌍 473개.
2. `aa1`/`aa2` 가 0~19 지표여서 아미노산 글자를 모른다 → 물성 특성을 못 붙인다.
3. 목표(`thermo_dynamics`)와 상한(채널별 재적합 잔차)의 **구성이 달랐다**.

K50 표의 이름에는 돌연변이 코드가 그대로 있다 (`2K5P.pdb_hnet0_2x_T21Q|D50Q`).
거기서 직접 만들면 셋 다 풀린다. `range_matched_gb1.py` 가 **위치쌍 개수가 가장
센 축**(쌍을 1/5.6 로 줄이면 −0.212)이라고 측정했으므로 1번이 특히 크다.

**무엇을 만드나.** 돌연변이가 **정확히 2개**인 변이체를 모아 (도메인, 위치쌍) 으로
묶고, 쌍마다 가산 참조를 최소제곱으로 적합한다 — `dG ~ c + u(mut1) + v(mut2)`.

* `resid` = dG − 적합값. **목표.**
* `resid_t` / `resid_c` = 트립신·키모트립신 채널에서 **각각** 같은 적합을 해서 얻은
  잔차. 상한을 이 둘의 상관에서 재므로 **목표와 상한의 구성이 같아진다** (제약 3).
* `single1` / `single2` = u, v. 쌍마다 평균 0 으로 맞춰 둔다.
* 아미노산은 **글자**로 들어간다 (제약 2).

**측정 범위.** Tsuboyama 의 ΔG 는 [−1, 5] kcal/mol 밖에서는 외삽이다. Fig 4 표는
그 구간으로 절단되어 있었고, 비교 가능성을 지키려고 여기서도 **구간 밖 칸을
버린다**. 종속변수에 거는 선택이므로 보고할 때 적는다.

**가산 적합이 포화되지 않도록** 칸 수가 모수의 3배 이상이고 60개 이상인 쌍만 쓴다.
칸이 적으면 가산 모형이 잔차를 흡수해 버려 목표가 인공적으로 0 에 가까워진다.

출력: `data/tsuboyama/cells2.parquet`, `pairs2.parquet`

실행: python scripts/tsuboyama_build2.py
"""

from __future__ import annotations

import collections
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

MUT = re.compile(r"^([A-Z])(\d+)([A-Z])$")
#: ΔG 가 믿을 수 있는 구간. 바깥은 버린다.
LOW, HIGH = -1.0, 5.0
MIN_CELLS = 60
#: 칸 수 / 모수 비율의 하한
MIN_RATIO = 3.0

THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
         "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
         "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
         "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}

#: Kyte-Doolittle 소수성, 잔기 부피 (A^3), 전하. GB1 파이프라인과 같은 축이다.
HYDRO = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
         "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
         "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
         "Y": -1.3, "V": 4.2}
VOLUME = {"A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
          "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
          "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
          "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0}
CHARGE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.5}


def number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return float("nan")


def inside(value: float) -> bool:
    return bool(np.isfinite(value)) and LOW < value < HIGH


def structures() -> dict[str, dict]:
    """도메인별 잔기 번호 → 글자·원자·매몰도."""
    book = zipfile.ZipFile(RAW / "AlphaFold_model_PDBs.zip")
    out: dict[str, dict] = {}
    for name in book.namelist():
        if not name.endswith(".pdb") or "/._" in name:
            continue
        residues: dict[int, dict] = {}
        for line in book.read(name).decode("utf-8", "replace").splitlines():
            if not line.startswith("ATOM"):
                continue
            atom = line[12:16].strip()
            point = (float(line[30:38]), float(line[38:46]),
                     float(line[46:54]))
            slot = residues.setdefault(
                int(line[22:26]), {"aa": THREE.get(line[17:20].strip(), "X"),
                                   "atoms": {}, "heavy": []})
            slot["atoms"][atom] = point
            if not atom.startswith("H"):
                slot["heavy"].append(point)
        for number_, slot in residues.items():
            centre = slot["atoms"].get("CA")
            slot["burial"] = 0 if centre is None else sum(
                1 for other, peer in residues.items() if other != number_
                for point in peer["heavy"] if math.dist(centre, point) <= 10.0)
        out[name.split("/")[-1][: -len(".pdb")]] = residues
    return out


def gather() -> dict[tuple, list]:
    """돌연변이가 정확히 2개인 변이체를 (도메인, 작은 위치, 큰 위치) 로 묶는다."""
    book = zipfile.ZipFile(RAW / "K50_dG_tables.zip")
    out: dict[tuple, list] = collections.defaultdict(list)
    for library in ("Lib1", "Lib2", "Lib3", "Lib4"):
        with book.open(f"K50_dG_tables/{library}_K50dG.csv") as handle:
            text = io.TextIOWrapper(handle, encoding="utf-8")
            header = next(text).rstrip("\n").split(",")
            spot = {k: header.index(k)
                    for k in ("name", "deltaG", "deltaG_t", "deltaG_c")}
            for line in text:
                field = line.rstrip("\n").split(",")
                name = field[spot["name"]]
                if ".pdb_" not in name:
                    continue
                domain, _, tail = name.partition(".pdb_")
                parts = tail.split("|")
                codes = [c for c in parts if MUT.match(c)]
                head = parts[0].split("_")[-1]
                if MUT.match(head) and head not in codes:
                    codes.insert(0, head)
                if len(codes) != 2:
                    continue
                one, two = (MUT.match(c).groups() for c in codes)
                low, high = sorted(((int(one[1]), one[0], one[2]),
                                    (int(two[1]), two[0], two[2])))
                out[(domain, low[0], high[0])].append(
                    (low[1], low[2], high[1], high[2],
                     number(field[spot["deltaG"]]),
                     number(field[spot["deltaG_t"]]),
                     number(field[spot["deltaG_c"]])))
    return out


def fit(labels1: list[str], labels2: list[str],
        value: np.ndarray) -> tuple[np.ndarray, dict, dict, int]:
    """dG ~ c + u(mut1) + v(mut2). 잔차와 두 단일 효과, 모수 개수를 돌려준다."""
    first = {name: i for i, name in enumerate(sorted(set(labels1)))}
    second = {name: i for i, name in enumerate(sorted(set(labels2)))}
    width = 1 + len(first) + len(second)
    design = np.zeros((len(value), width))
    design[:, 0] = 1.0
    for row, (a, b) in enumerate(zip(labels1, labels2)):
        design[row, 1 + first[a]] = 1.0
        design[row, 1 + len(first) + second[b]] = 1.0
    beta, *_ = np.linalg.lstsq(design, value, rcond=None)
    u = {a: beta[1 + i] for a, i in first.items()}
    v = {b: beta[1 + len(first) + i] for b, i in second.items()}
    centre = np.mean(list(u.values()))
    u = {k: val - centre for k, val in u.items()}
    centre = np.mean(list(v.values()))
    v = {k: val - centre for k, val in v.items()}
    #: 모수 개수는 상수 + 각 축의 자유도
    return value - design @ beta, u, v, 1 + len(first) - 1 + len(second) - 1


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("1. K50 표에서 이중 돌연변이를 모은다")
    grouped = gather()
    print(f"  위치쌍 {len(grouped):,}개, "
          f"변이체 {sum(len(v) for v in grouped.values()):,}개")

    print("\n2. 구조")
    models = structures()
    print(f"  모델 {len(models)}개")

    cells: list[dict] = []
    pairs: list[dict] = []
    skip = collections.Counter()

    print(f"\n3. 쌍마다 가산 참조를 적합한다 (칸 {MIN_CELLS}개 이상, "
          f"칸/모수 {MIN_RATIO:.0f}배 이상)")
    for key, records in sorted(grouped.items()):
        domain, first, second = key
        residues = models.get(domain)
        if residues is None:
            skip["구조 없음"] += 1
            continue
        if first not in residues or second not in residues:
            skip["잔기 없음"] += 1
            continue
        good = [r for r in records if inside(r[4])]
        if len(good) < MIN_CELLS:
            skip["칸 부족"] += 1
            continue
        wt1, wt2 = good[0][0], good[0][2]
        if residues[first]["aa"] != wt1 or residues[second]["aa"] != wt2:
            skip["WT 불일치"] += 1
            continue

        muts1 = [r[1] for r in good]
        muts2 = [r[3] for r in good]
        value = np.array([r[4] for r in good])
        resid, u, v, params = fit(muts1, muts2, value)
        if len(good) < MIN_RATIO * params:
            skip["모수 대비 칸 부족"] += 1
            continue

        #: 채널별 잔차 — 상한을 목표와 같은 구성으로 재려고 따로 적합한다.
        channel = [r for r in good if inside(r[5]) and inside(r[6])]
        if len(channel) >= MIN_CELLS:
            t, *_ = fit([r[1] for r in channel], [r[3] for r in channel],
                        np.array([r[5] for r in channel]))
            c, *_ = fit([r[1] for r in channel], [r[3] for r in channel],
                        np.array([r[6] for r in channel]))
            channel_resid = {(r[1], r[3]): (t[i], c[i])
                             for i, r in enumerate(channel)}
        else:
            channel_resid = {}

        one, two = residues[first], residues[second]
        d_ca = math.dist(one["atoms"]["CA"], two["atoms"]["CA"])
        d_nn = (math.dist(one["atoms"]["N"], two["atoms"]["N"])
                if "N" in one["atoms"] and "N" in two["atoms"] else float("nan"))
        d_min = min(math.dist(a, b) for a in one["heavy"] for b in two["heavy"])
        burial = sorted((one["burial"], two["burial"]))
        pair_id = f"{domain}:{first}-{second}"

        for index, record in enumerate(good):
            m1, m2 = record[1], record[3]
            channels = channel_resid.get((m1, m2), (np.nan, np.nan))
            cells.append({
                "pair_id": pair_id, "domain": domain,
                "pos1": first, "pos2": second,
                "wt1": wt1, "wt2": wt2, "mut1": m1, "mut2": m2,
                "dG": record[4], "resid": float(resid[index]),
                "resid_t": float(channels[0]), "resid_c": float(channels[1]),
                "single1": float(u[m1]), "single2": float(v[m2]),
                "d_ca": d_ca, "d_nn": d_nn, "d_min": d_min,
                "sep": second - first, "length": len(residues),
                "burial_lo": burial[0], "burial_hi": burial[1],
                "dhydro1": HYDRO[m1] - HYDRO[wt1],
                "dhydro2": HYDRO[m2] - HYDRO[wt2],
                "dvolume1": VOLUME[m1] - VOLUME[wt1],
                "dvolume2": VOLUME[m2] - VOLUME[wt2],
                "dcharge1": CHARGE.get(m1, 0.0) - CHARGE.get(wt1, 0.0),
                "dcharge2": CHARGE.get(m2, 0.0) - CHARGE.get(wt2, 0.0),
            })
        pairs.append({
            "pair_id": pair_id, "domain": domain, "pos1": first,
            "pos2": second, "wt1": wt1, "wt2": wt2, "n": len(good),
            "params": params, "resid_sd": float(resid.std(ddof=1)),
            "d_ca": d_ca, "d_nn": d_nn, "d_min": d_min,
            "sep": second - first, "length": len(residues),
            "burial_lo": burial[0], "burial_hi": burial[1],
        })

    frame = pd.DataFrame(cells)
    table = pd.DataFrame(pairs)
    frame.to_parquet(OUT / "cells2.parquet", index=False)
    table.to_parquet(OUT / "pairs2.parquet", index=False)

    print("  버린 쌍:", ", ".join(f"{k} {v}" for k, v in skip.items()))
    print(f"\n남은 쌍 {len(table)}개, 도메인 {table['domain'].nunique()}개, "
          f"변이체 {len(frame):,}개")
    print(f"  (Fig 4 기반 1차 빌드: 쌍 473개 / 도메인 182개 / 변이체 138,656개)")
    print(f"  쌍당 변이체: 중앙값 {table['n'].median():.0f}, "
          f"최소 {table['n'].min()}, 최대 {table['n'].max()}")
    print(f"  도메인당 쌍: 중앙값 {table.groupby('domain').size().median():.0f}, "
          f"최대 {table.groupby('domain').size().max()}")
    print(f"  목표 잔차 sd {frame['resid'].std(ddof=1):.4f}")
    print(f"  채널 잔차가 있는 변이체 {frame['resid_t'].notna().sum():,}개")
    span = table["d_ca"]
    print(f"  CA-CA 거리: 중앙값 {span.median():.1f}, "
          f"최대 {span.max():.1f} A, 8 A 이내 {(span <= 8).mean():.1%}")
    print(f"\n{OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
