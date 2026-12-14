"""설명을 쫓아가 얻은 사실들을 한자리에서 재서 JSON 으로 남긴다 (2026-12-06).

원고와 SI 가 이 JSON 을 읽는다. 같은 양을 두 스크립트가 따로 재서 본문과 그림이
어긋난 일이 있었으므로, 여기서 나온 값만 쓴다.

재는 것:

1. **거리 정의 민감도** — Tsuboyama 의 Cα / N–N / 최소중원자 세 정의로 기준을
   Pearson·Spearman 둘 다. GB1 의 세 값은 `dca_bugfix_impact.json` 에서 읽는다
   (그 스크립트가 "저장된 d_ca 는 실제로 N–N" 이라는 것을 확정했다).

2. **네 표현형의 순위** — 기준이 잔차 R² 의 순위를 매기는가. 네 값 모두
   **진짜 Cα** 다: GB1 은 `dca_bugfix_impact.json` 의 `d_ca_true`, GRB2 는
   `transfer_grb2.py` 가 PDB 의 `CA` 원자만 걸러 쓴 값, Tsuboyama 는 AlphaFold
   모형의 Cα. 교락 후보로 쌍 개수와 쌍 밀도를 같이 매긴다.

3. **쌍 밀도** — 쌍/위치. GB1 과 GRB2 는 한 단백질의 거의 완전한 그래프이고
   Tsuboyama 는 도메인마다 쌍 몇 개씩이다. GRB2 의 위치 수는 원자료의 doubles
   표에서 직접 센다.

4. **계층 차이의 분해** — Tsuboyama 자신의 쌍-개수 곡선으로 다시 계산한다.
   처음엔 GB1 곡선을 비례 보정해 썼고 2.4배 과대추정이었다.

5. **두 축의 분리** — 곡선 6점 + 집중도 2점에 log(쌍)·log(도메인) 회귀.

실행: python scripts/derived_facts.py
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "model_runs"
OUT = RUNS / "derived_facts.json"
PAIRS = ROOT / "data" / "tsuboyama" / "pairs2.parquet"
FITNESS = ROOT / "data" / "fitness"

#: 거리 열 -> 보고용 이름
DEFINITIONS = (("d_ca", "Ca-Ca"), ("d_nn", "N-N"), ("d_min", "Minimum heavy atom"))


def read(name: str) -> dict:
    return json.loads((RUNS / f"{name}.json").read_text(encoding="utf-8"))


def distance_definitions(pairs: pd.DataFrame) -> list[dict]:
    """기준이 거리 정의에 얼마나 민감한가."""
    rows = []
    for column, label in DEFINITIONS:
        frame = pairs[[column, "resid_sd"]].dropna()
        rows.append({
            "definition": label, "column": column, "n": int(len(frame)),
            "pearson": float(stats.pearsonr(frame[column],
                                            frame["resid_sd"]).statistic),
            "spearman": float(stats.spearmanr(frame[column],
                                              frame["resid_sd"]).statistic)})
    return rows


def grb2_positions() -> dict:
    """GRB2 의 위치 수를 원자료에서 직접 센다 — 밀도의 분모다."""
    import pyreadr

    out = {}
    for phenotype in ("Abundance", "Binding"):
        table = pyreadr.read_r(
            str(FITNESS / f"GRB2-SH3__{phenotype}.RData"))["doubles"]
        first = table["Pos1"].astype(int)
        second = table["Pos2"].astype(int)
        low = np.minimum(first, second)
        high = np.maximum(first, second)
        positions = int(pd.concat([first, second]).nunique())
        observed = int(pd.Series(list(zip(low, high))).nunique())
        out[phenotype] = {
            "positions": positions, "pairs_observed": observed,
            "pairs_possible": positions * (positions - 1) // 2,
            "completeness": observed / (positions * (positions - 1) / 2)}
    return out


def ranking(rows: list[dict]) -> dict:
    """기준·쌍 개수·밀도가 각각 잔차 R² 의 순위를 매기는가."""
    score = [r["resid_r2"] for r in rows]
    out = {}
    for key in ("criterion", "pairs", "density"):
        values = [r[key] for r in rows]
        out[key] = {
            "spearman": float(stats.spearmanr(values, score).statistic),
            "pearson": float(stats.pearsonr(values, score).statistic)}
    #: n 이 작으니 정확 순열 검정으로 p 를 낸다 (단측 — 음의 완전 단조).
    target = out["criterion"]["spearman"]
    perms = list(itertools.permutations(score))
    hit = sum(1 for p in perms
              if stats.spearmanr([r["criterion"] for r in rows],
                                 p).statistic <= target + 1e-9)
    out["criterion"]["exact_p"] = hit / len(perms)
    out["criterion"]["permutations"] = len(perms)
    return out


def strata(curve: list[dict], observed: dict) -> dict:
    """계층 차이에서 쌍 개수의 몫과 남는 몫."""
    x = [row["pairs"] for row in curve]
    y = [row["mean"] for row in curve]
    small = float(np.interp(observed["pairs"]["hnet"], x, y))
    large = float(np.interp(observed["pairs"]["dmutv"], x, y))
    expected = large - small
    return {"at_hnet": small, "at_dmutv": large,
            "expected_from_pairs": expected,
            "observed": observed["difference"],
            "remainder": observed["difference"] - expected,
            "shuffle_sd": observed["shuffle_sd"],
            "remainder_in_sd": (observed["difference"] - expected)
                               / observed["shuffle_sd"],
            "share_explained": expected / observed["difference"]}


def axes(curve: list[dict], concentration: dict) -> dict:
    """log(쌍)·log(도메인) 회귀 — 집중도 두 팔이 공선성을 깬다."""
    points = [(r["pairs"], r["domains"], r["mean"], "curve") for r in curve]
    for label, block in concentration["arms"].items():
        points.append((block["pairs"], block["domains"], block["mean"], label))
    design = np.array([[1.0, np.log(p), np.log(d)] for p, d, _, _ in points])
    target = np.array([v for _, _, v, _ in points])
    beta, *_ = np.linalg.lstsq(design, target, rcond=None)
    fitted = design @ beta
    total = ((target - target.mean()) ** 2).sum()

    def alone(columns: list[int]) -> float:
        part = design[:, columns]
        coef, *_ = np.linalg.lstsq(part, target, rcond=None)
        return float(1.0 - ((target - part @ coef) ** 2).sum() / total)

    return {"intercept": float(beta[0]), "log_pairs": float(beta[1]),
            "log_domains": float(beta[2]),
            "r2": float(1.0 - ((target - fitted) ** 2).sum() / total),
            "r2_pairs_only": alone([0, 1]),
            "r2_domains_only": alone([0, 2]),
            "collinearity_on_curve": float(np.corrcoef(
                [np.log(r["pairs"]) for r in curve],
                [np.log(r["domains"]) for r in curve])[0, 1]),
            "n_points": len(points)}


def main() -> int:
    pairs = pd.read_parquet(PAIRS)
    gb1_defs = read("dca_bugfix_impact")["correlations"]
    curve_t = read("tsuboyama_pair_curve")
    curve_g = read("gb1_pair_curve")
    concentration = read("tsuboyama_concentration")
    strata_run = read("tsuboyama_strata")
    measure = read("tsuboyama_measure3")
    grb2 = read("transfer_grb2")
    grb2_crit = read("grb2_structure_check")

    print("=== 1. 거리 정의 민감도 ===")
    tsu_defs = distance_definitions(pairs)
    print(f"  {'정의':<22}{'Pearson':>10}{'Spearman':>11}   GB1 Pearson")
    gb1_map = {"Ca-Ca": gb1_defs["d_ca_true"], "N-N": gb1_defs["d_nn"],
               "Minimum heavy atom": gb1_defs["d_min"]}
    for row in tsu_defs:
        row["gb1_pearson"] = float(gb1_map[row["definition"]])
        print(f"  {row['definition']:<22}{row['pearson']:>+10.4f}"
              f"{row['spearman']:>+11.4f}   {row['gb1_pearson']:+.4f}")
    flipped = [r["definition"] for r in tsu_defs if r["spearman"] > 0]
    print(f"  순위 상관에서 부호가 뒤집히는 정의: {flipped or '없음'}")

    print("\n=== 2. 위치 수와 쌍 밀도 ===")
    positions = grb2_positions()
    long = pd.concat([pairs[["domain", "pos1"]].rename(columns={"pos1": "pos"}),
                      pairs[["domain", "pos2"]].rename(columns={"pos2": "pos"})])
    reuse = long.groupby(["domain", "pos"]).size()
    tsu_positions = int(len(reuse))
    for name, block in positions.items():
        print(f"  GRB2 {name:<10} 위치 {block['positions']:>4}개  "
              f"쌍 {block['pairs_observed']:>5}/{block['pairs_possible']:<5} "
              f"= 완전그래프의 {block['completeness']:.1%}")
    print(f"  Tsuboyama            위치 {tsu_positions:>4}개  "
          f"쌍 {len(pairs):>5}         위치 재사용 평균 {reuse.mean():.2f} "
          f"(중앙값 {reuse.median():.0f}, 최대 {reuse.max()})")

    #: 네 표현형. 쌍 개수는 모형을 적합한 집합의 것(clusters)을 쓴다.
    rows = [
        {"name": "GB1 binding", "criterion": float(gb1_defs["d_ca_true"]),
         "resid_r2": read("review_definitions")["A-2"]["fold_mean"],
         "pairs": 1485, "positions": 55},
        {"name": "Tsuboyama stability", "criterion": tsu_defs[0]["pearson"],
         "resid_r2": measure["arms"][0]["r2"],
         "pairs": int(len(pairs)), "positions": tsu_positions},
        {"name": "GRB2 binding",
         "criterion": float(grb2_crit["Binding"]["corr_distance_sd"]),
         "resid_r2": float(grb2[1]["resid_r2"]),
         "pairs": int(grb2[1]["clusters"]),
         "positions": positions["Binding"]["positions"]},
        {"name": "GRB2 abundance",
         "criterion": float(grb2_crit["Abundance"]["corr_distance_sd"]),
         "resid_r2": float(grb2[0]["resid_r2"]),
         "pairs": int(grb2[0]["clusters"]),
         "positions": positions["Abundance"]["positions"]},
    ]
    for row in rows:
        row["density"] = row["pairs"] / row["positions"]

    print("\n=== 3. 무엇이 수준을 정하는가 ===")
    print(f"  {'':<22}{'기준':>9}{'잔차 R2':>10}{'쌍':>7}{'위치':>7}"
          f"{'쌍/위치':>9}")
    for row in rows:
        print(f"  {row['name']:<22}{row['criterion']:>+9.4f}"
              f"{row['resid_r2']:>10.4f}{row['pairs']:>7}"
              f"{row['positions']:>7}{row['density']:>9.2f}")
    rank = ranking(rows)
    for key, label in (("criterion", "기준"), ("pairs", "쌍 개수"),
                       ("density", "쌍 밀도")):
        print(f"  {label:<8} ↔ R2   Spearman {rank[key]['spearman']:+.3f}   "
              f"Pearson {rank[key]['pearson']:+.3f}")
    print(f"  정확 순열 단측 p = {rank['criterion']['exact_p']:.4f} "
          f"(순열 {rank['criterion']['permutations']}개)")

    print("\n=== 4. 계층 차이의 분해 (Tsuboyama 자신의 곡선) ===")
    split = strata(curve_t["sizes"], strata_run)
    print(f"  240쌍 {split['at_hnet']:.4f}   425쌍 {split['at_dmutv']:.4f}")
    print(f"  쌍 개수의 몫 {split['expected_from_pairs']:+.4f}   "
          f"관측 {split['observed']:+.4f}   "
          f"남는 몫 {split['remainder']:+.4f} "
          f"(= 섞기 sd 의 {split['remainder_in_sd']:.2f}배)")
    print(f"  쌍 개수가 설명하는 비율 {split['share_explained']:.1%}")

    print("\n=== 5. 두 축의 분리 ===")
    fit = axes(curve_t["sizes"], concentration)
    print(f"  log(쌍) {fit['log_pairs']:+.4f}   "
          f"log(도메인) {fit['log_domains']:+.4f}   "
          f"적합 R2 {fit['r2']:.4f} ({fit['n_points']}점)")
    print(f"  쌍만 {fit['r2_pairs_only']:.4f}   "
          f"도메인만 {fit['r2_domains_only']:.4f}   "
          f"곡선 위 공선성 {fit['collinearity_on_curve']:.4f}")
    print(f"  집중도 검정: 쌍 {concentration['arms']['모은 쪽']['pairs']:.0f}개 "
          f"고정, {concentration['gap']:+.4f} "
          f"({abs(concentration['gap']) / concentration['stderr']:.1f} sigma)")

    print("\n=== 6. 곡선 위의 밀도 ===")
    density_curve = {"gb1": [], "tsuboyama": []}
    for row in curve_g["sizes"]:
        density_curve["gb1"].append(
            {"pairs": row["pairs"], "density": row["pairs"] / 55,
             "r2": row["mean"]})
    for row in curve_t["sizes"]:
        #: 쌍을 빼면 그 쌍의 위치도 같이 빠지므로 밀도가 거의 변하지 않는다.
        share = row["pairs"] / len(pairs)
        density_curve["tsuboyama"].append(
            {"pairs": row["pairs"], "density": row["pairs"]
             / max(share * tsu_positions, 1e-9), "r2": row["mean"]})
    print(f"  {'위치쌍':>7}{'GB1 밀도':>10}{'GB1 R2':>9}"
          f"{'Tsu 밀도':>10}{'Tsu R2':>9}")
    tsu_by = {r["pairs"]: r for r in density_curve["tsuboyama"]}
    for row in density_curve["gb1"]:
        other = tsu_by.get(row["pairs"])
        tail = (f"{other['density']:>10.2f}{other['r2']:>9.4f}"
                if other else " " * 19)
        print(f"  {row['pairs']:>7}{row['density']:>10.2f}"
              f"{row['r2']:>9.4f}{tail}")
    matched = 665
    print(f"  {matched}쌍에서 밀도 비 "
          f"{(matched / 55) / (matched / tsu_positions):.0f}배")

    payload = {
        "distance_definitions": {"tsuboyama": tsu_defs,
                                 "gb1": {k: float(v)
                                         for k, v in gb1_defs.items()},
                                 "spearman_sign_flip": flipped},
        "positions": {"grb2": positions, "tsuboyama": tsu_positions,
                      "tsuboyama_reuse_mean": float(reuse.mean()),
                      "tsuboyama_reuse_median": float(reuse.median()),
                      "tsuboyama_reuse_max": int(reuse.max()),
                      "gb1": 55},
        "phenotypes": rows, "ranking": rank, "strata": split, "axes": fit,
        "density_curve": density_curve,
        "density_ratio_at_665": (665 / 55) / (665 / tsu_positions),
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n{OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
