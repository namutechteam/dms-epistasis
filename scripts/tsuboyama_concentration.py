"""쌍 개수를 고정하고 **도메인당 쌍 집중도**만 바꿔 잰다 (2026-12-06).

`tsuboyama_pair_curve.py` 가 Tsuboyama 자신의 곡선을 냈고, GB1 곡선과 모양이
다르다는 것이 드러났다. 겹치는 네 지점에서:

    위치쌍   GB1      Tsuboyama
      100   0.0327    0.0906   <- Tsuboyama 가 더 높다
      265   0.1355    0.1320
      400   0.1937    0.1472
      665   0.2599    0.1639   <- GB1 이 훨씬 높다

**두 곡선이 ~260쌍에서 교차한다.** 같은 x 에서 두 곡선이 재는 것이 다르다는
가설이 선다 — GB1 은 단백질이 하나라 쌍을 늘리면 **한 풍경이 촘촘해지고**,
Tsuboyama 는 쌍을 늘리면 대부분 **새 도메인이 들어온다** (100쌍에서 82개 도메인,
665쌍에서 250개; 1.22 → 2.66 쌍/도메인). 그래서 Tsuboyama 곡선은 일반적 구조를
빨리 얻고 일찍 포화하며, 단백질별 구조는 끝까지 쌓이지 않는다.

이 가설이 맞다면 **쌍 개수가 같아도 집중도가 높은 쪽이 낫다.**

* **모은 쪽** — 쌍이 4개 이상인 도메인만 섞어 목표 쌍 수까지 채운다 (~6.5쌍/도메인)
* **퍼진 쪽** — 같은 쌍 수를 전체에서 무작위로 뽑는다 (~1.8쌍/도메인)

두 팔은 쌍 개수가 **정확히 같다**. 분할은 곡선과 같은 위치쌍 분할을 쓴다 —
도메인 분할로 하면 모은 쪽의 도메인이 적어 겹 크기가 달라지고, 그 자체가 교락이
된다.

**스스로 거는 제한.** 쌍이 많이 남은 도메인은 애초에 더 크거나 더 잘 측정된
도메인일 수 있다. 즉 집중도와 도메인의 성질이 섞인다. 그래서 두 팔의 변이체 수와
도메인 크기를 함께 적어 두고, 차이가 나오더라도 집중도만의 몫이라고 쓰지 않는다.

실행: python scripts/tsuboyama_concentration.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "model_runs" / "tsuboyama_concentration.json"
CELLS = ROOT / "data" / "tsuboyama" / "cells2.parquet"
PAIRS = ROOT / "data" / "tsuboyama" / "pairs2.parquet"

TARGET = 327          #: 상위 50개 도메인이 가진 쌍 수
MIN_PAIRS = 4         #: 모은 쪽이 고르는 도메인의 최소 쌍 수
DRAWS = 5


def load_measure2():
    spec = importlib.util.spec_from_file_location(
        "m2", str(ROOT / "scripts" / "tsuboyama_measure2.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def describe(subset: pd.DataFrame) -> dict:
    return {"pairs": int(subset["pair_id"].nunique()),
            "domains": int(subset["domain"].nunique()),
            "rows": int(len(subset))}


def main() -> int:
    measure = load_measure2()
    cells = measure.prepare(pd.read_parquet(CELLS))
    columns = measure.full_columns()
    pairs = pd.read_parquet(PAIRS)
    per_domain = pairs.groupby("domain").size()
    rich = per_domain[per_domain >= MIN_PAIRS].index.to_numpy()
    all_ids = cells["pair_id"].drop_duplicates().to_numpy()

    print(f"쌍 {len(pairs)}개 / 도메인 {len(per_domain)}개, "
          f"쌍 {MIN_PAIRS}개 이상인 도메인 {len(rich)}개 "
          f"(쌍 {int(per_domain[rich].sum())}개)")
    print(f"목표 쌍 수 {TARGET}, draw {DRAWS}회\n")

    arms = {"모은 쪽": [], "퍼진 쪽": []}
    for seed in range(DRAWS):
        rng = np.random.default_rng(9000 + seed)

        order = rng.permutation(rich)
        taken, total = [], 0
        for name in order:
            if total >= TARGET:
                break
            taken.append(name)
            total += int(per_domain[name])
        dense = cells[cells["domain"].isin(taken)]
        size = int(dense["pair_id"].nunique())

        pick = rng.choice(all_ids, size, replace=False)
        thin = cells[cells["pair_id"].isin(pick)]

        for label, subset in (("모은 쪽", dense), ("퍼진 쪽", thin)):
            info = describe(subset)
            result = measure.run(subset, columns,
                                 subset["pair_id"].to_numpy(),
                                 f"{label} draw {seed} "
                                 f"({info['pairs']}쌍/{info['domains']}도메인)")
            arms[label].append({**info, "r2": result["r2"],
                                "per_domain": info["pairs"] / info["domains"]})
        print()

    summary = {}
    for label, runs in arms.items():
        values = np.asarray([r["r2"] for r in runs])
        summary[label] = {
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)),
            "pairs": float(np.mean([r["pairs"] for r in runs])),
            "domains": float(np.mean([r["domains"] for r in runs])),
            "per_domain": float(np.mean([r["per_domain"] for r in runs])),
            "rows": float(np.mean([r["rows"] for r in runs])),
            "runs": runs}

    print(f"{'':<10}{'쌍':>7}{'도메인':>8}{'쌍/도메인':>11}"
          f"{'변이체':>10}{'R2':>10}")
    for label, block in summary.items():
        print(f"{label:<10}{block['pairs']:>7.1f}{block['domains']:>8.1f}"
              f"{block['per_domain']:>10.2f}{block['rows']:>11,.0f}"
              f"{block['mean']:>10.4f} +- {block['sd']:.4f}")

    gap = summary["모은 쪽"]["mean"] - summary["퍼진 쪽"]["mean"]
    spread = float(np.hypot(summary["모은 쪽"]["sd"],
                            summary["퍼진 쪽"]["sd"]) / np.sqrt(DRAWS))
    print(f"\n집중도가 더한 몫 {gap:+.4f} (표준오차 {spread:.4f}, "
          f"{abs(gap) / spread:.1f} sigma)")
    print("쌍 개수가 같으므로 쌍 개수의 몫이 아니다. 다만 쌍이 많이 남은")
    print("도메인의 성질이 섞여 있다 — 위 변이체 수를 같이 읽을 것.")

    OUT.write_text(json.dumps(
        {"target": TARGET, "min_pairs": MIN_PAIRS, "draws": DRAWS,
         "arms": summary, "gap": gap, "stderr": spread,
         "grouping": "위치쌍", "features": len(columns)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
