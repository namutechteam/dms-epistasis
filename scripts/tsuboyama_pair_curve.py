"""Tsuboyama 의 잔차 R² 를 **위치쌍 개수**의 함수로 잰다 (2026-12-06).

`gb1_pair_curve.py` 가 GB1 에서 같은 축을 재어 100→1,485쌍 곡선을 냈다. 그 곡선을
Tsuboyama 에 쓰려면 665쌍 지점에서 비(0.631)로 맞춰야 했다 — 즉 **곡선의 모양은
옮겨 가고 높이는 옮겨 가지 않는다**고 가정했다. 그 가정을 없애려고 여기서는
Tsuboyama 자신의 곡선을 직접 잰다.

크기는 GB1 곡선과 **네 지점이 겹치게** 잡았다 (100 / 265 / 400 / 665). 165 와 530
은 모양을 보려고 끼운 것이다. 전체가 665쌍뿐이므로 곡선은 GB1 곡선의 왼쪽 절반과
같은 구간을 덮는다.

구성은 본문의 0.1639 를 내는 것과 **같다** — 특성 57개, 위치쌍 분할, 5겹,
`tsuboyama_measure2.PARAMS` 그대로. 그래서 665쌍 지점은 본문 값을 재현해야 하고,
재현하지 못하면 곡선이 아니라 구성이 잘못된 것이다.

**쌍을 줄이면 도메인도 같이 줄어든다.** GB1 은 단백질이 하나라 이 문제가 없었다.
여기서는 draw 별 도메인 개수를 함께 적어 두어, 곡선의 기울기를 쌍 개수에만
돌리지 못하게 한다 — 해석할 때 반드시 같이 읽어야 한다.

실행: python scripts/tsuboyama_pair_curve.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "model_runs" / "tsuboyama_pair_curve.json"
CELLS = ROOT / "data" / "tsuboyama" / "cells2.parquet"

#: GB1 곡선과 100 / 265 / 400 / 665 가 겹친다.
SIZES = (100, 165, 265, 400, 530, 665)
DRAWS = 5


def load_measure2():
    spec = importlib.util.spec_from_file_location(
        "m2", str(ROOT / "scripts" / "tsuboyama_measure2.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    measure = load_measure2()
    cells = measure.prepare(pd.read_parquet(CELLS))
    columns = measure.full_columns()
    ids = cells["pair_id"].drop_duplicates().to_numpy()
    ceiling = json.loads(
        (ROOT / "data" / "model_runs" / "tsuboyama_measure2.json")
        .read_text(encoding="utf-8"))["ceiling"]

    print(f"Tsuboyama {len(cells):,}행, 위치쌍 {len(ids)}개, "
          f"도메인 {cells['domain'].nunique()}개, 특성 {len(columns)}개")
    print(f"상한 {ceiling:.4f}\n")

    rows = []
    for size in SIZES:
        draws = DRAWS if size < len(ids) else 1
        scores, counts, domains = [], [], []
        for seed in range(draws):
            rng = np.random.default_rng(7000 + 17 * size + seed)
            pick = (ids if size >= len(ids)
                    else rng.choice(ids, size, replace=False))
            subset = cells[cells["pair_id"].isin(pick)]
            result = measure.run(subset, columns,
                                 subset["pair_id"].to_numpy(),
                                 f"{size:>4}쌍 draw {seed}")
            scores.append(result["r2"])
            counts.append(len(subset))
            domains.append(int(subset["domain"].nunique()))
        values = np.asarray(scores)
        spread = float(values.std(ddof=1)) if draws > 1 else 0.0
        rows.append({"pairs": size, "draws": draws,
                     "mean": float(values.mean()), "sd": spread,
                     "rows": int(np.mean(counts)),
                     "domains": float(np.mean(domains)),
                     "values": [float(v) for v in values]})
        print(f"  위치쌍 {size:>4}  도메인 {np.mean(domains):>5.1f}  "
              f"변이체 {int(np.mean(counts)):>7,}  "
              f"R2 {values.mean():+.4f} +- {spread:.4f}   "
              f"상한의 {values.mean() / ceiling:>5.1%}\n")

    print(f"{'위치쌍':>6}{'도메인':>8}{'R2':>10}{'상한의':>9}")
    for row in rows:
        print(f"{row['pairs']:>6}{row['domains']:>8.1f}"
              f"{row['mean']:>10.4f}{row['mean'] / ceiling:>8.1%}")
    print("\n본문 665쌍 / 57개 / 위치쌍 분할 = 0.1639 — 위 마지막 줄과 같아야 한다")

    OUT.write_text(json.dumps(
        {"sizes": rows, "draws": DRAWS, "ceiling": ceiling,
         "features": len(columns), "grouping": "위치쌍",
         "note": "쌍을 줄이면 도메인도 함께 줄어든다 — domains 를 같이 읽을 것"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
