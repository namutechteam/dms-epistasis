"""GB1 의 잔차 R² 를 **위치쌍 개수**의 함수로 잰다 (2026-12-06).

원고의 subsampling (¶125) 은 쌍 포괄을 유지하고 **변이체 수**를 줄였다. 그것은
GRB2 에 맞는 대조군이다 (GRB2 는 쌍당 변이체가 21~44개인데 위치쌍은 GB1 보다 많다).
Tsuboyama 는 축이 반대다 — 쌍당 352개인데 위치쌍이 665개뿐이다. 그래서 **쌍 개수**를
줄이는 축을 따로 재야 한다.

`range_matched_gb1.py` 가 265쌍에서 0.1335, `gb1_665_pairs.py` 가 665쌍에서 0.2634
를 냈다. 여기서는 그림으로 쓸 수 있게 여섯 점을 같은 방식으로 잰다.

거리는 전 범위에서 뽑는다 — 거리 범위가 깎은 몫은 −0.0152 ± 0.0123 으로 0 을
배제하지 못했다.

실행: python scripts/gb1_pair_curve.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "model_runs" / "gb1_pair_curve.json"
SIZES = (100, 265, 400, 665, 1000, 1485)
DRAWS = 5


def load():
    spec = importlib.util.spec_from_file_location(
        "rm", str(ROOT / "scripts" / "range_matched_gb1.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PARAMS["n_jobs"] = 4
    return module


def main() -> int:
    runner = load()
    table = pd.read_parquet(ROOT / "data" / "frozen"
                            / "gb1_binding_frozen.parquet")
    ids = table["pos_pair"].drop_duplicates().to_numpy()
    print(f"GB1 {len(table):,}행, 위치쌍 {len(ids)}개\n")

    rows = []
    for size in SIZES:
        draws = DRAWS if size < len(ids) else 1
        scores, counts = [], []
        for seed in range(draws):
            rng = np.random.default_rng(4000 + 17 * size + seed)
            pick = (ids if size >= len(ids)
                    else rng.choice(ids, size, replace=False))
            subset = table[table["pos_pair"].isin(pick)]
            result = runner.evaluate(subset, f"{size:>5}쌍 draw {seed}",
                                     quiet=True)
            scores.append(result["mean"])
            counts.append(result["rows"])
        values = np.asarray(scores)
        spread = float(values.std(ddof=1)) if draws > 1 else 0.0
        rows.append({"pairs": size, "draws": draws,
                     "mean": float(values.mean()), "sd": spread,
                     "rows": int(np.mean(counts)),
                     "values": [float(v) for v in values]})
        print(f"  위치쌍 {size:>5}  변이체 {int(np.mean(counts)):>7,}  "
              f"R2 {values.mean():.4f} +- {spread:.4f}   "
              f"상한 0.809 의 {values.mean() / 0.809:>5.1%}")

    print("\nTsuboyama 665쌍: 위치쌍 분할 0.1639 (상한 0.8065 의 20.3%), "
          "도메인 분할 0.1592 (19.7%)")
    OUT.write_text(json.dumps({"sizes": rows, "draws": DRAWS},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
