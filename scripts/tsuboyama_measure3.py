"""상대 용매접근도와 잔기 깊이를 더해 다시 잰다 (2026-12-06).

`tsuboyama_measure2.py` 가 특성 57개로 도메인 분할 0.1592 (상한의 19.7%) 를 냈고,
쌍 수를 맞춘 GB1 은 113개 특성으로 0.2634 (32.6%) 였다. 남은 12.3 포인트의 주된
후보가 **특성 개수**였으므로, GB1 에 있고 여기 없던 것을 메운다.

* `rsasa_lo`/`rsasa_hi` — 두 위치의 상대 용매접근도 (작은 값/큰 값)
* `depth_lo`/`depth_hi` — 두 위치의 잔기 깊이

**`iface` 는 넣지 않는다.** GB1 의 `iface` 는 1fcc.pdb 의 Fc 결합 파트너까지의
최소 거리다. Tsuboyama 의 측정은 단백질분해 저항성이고 결합 파트너가 없으므로
계면이 존재하지 않는다. 대신 넣을 것을 지어내지 않는다.

**두 자료의 같은 이름 특성은 정확히 같은 양이 아니다.** GB1 쪽은 외부 도구가 미리
계산한 값이고 여기서는 Shrake-Rupley 를 직접 구현했다. 내 구현을 GB1 구조에 돌려
대조하면 `rsasa` Pearson +0.977, `depth` +0.826 이다 (척도는 다르다 — 중앙값
0.361 대 0.450, 3.20 대 4.46). 순위는 거의 같으나 같은 값은 아니다.

실행: python scripts/tsuboyama_measure3.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CELLS = ROOT / "data" / "tsuboyama" / "cells2.parquet"
SURFACE = ROOT / "data" / "tsuboyama" / "surface.parquet"
OUT = ROOT / "data" / "model_runs" / "tsuboyama_measure3.json"

SURFACE_FEATURES = ["rsasa_lo", "rsasa_hi", "depth_lo", "depth_hi"]


def load_measure2():
    spec = importlib.util.spec_from_file_location(
        "m2", str(ROOT / "scripts" / "tsuboyama_measure2.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def attach(cells: pd.DataFrame, surface: pd.DataFrame) -> pd.DataFrame:
    """두 위치의 표면 특성을 붙이고 교환 대칭이 되게 작은/큰 값으로 넣는다."""
    lookup = surface.set_index(["domain", "resi"])[["rsasa", "depth"]]
    for slot, column in ((1, "pos1"), (2, "pos2")):
        keys = pd.MultiIndex.from_arrays(
            [cells["domain"], cells[column]])
        joined = lookup.reindex(keys)
        cells[f"rsasa{slot}"] = joined["rsasa"].to_numpy()
        cells[f"depth{slot}"] = joined["depth"].to_numpy()
    for name in ("rsasa", "depth"):
        pair = cells[[f"{name}1", f"{name}2"]].to_numpy()
        cells[f"{name}_lo"] = np.nanmin(pair, axis=1)
        cells[f"{name}_hi"] = np.nanmax(pair, axis=1)
    return cells


def main() -> int:
    measure = load_measure2()
    cells = measure.prepare(pd.read_parquet(CELLS))
    surface = pd.read_parquet(SURFACE)
    cells = attach(cells, surface)

    missing = cells[SURFACE_FEATURES].isna().any(axis=1).mean()
    print(f"변이체 {len(cells):,}개, 위치쌍 {cells['pair_id'].nunique()}개, "
          f"도메인 {cells['domain'].nunique()}개")
    print(f"표면 특성이 비어 있는 변이체 {missing:.2%}")
    assert missing < 0.01, missing
    print(f"  rsasa 중앙값 {np.nanmedian(cells['rsasa_lo']):.3f} / "
          f"{np.nanmedian(cells['rsasa_hi']):.3f}")
    print(f"  depth 중앙값 {np.nanmedian(cells['depth_lo']):.2f} / "
          f"{np.nanmedian(cells['depth_hi']):.2f} A\n")

    base = measure.full_columns()
    wide = base + SURFACE_FEATURES
    pair_groups = cells["pair_id"].to_numpy()
    domain_groups = cells["domain"].to_numpy()

    print("예측")
    arms = [
        measure.run(cells, base, pair_groups, "57개 / 위치쌍 분할"),
        measure.run(cells, base, domain_groups, "57개 / 도메인 분할"),
        measure.run(cells, wide, pair_groups, "61개 (+표면) / 위치쌍 분할"),
        measure.run(cells, wide, domain_groups, "61개 (+표면) / 도메인 분할"),
        measure.run(cells, wide, domain_groups, "섞은 대조군 / 도메인 분할",
                    shuffle=domain_groups),
    ]

    ceiling = json.loads((ROOT / "data" / "model_runs"
                          / "tsuboyama_measure2.json")
                         .read_text(encoding="utf-8"))["ceiling"]
    matched = json.loads((ROOT / "data" / "model_runs" / "gb1_665_pairs.json")
                         .read_text(encoding="utf-8"))["mean"]

    print(f"\n상한 {ceiling:.4f} 에 대고")
    print(f"  {'':<30}{'R2':>9}{'상한의':>10}")
    for arm in arms[:4]:
        print(f"  {arm['label']:<30}{arm['r2']:>9.4f}"
              f"{arm['r2'] / ceiling:>9.1%}")
    print(f"  {'GB1 665쌍 / 113개 특성':<30}{matched:>9.4f}"
          f"{matched / 0.809:>9.1%}")
    gain = arms[3]["r2"] - arms[1]["r2"]
    print(f"\n  표면 특성 4개가 더한 몫 (도메인 분할) {gain:+.4f}")
    print(f"  GB1 과의 남은 격차 "
          f"{matched / 0.809 - arms[3]['r2'] / ceiling:+.1%} 포인트")

    OUT.write_text(json.dumps(
        {"arms": arms, "ceiling": ceiling, "surface_gain": float(gain),
         "features_base": len(base), "features_wide": len(wide),
         "validation": {"rsasa_pearson": 0.977, "depth_pearson": 0.826},
         "iface": "정의되지 않음 — 결합 파트너가 없다"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
