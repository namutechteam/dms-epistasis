"""전이 실패의 원인을 다시 찾는다 — GRB2 잔차가 구조와 상관되는가.

`subsample_control.py` 가 내 설명을 부정했다. GB1 을 GRB2 크기로 줄여도
잔차 R² 가 0.2646(32k) / 0.2813(62k) 이고, GRB2 의 0.0314 / 0.0059 와 전혀
다르다. **자료량은 원인이 아니다.**

다음 후보는 `REGISTRY.md` 가 동결 시점에 적어 둔 한계 ④ 다:

> 반복 신뢰도는 **재현되는 인공물**과 참 신호를 구분하지 못한다. 잔차가 접촉
> 거리와 상관되는 것(corr = −0.248)이 부분적 반증이다.

GB1 에서는 그 반증이 있었다. 잔차가 구조에 묶여 있었고(<6Å 0.384 대 >20Å 0.244),
그래서 구조 특성으로 배울 수 있었다. GRB2 에서 ρ(잔차) 가 0.637 / 0.474 인 것은
**재현된다**는 뜻일 뿐이다. 구조와 상관되지 않으면, 재현되는 **계통 편향**일 수
있고 그러면 구조·물성 특성으로는 배울 수 없다 — 지금 본 그대로다.

GB1 에 썼던 것과 **같은 측정**을 GRB2 에 한다 (`CEILING_07.md`):

- 접촉 거리 구간별 평균 |잔차| 와 잔차 sd
- corr(Cα 거리, 위치쌍별 잔차 sd)

실행: python scripts/grb2_structure_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transfer_grb2 import (  # noqa: E402
    AMINO, KEY, PHENOTYPES, build_features, epsilon, load_mochi,
)
import pyreadr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BINS = [(0, 6), (6, 10), (10, 15), (15, 20), (20, 999)]
#: GB1 Binding 의 같은 측정 (`CEILING_07.md`)
GB1 = {"<6": 0.384, ">20": 0.244, "corr": -0.248}


def table_for(phenotype: str, flag: str) -> pd.DataFrame:
    frame = pyreadr.read_r(
        str(ROOT / "data" / "fitness" / f"GRB2-SH3__{phenotype}.RData")
    )["all_variants"]
    frame = frame[~frame["STOP"].eq(True) & ~frame["indel"].eq(True)]
    wt = str(frame[frame["WT"].eq(True)].iloc[0]["aa_seq"])
    pairs = epsilon(frame, wt, "fitness").set_index(KEY)
    mochi = load_mochi(flag)
    joined = pairs.join(
        mochi[["observed_fitness", "predicted_fitness"]], how="inner"
    ).dropna(subset=["observed_fitness"]).reset_index()
    joined["resid"] = joined["observed_fitness"] - joined["predicted_fitness"]
    joined["pos_pair"] = (joined["pos_a"].astype(str) + "_"
                          + joined["pos_b"].astype(str))
    bad = {p for p in set(joined["pos_a"]) | set(joined["pos_b"])
           if wt[p] not in AMINO}
    assert not bad, f"아미노산이 아닌 야생형 자리: {bad}"
    return build_features(joined, wt)


def main() -> int:
    out = {}
    for phenotype, flag in PHENOTYPES:
        print(f"\n{'=' * 60}\n=== GRB2-SH3 / {phenotype}\n{'=' * 60}")
        table = table_for(phenotype, flag)
        distance = table["d_min"].to_numpy()
        resid = table["resid"].to_numpy()
        usable = np.isfinite(distance) & np.isfinite(resid)
        print(f"  거리·잔차 모두 있는 쌍 {int(usable.sum()):,}개")

        print(f"\n  {'거리 구간':<12}{'쌍':>9}{'평균 잔차':>11}"
              f"{'평균 |잔차|':>12}{'잔차 sd':>10}")
        rows = []
        for low, high in BINS:
            mask = usable & (distance >= low) & (distance < high)
            if mask.sum() < 100:
                continue
            label = f"< {high} Å" if low == 0 else (
                f"> {low} Å" if high > 900 else f"{low}–{high} Å")
            values = resid[mask]
            rows.append({"bin": label, "n": int(mask.sum()),
                         "mean": float(values.mean()),
                         "mean_abs": float(np.abs(values).mean()),
                         "sd": float(values.std())})
            print(f"  {label:<12}{int(mask.sum()):>9,}{values.mean():>+11.3f}"
                  f"{np.abs(values).mean():>12.3f}{values.std():>10.3f}")

        # 위치쌍별 잔차 sd 와 거리의 상관 (GB1 은 −0.248)
        frame = pd.DataFrame({"pos_pair": table["pos_pair"].to_numpy(),
                              "d_ca": table["d_ca"].to_numpy(),
                              "resid": resid})
        grouped = frame.dropna().groupby("pos_pair").agg(
            d_ca=("d_ca", "first"), sd=("resid", "std"), n=("resid", "size"))
        grouped = grouped[(grouped["n"] >= 5) & grouped["sd"].notna()]
        correlation = float(np.corrcoef(grouped["d_ca"], grouped["sd"])[0, 1])
        print(f"\n  corr(Cα 거리, 위치쌍별 잔차 sd) = {correlation:+.3f}  "
              f"(위치쌍 {len(grouped):,}개)")
        print(f"    GB1 Binding 의 같은 값: {GB1['corr']:+.3f}")

        near = next((r for r in rows if r["bin"].startswith("< 6")), None)
        far = next((r for r in rows if r["bin"].startswith("> 20")), None)
        if near and far:
            ratio = near["mean_abs"] / far["mean_abs"]
            gb1_ratio = GB1["<6"] / GB1[">20"]
            print(f"    근접/원거리 |잔차| 비 {ratio:.3f}  "
                  f"(GB1 {gb1_ratio:.3f})")
        out[phenotype] = {"bins": rows, "corr_distance_sd": correlation,
                          "n_clusters": int(len(grouped))}

    print(f"\n{'=' * 60}\n=== 판정\n{'=' * 60}")
    for phenotype, block in out.items():
        strong = abs(block["corr_distance_sd"]) > 0.10
        print(f"  GRB2 / {phenotype:<10} corr {block['corr_distance_sd']:+.3f}  "
              f"구조 상관 {'있다' if strong else '약하거나 없다'}")
    print(f"  GB1 / Binding    corr {GB1['corr']:+.3f}  구조 상관 있다")

    path = ROOT / "data" / "model_runs" / "grb2_structure_check.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
