"""상한 유도를 다시 계산한다 — 신뢰도를 두 번 곱한 오류를 바로잡는다.

리뷰 지적: `RESULTS.md` §2 가 "MoCHI 뒤에 남는 ε 분산 = 0.155" 로 적고
`0.8108 + 0.822 × 0.155 = 0.938` 을 이론 최대로 썼다. 그런데

    1 − 0.8108 = 0.1892   (실제 남는 분산 비율)
    0.822 × 0.1892 = 0.1555

이므로 **0.155 는 이미 신뢰도를 곱한 값**이다. `mochi_all_systems.py` 의

    headroom = rho_resid * var_resid / var_eps

가 바로 그 값이고, `mochi_all_systems.csv` 의 `headroom` 열이다. 즉 0.938 은
신뢰도를 **두 번** 적용한 수치다.

올바른 유도는 하나뿐이다.

    이론 최대 ε 설명 = r²_MoCHI + ρ(잔차) × (1 − r²_MoCHI)

여기에 A-4 에서 고친 ρ(잔차) = 0.809 를 넣는다.

실행: python scripts/ceiling_arithmetic.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
#: A-4 (`reliability_audit.py`) 에서 공유 잡음을 제거한 값
RHO_RESID = 0.809
RHO_CI = (0.796, 0.821)
#: 공유 잡음이 있던 이전 값 (대조용)
RHO_OLD = 0.822
#: §1 에서 측정한 달성치
ACHIEVED = 0.8767
ACHIEVED_HELD = 0.8744


def main() -> int:
    table = pd.read_parquet(
        ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet")
    eps = table["eps_hat"].to_numpy()
    mochi = table["predicted_fitness"].to_numpy()
    additive = table["f_additive"].to_numpy()

    var_eps = float(np.var(eps))
    var_resid = float(np.var(eps - (mochi - additive)))
    explained = 1.0 - var_resid / var_eps
    share = var_resid / var_eps

    print(f"동결 자료 {len(table):,}쌍\n")
    print("=== 분산 분해 (직접 계산) ===")
    print(f"  Var(ε̂)                        {var_eps:.4f}")
    print(f"  Var(ε̂ − MoCHI 보정)           {var_resid:.4f}")
    print(f"  MoCHI 가 설명하는 비율 r²      {explained:.4f}")
    print(f"  **남는 분산 비율 1 − r²**      {share:.4f}")

    headroom_old = RHO_OLD * share
    headroom_new = RHO_RESID * share
    print(f"\n=== 0.155 의 정체 ===")
    print(f"  ρ_old × (1 − r²) = {RHO_OLD:.3f} × {share:.4f} = {headroom_old:.4f}")
    print(f"  `mochi_all_systems.csv` 의 headroom 열 = 0.1550")
    print(f"  → 일치. **0.155 는 '남는 분산'이 아니라 '예측 가능한 여지'다.**")
    print(f"     남는 분산은 {share:.4f} 다. 리뷰 지적이 맞다.")

    print(f"\n=== 이론 최대 ε 설명 ===")
    print(f"  틀린 유도 (신뢰도 2회): {explained:.4f} + {RHO_OLD:.3f} × 0.155 "
          f"= {explained + RHO_OLD * 0.155:.4f}   ← 기재했던 0.938")
    wrong = explained + RHO_OLD * 0.155
    right_old = explained + headroom_old
    right_new = explained + headroom_new
    low = explained + RHO_CI[0] * share
    high = explained + RHO_CI[1] * share
    print(f"  올바른 유도 (ρ_old 0.822):  {explained:.4f} + {headroom_old:.4f} "
          f"= **{right_old:.4f}**")
    print(f"  올바른 유도 (ρ 0.809, A-4): {explained:.4f} + {headroom_new:.4f} "
          f"= **{right_new:.4f}**  [{low:.4f}, {high:.4f}]")

    print(f"\n=== 달성 비율 ===")
    print(f"  {'유도':<34}{'이론 최대':>10}{'여지':>9}{'달성':>9}{'달성 비율':>11}")
    rows = []
    for label, maximum, head in (
        ("틀린 유도 (기재했던 값)", wrong, RHO_OLD * 0.155),
        ("올바른 유도 + ρ 0.822", right_old, headroom_old),
        ("**올바른 유도 + ρ 0.809**", right_new, headroom_new),
    ):
        gained = ACHIEVED - explained
        ratio = gained / head
        rows.append({"label": label, "maximum": maximum, "headroom": head,
                     "gained": gained, "ratio": ratio})
        print(f"  {label:<34}{maximum:>10.4f}{head:>9.4f}"
              f"{gained:>+9.4f}{ratio * 100:>10.1f}%")

    print(f"\n  held-out 기준(0.8744)으로도: "
          f"{(ACHIEVED_HELD - explained) / headroom_new * 100:.1f}%")

    print(f"\n=== 확정할 서술 ===")
    print(f"  · MoCHI 가 설명하는 ε 분산          {explained:.4f}")
    print(f"  · 남는 ε 분산 비율                  {share:.4f}")
    print(f"  · 그중 신호 비율 (반복 신뢰도)       {RHO_RESID:.3f} "
          f"[{RHO_CI[0]:.3f}, {RHO_CI[1]:.3f}]")
    print(f"  · **예측 가능한 여지**              {headroom_new:.4f}")
    print(f"  · **이론 최대 ε 설명**              {right_new:.4f} "
          f"[{low:.4f}, {high:.4f}]")
    print(f"  · 달성 {ACHIEVED:.4f} → 여지의        "
          f"{(ACHIEVED - explained) / headroom_new * 100:.1f}%")
    print(f"\n  '잔차에 대한 R² 상한' 은 {RHO_RESID:.3f} 이고, 그것은 **잔차를")
    print(f"  목표로 한 회귀의 R² 상한**이다 (우리 0.3457 과 비교하는 값).")
    print(f"  'ε 설명의 이론 최대' 는 {right_new:.4f} 이고 척도가 다르다.")
    print(f"  두 수를 같은 표에 넣으면 지금과 같은 혼동이 생긴다 — 분리한다.")

    out = {"var_eps": var_eps, "var_resid": var_resid,
           "r2_mochi": explained, "residual_share": share,
           "headroom_old": headroom_old, "headroom_new": headroom_new,
           "max_wrong": wrong, "max_right_old": right_old,
           "max_right_new": right_new, "max_ci": [low, high],
           "achieved": ACHIEVED, "rows": rows,
           "resid_r2_ceiling": RHO_RESID, "resid_r2_ceiling_ci": list(RHO_CI)}
    path = ROOT / "data" / "model_runs" / "ceiling_arithmetic.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print(f"\n저장: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
