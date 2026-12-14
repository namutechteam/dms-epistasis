"""MoCHI 를 **쌍 커플링 항 포함**으로 다시 적합한 대조군.

리뷰가 짚은 가장 큰 취약점이다. 현재 방어는 "발표된 적합에 쌍별 커플링 계수가
없었다" 는 **사실 서술**이고 그것은 맞다. 그러나 "켜고 다시 적합하면 당신의
이득이 그대로 흡수되는 것 아닌가" 는 다른 질문이고, 답할 자료가 없었다.

## 재적합이 가능한 근거

MoCHI 3상태 모형의 사상을 **정확히** 복원했다. 동결 표의 두 잠재형질에서

    p_bound = 1 / (1 + exp(ΔG_b) · (1 + exp(ΔG_f)))
    fitness = 7.4526753356 · p_bound − 5.3425049744

로 발표된 `predicted_fitness` 가 **R² = 1.000000000000**, 최대 절대오차
9.1e-07 로 재현된다. 그러므로 같은 물리식에 항을 더해 다시 적합할 수 있다.

## 더하는 항

    ΔG_f(v) = θ_f[WT] + Σ_s θ_f[s]  + c_f[위치쌍]
    ΔG_b(v) = θ_b[WT] + Σ_s θ_b[s]  + c_b[위치쌍]

커플링은 **위치쌍 단위**(1,485 × 2)다. 돌연변이쌍 단위로 두면 이중변이체마다
계수가 하나씩 생겨 포화되고(494,487개) 적합이 무의미해진다. 위치쌍 단위가
식별 가능한 것 중 가장 강한 형태다.

## 세 가지로 평가한다

| | 커플링 | 적합 자료 | 묻는 것 |
|---|---|---|---|
| A | 없음 | 전체 | 재적합 자체가 발표 모형을 재현하는가 |
| B | 있음 | 전체 | **in-sample** 에서 얼마나 흡수되는가 |
| C | 있음 | 학습 위치쌍만 | **보지 못한 위치쌍**에서 얼마나 남는가 |

C 가 핵심이다. 커플링은 위치쌍마다 따로 있는 모수이므로 **학습에서 보지 못한
위치쌍에는 추정값이 없다.** 우리 예측기는 구조·물성에서 보지 못한 쌍으로
일반화하지만 커플링은 원리적으로 그럴 수 없다. 두 값이 갈리면 그것이 답이다.

B 가 크게 오르는 것은 반증이 아니라 **예상되는 결과**다. ε 는 위치쌍마다
정의되므로 위치쌍 모수를 자유롭게 두면 흡수되는 것이 당연하다. 그 사실을
숨기지 않고 함께 보고한다.

실행: python scripts/mochi_coupling.py [--epochs 3000] [--l1 0.0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "model_runs"
#: 동결 표의 `predicted_fitness` 에서 역산한 값 (R² = 1.000000000000)
SCALE, SHIFT = 7.4526753356, -5.3425049744


def thermodynamic(folding: torch.Tensor, binding: torch.Tensor) -> torch.Tensor:
    """3상태 모형. exp 가 넘치지 않도록 log 공간에서 계산한다."""
    # 1 + exp(f) = exp(softplus(f)),  분모 = 1 + exp(b + softplus(f))
    inner = binding + torch.nn.functional.softplus(folding)
    p_bound = torch.sigmoid(-inner)
    return SCALE * p_bound + SHIFT


def build(table: pd.DataFrame):
    """단일변이 색인과 위치쌍 색인을 만든다."""
    singles = pd.unique(pd.concat([
        table["pos_a"].astype(str) + "_" + table["aa_a"],
        table["pos_b"].astype(str) + "_" + table["aa_b"]]))
    index = {name: i for i, name in enumerate(sorted(singles))}
    a = table["pos_a"].astype(str).add("_").add(table["aa_a"]).map(index)
    b = table["pos_b"].astype(str).add("_").add(table["aa_b"]).map(index)
    pairs = {p: i for i, p in enumerate(sorted(table["pos_pair"].unique()))}
    return (torch.tensor(a.to_numpy(), dtype=torch.long),
            torch.tensor(b.to_numpy(), dtype=torch.long),
            torch.tensor(table["pos_pair"].map(pairs).to_numpy(),
                         dtype=torch.long),
            len(index), len(pairs))


class Model(torch.nn.Module):
    def __init__(self, n_singles: int, n_pairs: int, coupling: bool):
        super().__init__()
        self.wt = torch.nn.Parameter(torch.zeros(2))
        self.single = torch.nn.Parameter(torch.zeros(n_singles, 2))
        self.coupling = (torch.nn.Parameter(torch.zeros(n_pairs, 2))
                         if coupling else None)

    def traits(self, a, b, pair):
        value = self.wt + self.single[a] + self.single[b]
        if self.coupling is not None:
            value = value + self.coupling[pair]
        return value[:, 0], value[:, 1]

    def forward(self, a, b, pair):
        return thermodynamic(*self.traits(a, b, pair))


def fit(model, a, b, pair, target, weight, mask, epochs, l1, label):
    """`mask` 인 행만으로 적합한다. 가중은 1/σ² (DiMSum 관례)."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    a_t, b_t, p_t = a[mask], b[mask], pair[mask]
    y, w = target[mask], weight[mask]
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = (w * (model(a_t, b_t, p_t) - y) ** 2).mean()
        if l1 and model.coupling is not None:
            loss = loss + l1 * model.coupling.abs().mean()
        loss.backward()
        optimizer.step()
        schedule.step()
        if epoch % 500 == 0 or epoch == epochs - 1:
            print(f"    {label} epoch {epoch:>5}  가중손실 {loss.item():.6f}",
                  flush=True)
    return model


def epsilon_explained(prediction: np.ndarray, table: pd.DataFrame) -> float:
    """ε 분산 중 모형이 설명하는 비율 — **본문과 같은 정의**.

    분자는 잔차의 분산이 아니라 **평균제곱**이다. 치우친 예측기는 그 치우침
    만큼 벌점을 받는다 (ε̂ = 0 이 0 이 아니라 −0.0205 인 이유). 분산을 쓰면
    모든 값이 0.0005 안팎 높게 나오고 본문과 어긋난다.
    """
    eps = table["eps_hat"].to_numpy()
    additive = table["f_additive"].to_numpy()
    residual = eps - (prediction - additive)
    return 1.0 - float(np.mean(residual ** 2)) / float(np.var(eps))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--l1", type=float, default=0.0,
                        help="커플링에 주는 L1 벌점 (MoCHI 는 sparse 적합이다)")
    parser.add_argument("--tag", default="", help="출력 파일 이름에 붙일 꼬리표")
    options = parser.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(4)
    table = pd.read_parquet(ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet")
    print(f"동결 자료 {len(table):,}쌍, 위치쌍 {table['pos_pair'].nunique():,}개")

    # --- 사상 검산: 발표 예측이 물리식으로 재현되는가
    traits = (torch.tensor(table["additive_trait_folding"].to_numpy()),
              torch.tensor(table["additive_trait_binding"].to_numpy()))
    rebuilt = thermodynamic(*traits).numpy()
    published = table["predicted_fitness"].to_numpy()
    error = float(np.abs(rebuilt - published).max())
    print(f"사상 검산: 발표 예측 재현 최대오차 {error:.2e}", end="  ")
    assert error < 1e-5, "3상태 사상이 재현되지 않습니다 — 상수를 확인하세요"
    print("통과")
    print(f"  발표 모형의 ε 설명 {epsilon_explained(published, table):+.4f}")

    a, b, pair, n_singles, n_pairs = build(table)
    print(f"  단일변이 {n_singles:,}개, 위치쌍 {n_pairs:,}개")
    target = torch.tensor(table["observed_fitness"].to_numpy())
    sigma = torch.tensor(table["sigma_double"].to_numpy())
    weight = 1.0 / sigma.clamp(min=1e-3) ** 2
    weight = weight / weight.mean()
    fold = table["fold"].to_numpy()
    everything = torch.ones(len(table), dtype=torch.bool)

    results = {}

    # --- A. 커플링 없이 다시 적합 — 재적합 절차 자체의 확인
    print(f"\n{'=' * 70}\nA. 커플링 없음, 전체 자료\n{'=' * 70}")
    plain = fit(Model(n_singles, n_pairs, False), a, b, pair, target, weight,
                everything, options.epochs, 0.0, "A")
    with torch.no_grad():
        prediction_a = plain(a, b, pair).numpy()
    np.save(RUNS / f"mochi_coupling{options.tag}_A.npy", prediction_a)
    value = epsilon_explained(prediction_a, table)
    results["A_no_coupling"] = value
    print(f"  ε 설명 {value:+.4f}  (발표 모형 "
          f"{epsilon_explained(published, table):+.4f})")

    # --- B. 커플링 포함, 전체 자료 (in-sample)
    print(f"\n{'=' * 70}\nB. 커플링 포함, 전체 자료 — in-sample\n{'=' * 70}")
    full = fit(Model(n_singles, n_pairs, True), a, b, pair, target, weight,
               everything, options.epochs, options.l1, "B")
    with torch.no_grad():
        prediction_b = full(a, b, pair).numpy()
    np.save(RUNS / f"mochi_coupling{options.tag}_B.npy", prediction_b)
    value = epsilon_explained(prediction_b, table)
    results["B_coupling_insample"] = value
    print(f"  ε 설명 {value:+.4f}")

    # --- C. 커플링 포함, 학습 위치쌍만 — 보지 못한 쌍에서 평가
    print(f"\n{'=' * 70}\nC. 커플링 포함, 위치쌍 5겹 — 보지 못한 쌍\n{'=' * 70}")
    prediction = np.full(len(table), np.nan)
    for value_fold in sorted(np.unique(fold)):
        test = torch.tensor(fold == value_fold)
        train = ~test
        model = fit(Model(n_singles, n_pairs, True), a, b, pair, target,
                    weight, train, options.epochs, options.l1,
                    f"C fold {value_fold}")
        # 보지 못한 위치쌍의 커플링은 추정값이 없다 — 0 으로 둔다.
        with torch.no_grad():
            held = torch.unique(pair[test])
            model.coupling[held] = 0.0
            prediction[test.numpy()] = model(a[test], b[test],
                                             pair[test]).numpy()
    assert np.isfinite(prediction).all()
    np.save(RUNS / f"mochi_coupling{options.tag}_C.npy", prediction)
    results["C_coupling_heldout"] = epsilon_explained(prediction, table)
    print(f"\n  ε 설명 {results['C_coupling_heldout']:+.4f}")

    # --- 정리
    base = epsilon_explained(published, table)
    print(f"\n{'=' * 70}\n정리\n{'=' * 70}")
    rows = [
        ("발표된 MoCHI (커플링 없음)", base),
        ("A. 재적합, 커플링 없음", results["A_no_coupling"]),
        ("B. 재적합 + 커플링, in-sample", results["B_coupling_insample"]),
        ("C. 재적합 + 커플링, 보지 못한 위치쌍", results["C_coupling_heldout"]),
        ("우리 잔차 모형 (기준선)", 0.8767),
        ("우리 잔차 모형 (적층)", 0.8842),
    ]
    print(f"  {'구성':<40}{'ε 설명':>10}{'발표 대비':>11}")
    for label, score in rows:
        print(f"  {label:<40}{score:>10.4f}{score - base:>+11.4f}")

    results["published"] = base
    results["epochs"] = options.epochs
    results["l1"] = options.l1
    with torch.no_grad():
        results["coupling_abs_mean"] = float(full.coupling.abs().mean())
        results["coupling_abs_max"] = float(full.coupling.abs().max())
    print(f"  적합된 커플링 크기: 평균 |c| {results['coupling_abs_mean']:.4f}, "
          f"최대 {results['coupling_abs_max']:.4f}")

    out = RUNS / f"mochi_coupling{options.tag}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
