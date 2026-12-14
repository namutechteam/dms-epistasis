"""단계 1·2 모델 — 대칭 자리 인코더 + (연결 MLP | 거리 변조 이중선형).

`DESIGN.md` 의 구조를 그대로 구현한다. 한 파일에 두 머리를 모두 두는 이유는
제거 실험이 **같은 코드 경로**를 타야 비교가 성립하기 때문이다.

핵심 성질 — **교환 대칭이 구성으로 성립한다.** 두 자리를 같은 가중치의 인코더로
보내고, 합치는 연산을 대칭 함수만으로 둔다:

- MLP 머리: ``[h_A + h_B, |h_A − h_B|, h_A ⊙ h_B]`` — 세 항 모두 교환 불변
- 이중선형 머리: ``h_Aᵀ M_sym h_B``, ``M_sym = ½(M + Mᵀ)``

``--no-symmetry`` 를 주면 정렬된 순서로 ``[h_A, h_B]`` 를 연결한다(제거 실험).

위치 인덱스는 입력에 **넣지 않는다** — 위치쌍 lookup 이 pair 분할에서 0 으로
붕괴한 측정(`CEILING_06.md`) 때문이다. ``--position-embedding`` 으로 넣어 보는
것은 그 원칙을 검증하는 제거 실험이다(나빠져야 원칙이 맞다).

실행 예:
  python scripts/model.py --head mlp --folds 1          # 연막 시험
  python scripts/model.py --head bilinear --folds 1,2,3,4,5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "data" / "frozen" / "gb1_binding_frozen.parquet"
AMINO = "ACDEFGHIKLMNPQRSTVWY"
BASELINE = 0.3457  # 동결 분할에서 재현한 기준선
CEILING = 0.822
TARGET = 0.4624

#: 자리별 수치 특성 (양쪽에 같은 의미로 존재해야 한다)
SITE_NUMERIC = [
    "f_{s}", "sigma_{s}", "rsasa_{s}", "depth_{s}", "iface_{s}", "foldx_{s}",
    "eve_{s}", "cons_{s}", "freqmut_{s}", "freqwt_{s}",
    "dhydro_{s}", "dvolume_{s}", "dcharge_{s}",
]
#: 쌍 수준 특성
PAIR_NUMERIC = ["d_ca", "d_min", "separation",
                "additive_trait_folding", "additive_trait_binding"]


def site_matrix(table: pd.DataFrame, side: str) -> np.ndarray:
    numeric = np.column_stack(
        [table[name.format(s=side)].to_numpy(dtype=np.float32) for name in SITE_NUMERIC]
    )
    mutant = np.column_stack(
        [(table[f"aa_{side}"] == c).to_numpy(dtype=np.float32) for c in AMINO]
    )
    wild = np.column_stack(
        [(table[f"wt_{side}"] == c).to_numpy(dtype=np.float32) for c in AMINO]
    )
    return np.concatenate([numeric, mutant, wild], axis=1)


def build() -> dict[str, np.ndarray]:
    table = pd.read_parquet(FROZEN)
    return {
        "site_a": site_matrix(table, "a"),
        "site_b": site_matrix(table, "b"),
        "pair": np.column_stack(
            [table[c].to_numpy(dtype=np.float32) for c in PAIR_NUMERIC]
        ),
        "target": table["resid"].to_numpy(dtype=np.float32),
        "weight": (1.0 / np.maximum(table["var_pair"].to_numpy(dtype=np.float32), 1e-3)),
        "fold": table["fold"].to_numpy(),
        "pos_pair": table["pos_pair"].to_numpy(),
    }


def standardise(
    train: np.ndarray, *others: np.ndarray
) -> tuple[np.ndarray, ...]:
    """train 통계로만 결측 대치·표준화한다 (test 정보를 쓰지 않는다)."""
    median = np.nanmedian(train, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    filled = np.where(np.isfinite(train), train, median)
    mean = filled.mean(axis=0)
    sd = filled.std(axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    out = [((filled - mean) / sd).astype(np.float32)]
    for other in others:
        value = np.where(np.isfinite(other), other, median)
        out.append(((value - mean) / sd).astype(np.float32))
    return tuple(out)


def make_model(site_dim: int, pair_dim: int, args) -> object:
    import torch
    from torch import nn

    hidden = args.hidden

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(site_dim, hidden), nn.ReLU(), nn.Dropout(args.dropout),
                nn.Linear(hidden, hidden), nn.ReLU(),
            )
            self.pair_encoder = nn.Sequential(
                nn.Linear(pair_dim, hidden), nn.ReLU(),
            )
            if args.head == "bilinear":
                # 쌍 특성 -> 결합 행렬. 대칭화는 forward 에서 한다.
                self.coupling = nn.Linear(hidden, hidden * hidden)
                self.scalar = nn.Linear(hidden, 1)
            else:
                width = (2 * hidden if args.no_symmetry else 3 * hidden) + hidden
                self.head = nn.Sequential(
                    nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(args.dropout),
                    nn.Linear(hidden, 1),
                )

        def forward(self, site_a, site_b, pair):
            ha = self.encoder(site_a)
            hb = self.encoder(site_b)
            hp = self.pair_encoder(pair)
            if args.head == "bilinear":
                matrix = self.coupling(hp).view(-1, hidden, hidden)
                if not args.no_symmetry:
                    matrix = 0.5 * (matrix + matrix.transpose(1, 2))
                value = torch.einsum("bi,bij,bj->b", ha, matrix, hb)
                return value + self.scalar(hp).squeeze(-1)
            if args.no_symmetry:
                combined = torch.cat([ha, hb, hp], dim=1)
            else:
                combined = torch.cat(
                    [ha + hb, (ha - hb).abs(), ha * hb, hp], dim=1
                )
            return self.head(combined).squeeze(-1)

    return Model()


def run_fold(data: dict[str, np.ndarray], fold: int, args) -> dict[str, float]:
    import torch
    from torch import nn

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)

    test_mask = data["fold"] == fold
    train_mask = ~test_mask
    # train 안에서 위치쌍 단위로 조기종료용 validation 을 뗀다 (test 는 건드리지 않는다)
    train_pairs = np.unique(data["pos_pair"][train_mask])
    rng.shuffle(train_pairs)
    n_valid = max(int(len(train_pairs) * args.valid_fraction), 1)
    valid_pairs = set(train_pairs[:n_valid].tolist())
    valid_mask = train_mask & np.isin(data["pos_pair"], list(valid_pairs))
    fit_mask = train_mask & ~valid_mask

    site_a_fit, site_a_valid, site_a_test = standardise(
        data["site_a"][fit_mask], data["site_a"][valid_mask], data["site_a"][test_mask]
    )
    site_b_fit, site_b_valid, site_b_test = standardise(
        data["site_b"][fit_mask], data["site_b"][valid_mask], data["site_b"][test_mask]
    )
    pair_fit, pair_valid, pair_test = standardise(
        data["pair"][fit_mask], data["pair"][valid_mask], data["pair"][test_mask]
    )

    def tensors(a, b, p, mask):
        return (
            torch.from_numpy(a), torch.from_numpy(b), torch.from_numpy(p),
            torch.from_numpy(data["target"][mask]),
            torch.from_numpy(
                data["weight"][mask] / data["weight"][mask].mean()
                if not args.no_sigma_weight
                else np.ones(int(mask.sum()), dtype=np.float32)
            ),
        )

    xa, xb, xp, y, w = tensors(site_a_fit, site_b_fit, pair_fit, fit_mask)
    va, vb, vp, vy, vw = tensors(site_a_valid, site_b_valid, pair_valid, valid_mask)
    ta, tb, tp, ty, _ = tensors(site_a_test, site_b_test, pair_test, test_mask)

    model = make_model(xa.shape[1], xp.shape[1], args)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    huber = nn.HuberLoss(delta=1.0, reduction="none")

    def evaluate(a, b, p, truth) -> float:
        model.eval()
        with torch.no_grad():
            prediction = torch.cat(
                [
                    model(a[i : i + 8192], b[i : i + 8192], p[i : i + 8192])
                    for i in range(0, len(a), 8192)
                ]
            ).numpy()
        residual = prediction - truth.numpy()
        var = float(np.mean((truth.numpy() - truth.numpy().mean()) ** 2))
        return 1.0 - float(np.mean(residual**2)) / var

    best, best_epoch, worse, best_state = -np.inf, 0, 0, None
    started = time.perf_counter()
    order = np.arange(len(xa))
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        rng.shuffle(order)
        for start in range(0, len(order), args.batch):
            index = torch.from_numpy(order[start : start + args.batch])
            optimiser.zero_grad()
            prediction = model(xa[index], xb[index], xp[index])
            loss = (huber(prediction, y[index]) * w[index]).mean()
            loss.backward()
            optimiser.step()
        score = evaluate(va, vb, vp, vy)
        if score > best + 1e-5:
            best, best_epoch, worse = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            worse += 1
        if args.verbose:
            print(f"    epoch {epoch}: valid R² {score:+.4f}", flush=True)
        if worse >= args.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    test_r2 = evaluate(ta, tb, tp, ty)
    return {
        "fold": fold, "valid_r2": best, "best_epoch": best_epoch,
        "test_r2": test_r2, "seconds": time.perf_counter() - started,
        "n_test": int(test_mask.sum()),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", choices=["mlp", "bilinear"], default="mlp")
    parser.add_argument("--folds", default="1")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--valid-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-symmetry", action="store_true")
    parser.add_argument("--no-sigma-weight", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    data = build()
    print(f"자료 {len(data['target']):,}쌍, 자리 특성 {data['site_a'].shape[1]}개, "
          f"쌍 특성 {data['pair'].shape[1]}개")
    print(f"머리 {args.head}, 대칭 {'없음' if args.no_symmetry else '구성으로 보장'}, "
          f"σ 역가중 {'없음' if args.no_sigma_weight else '사용'}, seed {args.seed}")

    results = []
    for fold in [int(f) for f in args.folds.split(",")]:
        result = run_fold(data, fold, args)
        results.append(result)
        print(f"  fold {fold}: test R² {result['test_r2']:+.4f} "
              f"(valid {result['valid_r2']:+.4f}, 최적 epoch {result['best_epoch']}, "
              f"{result['seconds']:.0f}초, 파라미터 {result['n_parameters']:,})",
              flush=True)

    scores = [r["test_r2"] for r in results]
    mean, sd = float(np.mean(scores)), float(np.std(scores))
    print(f"\ntest R² {mean:+.4f} ± {sd:.4f}  (fold {len(scores)}개)")
    print(f"  기준선 {BASELINE:.4f} 대비 {mean - BASELINE:+.4f}")
    print(f"  상한 {CEILING:.3f} 의 {mean / CEILING * 100:.1f}%, 목표 {TARGET:.4f}")

    name = args.tag or f"{args.head}{'_nosym' if args.no_symmetry else ''}"
    out = ROOT / "data" / "model_runs"
    out.mkdir(exist_ok=True)
    (out / f"{name}_seed{args.seed}.json").write_text(
        json.dumps({"args": vars(args), "results": results, "mean": mean, "sd": sd},
                   ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
