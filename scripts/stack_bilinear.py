"""이중선형 결합을 **특성으로** XGBoost 에 올린다.

`STAGE2.md`: 독립 모델로서 이중선형은 0.1939 로 기준선 0.3457 을 못 넘었다.
남은 질문 하나 — **결합 구조가 트리 모형에 정보를 더하는가.** 기준선을 넘기는
문제를 우회하고 그것만 검정한다.

누수를 막는 구조(중첩 교차검증):

    외부 fold k 마다
      train = fold != k 를 위치쌍 단위로 내부 4겹으로 다시 나눈다
      내부 fold j 마다: 내부-train 3겹으로 이중선형을 적합하고
        - 내부-val 행 -> 그 행의 특성값 (out-of-fold)
        - 외부-test 행 -> 따로 모아 4개 평균
      XGBoost(특성 113개 + nn) 를 train 으로 적합하고 test 로 평가

즉 어떤 행의 nn 특성값도 그 행을 본 신경망에서 나오지 않는다. 적합 20회.

하이퍼파라미터는 `STAGE2.md` 가 fold 1 의 내부 validation 으로 고른 값을 쓴다
(hidden 64, lr 1e-3, dropout 0.1, batch 1024). 여기서 다시 탐색하지 않는다 —
탐색하면 외부 test 가 선택에 섞일 경로가 생긴다.

실행: python scripts/stack_bilinear.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import (  # noqa: E402
    AMINO, BASELINE, CEILING, FROZEN, TARGET, build, make_model, standardise,
)

ROOT = Path(__file__).resolve().parent.parent
INNER = 4
MAX_EPOCHS, PATIENCE = 40, 5


def net_args(seed: int) -> argparse.Namespace:
    """`STAGE2.md` 가 고른 설정. 여기서 다시 탐색하지 않는다."""
    return argparse.Namespace(
        head="bilinear", hidden=64, lr=1e-3, dropout=0.1, batch=1024,
        no_symmetry=False, seed=seed,
    )


def fit_predict(
    data: dict[str, np.ndarray],
    fit_mask: np.ndarray,
    valid_mask: np.ndarray,
    predict_masks: list[np.ndarray],
    seed: int,
    threads: int = 4,
) -> tuple[list[np.ndarray], float, int]:
    """fit_mask 로 학습하고 predict_masks 각각에 대한 예측을 돌려준다."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    args = net_args(seed)

    def three(key: str) -> tuple[np.ndarray, ...]:
        return standardise(
            data[key][fit_mask], data[key][valid_mask],
            *[data[key][m] for m in predict_masks],
        )

    sa, sb, pr = three("site_a"), three("site_b"), three("pair")

    def pack(index: int, mask: np.ndarray):
        return (torch.from_numpy(sa[index]), torch.from_numpy(sb[index]),
                torch.from_numpy(pr[index]), torch.from_numpy(data["target"][mask]))

    xa, xb, xp, y = pack(0, fit_mask)
    w = torch.from_numpy(
        (data["weight"][fit_mask] / data["weight"][fit_mask].mean()).astype(np.float32)
    )
    va, vb, vp, vy = pack(1, valid_mask)

    model = make_model(xa.shape[1], xp.shape[1], args)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    huber = nn.HuberLoss(delta=1.0, reduction="none")

    def forward(a, b, p) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            return torch.cat([
                model(a[i:i + 8192], b[i:i + 8192], p[i:i + 8192])
                for i in range(0, len(a), 8192)
            ]).numpy()

    best, best_epoch, worse, best_state = -np.inf, 0, 0, None
    order = np.arange(len(xa))
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        rng.shuffle(order)
        for start in range(0, len(order), args.batch):
            index = torch.from_numpy(order[start:start + args.batch])
            optimiser.zero_grad()
            loss = (huber(model(xa[index], xb[index], xp[index]), y[index])
                    * w[index]).mean()
            loss.backward()
            optimiser.step()
        prediction = forward(va, vb, vp)
        truth = vy.numpy()
        score = 1.0 - float(np.mean((prediction - truth) ** 2)) / float(
            np.mean((truth - truth.mean()) ** 2))
        if score > best + 1e-5:
            best, best_epoch, worse = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            worse += 1
        if worse >= PATIENCE:
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    outputs = []
    for position in range(len(predict_masks)):
        index = 2 + position
        outputs.append(forward(torch.from_numpy(sa[index]),
                               torch.from_numpy(sb[index]),
                               torch.from_numpy(pr[index])))
    return outputs, best, best_epoch


def baseline_matrix() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """`baseline_frozen.py` 와 같은 특성 113개. 행 순서도 같은 parquet 이다."""
    table = pd.read_parquet(FROZEN)

    def onehot(column: str, prefix: str) -> pd.DataFrame:
        return pd.DataFrame(
            {f"{prefix}_{c}": (table[column] == c).astype(np.int8) for c in AMINO},
            index=table.index)

    blocks = [
        table[["d_ca", "d_min", "separation", "rsasa_a", "rsasa_b", "depth_a",
               "depth_b", "iface_a", "iface_b"]],
        onehot("aa_a", "ma"), onehot("aa_b", "mb"),
        onehot("wt_a", "wa"), onehot("wt_b", "wb"),
        table[[f"d{p}_{s}" for p in ("hydro", "volume", "charge")
               for s in ("a", "b")]],
        table[["f_a", "f_b"]],
        table[["additive_trait_folding", "additive_trait_binding"]],
        table[["foldx_a", "foldx_b"]].assign(
            foldx_sum=table["foldx_a"] + table["foldx_b"],
            foldx_max=table[["foldx_a", "foldx_b"]].max(axis=1)),
        table[["eve_a", "eve_b"]].assign(
            eve_sum=table["eve_a"] + table["eve_b"],
            eve_min=table[["eve_a", "eve_b"]].min(axis=1)),
        table[["cons_a", "cons_b", "freqmut_a", "freqmut_b",
               "freqwt_a", "freqwt_b"]],
    ]
    matrix = pd.concat(blocks, axis=1).reset_index(drop=True)
    return matrix, table["resid"].to_numpy(), table["fold"].to_numpy()


def xgb(matrix: pd.DataFrame, target: np.ndarray,
        train: np.ndarray, test: np.ndarray) -> tuple[float, np.ndarray]:
    """R² 와 test 행 예측을 함께 돌려준다 (bootstrap 재사용을 위해)."""
    model = XGBRegressor(
        n_estimators=400, max_depth=7, learning_rate=0.08, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, n_jobs=4, random_state=0,
        verbosity=0)
    model.fit(matrix[train], target[train])
    truth = target[test]
    prediction = model.predict(matrix[test])
    r2 = 1.0 - float(np.mean((truth - prediction) ** 2)) / float(
        np.mean((truth - truth.mean()) ** 2))
    return r2, prediction


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", default="1,2,3,4,5")
    parser.add_argument("--inner", type=int, default=INNER)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS,
                        help="연막 시험용. 판정 실행에서는 건드리지 않는다")
    options = parser.parse_args()
    globals()["MAX_EPOCHS"] = options.max_epochs
    outer_folds = [int(x) for x in options.folds.split(",")]

    data = build()
    matrix, target, fold = baseline_matrix()
    assert len(matrix) == len(data["target"])
    print(f"자료 {len(target):,}쌍, 기준선 특성 {matrix.shape[1]}개, "
          f"내부 {options.inner}겹 → 적합 {len(outer_folds) * options.inner}회\n")

    rows = []
    for outer in outer_folds:
        started = time.perf_counter()
        test_mask = fold == outer
        train_mask = ~test_mask
        feature = np.full(len(target), np.nan, dtype=np.float32)
        test_parts = []

        pairs = np.unique(data["pos_pair"][train_mask])
        np.random.default_rng(1000 + outer).shuffle(pairs)
        for j, held in enumerate(np.array_split(pairs, options.inner), start=1):
            target_mask = train_mask & np.isin(data["pos_pair"], held)
            rest = np.setdiff1d(pairs, held)
            # 조기종료용 slice 를 특성값 대상과 **따로** 뗀다. 같은 집합을 쓰면
            # 체크포인트가 그 행들의 정답으로 골라지므로, train 행의 특성값만
            # 낙관적으로 좋아지고 XGBoost 가 nn 을 과신한다.
            stop_pairs = rest[:max(len(rest) // 8, 1)]
            stop_mask = train_mask & np.isin(data["pos_pair"], stop_pairs)
            fit_mask = train_mask & ~target_mask & ~stop_mask
            (val_pred, test_pred), best, epoch = fit_predict(
                data, fit_mask, stop_mask, [target_mask, test_mask],
                seed=1000 + outer * 10 + j)
            feature[target_mask] = val_pred
            test_parts.append(test_pred)
            print(f"  fold {outer} 내부 {j}/{options.inner}: "
                  f"inner valid R² {best:+.4f} (epoch {epoch})", flush=True)

        feature[test_mask] = np.mean(test_parts, axis=0)
        assert np.isfinite(feature).all()

        truth = target[test_mask]
        variance = float(np.mean((truth - truth.mean()) ** 2))
        alone = 1.0 - float(np.mean((truth - feature[test_mask]) ** 2)) / variance
        correlation = float(np.corrcoef(feature[test_mask], truth)[0, 1])

        plain, plain_pred = xgb(matrix, target, train_mask, test_mask)
        stacked, stacked_pred = xgb(matrix.assign(nn=feature), target,
                                    train_mask, test_mask)
        # 대조군: nn 을 위치쌍 단위로 섞은 열. 같은 분포·같은 열 개수이지만
        # 어느 쌍의 값인지는 틀렸다. "열이 하나 늘어난 효과"의 크기를 준다.
        shuffled = feature.copy()
        generator = np.random.default_rng(7000 + outer)
        for part in (train_mask, test_mask):
            index = np.flatnonzero(part)
            shuffled[index] = feature[generator.permutation(index)]
        control, _ = xgb(matrix.assign(nn=shuffled), target,
                         train_mask, test_mask)
        # cluster bootstrap 을 나중에 돌릴 때 다시 적합하지 않도록 남긴다.
        store = ROOT / "data" / "model_runs"
        store.mkdir(exist_ok=True)
        np.save(store / f"stack_nn_fold{outer}.npy", feature)
        np.save(store / f"stack_pred_fold{outer}.npy", stacked_pred)
        np.save(store / f"stack_plain_fold{outer}.npy", plain_pred)
        elapsed = time.perf_counter() - started
        rows.append({"fold": outer, "plain": plain, "stacked": stacked,
                     "control": control, "nn_alone": alone,
                     "nn_corr": correlation, "seconds": elapsed})
        print(f"  fold {outer}: 기준선 {plain:+.4f} → +nn {stacked:+.4f} "
              f"({stacked - plain:+.4f}), 섞은 대조군 {control:+.4f} "
              f"({control - plain:+.4f})   nn 단독 {alone:+.4f}, "
              f"corr {correlation:+.3f}   [{elapsed:.0f}초]\n", flush=True)

    plain = float(np.mean([r["plain"] for r in rows]))
    stacked = float(np.mean([r["stacked"] for r in rows]))
    control = float(np.mean([r["control"] for r in rows]))
    sd = float(np.std([r["stacked"] for r in rows]))
    gain = stacked - plain
    net = stacked - control
    wins = sum(1 for r in rows if r["stacked"] > r["plain"])
    over = sum(1 for r in rows if r["stacked"] > r["control"])
    print(f"기준선 {plain:+.4f}   +nn {stacked:+.4f} ± {sd:.4f} ({gain:+.4f})   "
          f"섞은 대조군 {control:+.4f} ({control - plain:+.4f})")
    print(f"  nn − 대조군 {net:+.4f}  ← 결합 구조의 순 기여")
    print(f"  동결 기준선 {BASELINE:.4f}, 목표 {TARGET:.4f}, 상한 {CEILING:.3f}")
    print(f"  기준선 대비 {wins}/{len(rows)} 폴드, 대조군 대비 {over}/{len(rows)} 폴드")
    added = net > 0.005 and over >= len(rows) - 1
    print(f"\n판정: 결합 구조가 트리 모형에 정보를 "
          f"{'더한다' if added else '더하지 않는다'}.")

    out = ROOT / "data" / "model_runs"
    out.mkdir(exist_ok=True)
    (out / "stack_bilinear.json").write_text(
        json.dumps({"rows": rows, "plain": plain, "stacked": stacked,
                    "control": control, "gain": gain, "net": net, "sd": sd,
                    "inner": options.inner, "baseline": BASELINE},
                   ensure_ascii=False, indent=1),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
