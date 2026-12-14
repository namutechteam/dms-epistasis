"""GB1 을 Tsuboyama 와 **같은 위치쌍 수**(665개)로 줄여 다시 잰다.

`range_matched_gb1.py` 의 대조군은 265쌍이었다 (거리 분포를 맞추느라 그 수가
묶였다). 넓힌 Tsuboyama 는 665쌍이므로 공정한 비교 상대는 665쌍짜리 GB1 이다.
거리는 전 범위에서 뽑는다 — 거리 범위가 깎은 몫은 0 을 배제하지 못했으므로.
"""
import importlib.util, json, numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location("rm", "scripts/range_matched_gb1.py")
rm = importlib.util.module_from_spec(spec); spec.loader.exec_module(rm)
rm.PARAMS["n_jobs"] = 4

table = pd.read_parquet("data/frozen/gb1_binding_frozen.parquet")
ids = table["pos_pair"].drop_duplicates().to_numpy()
scores = []
for seed in range(5):
    rng = np.random.default_rng(3000 + seed)
    pick = rng.choice(ids, 665, replace=False)
    scores.append(rm.evaluate(table[table["pos_pair"].isin(pick)],
                              f"GB1 665쌍 draw {seed}"))
values = np.array([s["mean"] for s in scores])
print(f"\nGB1 665쌍 (5회)  {values.mean():.4f} +- {values.std(ddof=1):.4f}"
      f"   평균의 표준오차 {values.std(ddof=1) / 5 ** .5:.4f}")
print(f"상한 0.809 대비  {values.mean() / 0.809:.1%}")
print(f"Tsuboyama 665쌍: base 13개 0.1108 (13.7%), full 57개 0.1592 (19.7%) — 도메인 분할")
json.dump({"draws": scores, "mean": float(values.mean()),
           "sd": float(values.std(ddof=1))},
          open("data/model_runs/gb1_665_pairs.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
