# scripts/walkforward_form.py — честная проверка A (baseline) против G (+ewm5+ewm10).
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(42)


def season_of(ts):
  return ts.year + 1 if ts.month >= 7 else ts.year


def per_ll(p, y):
  p = np.clip(p, 1e-6, 1 - 1e-6)
  return -(y * np.log(p) + (1 - y) * np.log(1 - p))


g = pd.read_csv(ROOT / "data" / "processed" / "games.csv", parse_dates=["start_at_utc"])
f = pd.read_csv(ROOT / "data" / "features" / "matches.csv", parse_dates=["date"])
base_cols = list(joblib.load(ROOT / "models" / "home_win.joblib")["cols"])

fin = g[g.state == "finished"].dropna(subset=["score_h", "score_a"]).sort_values("start_at_utc")
recs = []
for r in fin.itertuples(index=False):
  recs.append((r.home_team, r.start_at_utc, int(r.game_id), r.score_h, r.score_a, 1))
  recs.append((r.away_team, r.start_at_utc, int(r.game_id), r.score_a, r.score_h, 0))
h = pd.DataFrame(recs, columns=["team", "ts", "game_id", "gf", "ga", "is_home"])
h["win"] = (h.gf > h.ga).astype(float)
h["gd"] = h.gf - h.ga
h = h.sort_values(["team", "ts"]).reset_index(drop=True)
grp = h.groupby("team", sort=False)
h["prior"] = grp.cumcount()
for hl in (5, 10):
  h[f"win_e{hl}"] = grp["win"].transform(lambda s: s.shift(1).ewm(halflife=hl, adjust=False, min_periods=2).mean())
  h[f"gd_e{hl}"] = grp["gd"].transform(lambda s: s.shift(1).ewm(halflife=hl, adjust=False, min_periods=2).mean())
hh, aa = h[h.is_home == 1].set_index("game_id"), h[h.is_home == 0].set_index("game_id")
extra = []
for c in ("win_e5", "gd_e5", "win_e10", "gd_e10"):
  f[f"diff_{c}"] = f["game_id"].map(hh[c]) - f["game_id"].map(aa[c])
  extra.append(f"diff_{c}")
f["prior_min"] = np.minimum(f["game_id"].map(hh["prior"]), f["game_id"].map(aa["prior"]))
f["season_end"] = pd.to_datetime(f["date"]).apply(season_of)
f = f[f.target_home_win.notna() & (f.prior_min >= 3)].sort_values("date").reset_index(drop=True)

hist = f[f.season_end.isin([2025, 2026])]
cur = f[f.season_end == 2027].reset_index(drop=True)
folds = np.array_split(np.arange(len(cur)), 4)
variants = {"A baseline": base_cols, "G +ewm5+ewm10": base_cols + extra}
oof = {k: np.zeros(len(cur)) for k in variants}
fold_rows = []

for k, idx in enumerate(folds, 1):
  train = pd.concat([hist, cur.iloc[:idx[0]]])
  test = cur.iloc[idx]
  y = test.target_home_win.astype(int).to_numpy()
  for name, cols in variants.items():
    cols = [c for c in cols if c in f.columns]
    sc = StandardScaler().fit(train[cols].fillna(0))
    model = CalibratedClassifierCV(LogisticRegression(max_iter=1000, random_state=42), cv=5, method="sigmoid")
    model.fit(sc.transform(train[cols].fillna(0)), train.target_home_win.astype(int))
    p = model.predict_proba(sc.transform(test[cols].fillna(0)))[:, 1]
    oof[name][idx] = p
  fold_rows.append({"fold": k, "n": len(idx),
                    "ll_A": round(log_loss(y, oof["A baseline"][idx]), 4),
                    "ll_G": round(log_loss(y, oof["G +ewm5+ewm10"][idx]), 4),
                    "delta": round(log_loss(y, oof["G +ewm5+ewm10"][idx]) - log_loss(y, oof["A baseline"][idx]), 4)})

y = cur.target_home_win.astype(int).to_numpy()
d = per_ll(oof["G +ewm5+ewm10"], y) - per_ll(oof["A baseline"], y)
dist = d[RNG.integers(0, len(y), size=(4000, len(y)))].mean(axis=1)
print(pd.DataFrame(fold_rows).to_string(index=False))
for name in variants:
  print(f"{name}: logloss={log_loss(y, oof[name]):.4f} acc={accuracy_score(y, (oof[name] >= .5).astype(int)):.3f}")
print(f"delta(G-A)={d.mean():+.4f} ci95=[{np.percentile(dist, 2.5):+.4f}, {np.percentile(dist, 97.5):+.4f}]")
print("внедряем G" if np.percentile(dist, 97.5) < 0 else "оставляем baseline")