# scripts/experiment_form3.py — walk-forward + блочный бутстрап по неделям для A / G / H.
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(7)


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
for c in ("win_e5", "gd_e5", "win_e10", "gd_e10"):
  f[f"diff_{c}"] = f["game_id"].map(hh[c]) - f["game_id"].map(aa[c])
f["prior_min"] = np.minimum(f["game_id"].map(hh["prior"]), f["game_id"].map(aa["prior"]))
f = f[f.target_home_win.notna() & (f.prior_min >= 3)].sort_values("date").reset_index(drop=True)

E5 = ["diff_win_e5", "diff_gd_e5"]
variants = {"A baseline": ([], None), "G +ewm5+ewm10": (E5 + ["diff_win_e10", "diff_gd_e10"], None),
            "H ewm5+rec180": (E5, 180.0)}
folds = [("2025-11-01", "2026-01-01"), ("2026-01-01", "2026-05-01"),
         ("2026-10-01", "2026-11-01"), ("2026-11-01", "2026-12-22")]

pooled = []
fold_rows = []
for start, end in folds:
  s, e = pd.Timestamp(start), pd.Timestamp(end)
  tr = f[f.date < s]
  te = f[(f.date >= s) & (f.date < e)]
  if len(tr) < 300 or len(te) < 40:
    print(f"пропуск {start}..{end}: train={len(tr)} test={len(te)}")
    continue
  y = te.target_home_win.astype(int).to_numpy()
  preds = {}
  for name, (extra, tau) in variants.items():
    cols = [c for c in base_cols + extra if c in f.columns]
    sc = StandardScaler().fit(tr[cols].fillna(0))
    Xtr, Xte = sc.transform(tr[cols].fillna(0)), sc.transform(te[cols].fillna(0))
    m = CalibratedClassifierCV(LogisticRegression(max_iter=1000, random_state=42), cv=5, method="sigmoid")
    if tau:
      w = np.exp(-(tr.date.max() - tr.date).dt.days.to_numpy() / tau)
      m.fit(Xtr, tr.target_home_win.astype(int), sample_weight=w)
    else:
      m.fit(Xtr, tr.target_home_win.astype(int))
    preds[name] = m.predict_proba(Xte)[:, 1]
  row = {"fold": f"{start}..{end}", "n": len(te)}
  for name, p in preds.items():
    row[name] = round(log_loss(y, p), 4)
  fold_rows.append(row)
  pooled.append(pd.DataFrame({"date": te.date.to_numpy(), "week": te.date.dt.to_period("W").astype(str).to_numpy(),
                              "y": y, **{k: v for k, v in preds.items()}}))

print(pd.DataFrame(fold_rows).to_string(index=False))
P = pd.concat(pooled, ignore_index=True)
y = P["y"].to_numpy()
weeks = P["week"].to_numpy()
uw = np.unique(weeks)
idx_by_week = {w: np.flatnonzero(weeks == w) for w in uw}

rows = []
base_ll = per_ll(P["A baseline"].to_numpy(), y)
for name in variants:
  p = P[name].to_numpy()
  d = per_ll(p, y) - base_ll
  boots = []
  for _ in range(2000):
    pick = RNG.choice(uw, size=len(uw), replace=True)
    sel = np.concatenate([idx_by_week[w] for w in pick])
    boots.append(d[sel].mean())
  lo, hi = np.percentile(boots, [2.5, 97.5])
  wins = sum(1 for r in fold_rows if r[name] < r["A baseline"])
  rows.append({"variant": name, "logloss": round(log_loss(y, p), 4),
               "brier": round(brier_score_loss(y, p), 4),
               "acc": round(accuracy_score(y, (p >= .5).astype(int)), 3),
               "folds_won": f"{wins}/{len(fold_rows)}",
               "d_logloss": round(float(d.mean()), 4),
               "ci95_block": f"[{lo:+.4f}, {hi:+.4f}]",
               "adopt": "да" if hi < 0 and wins >= len(fold_rows) - 1 else "нет"})
print(f"\npooled n={len(P)}")
print(pd.DataFrame(rows).to_string(index=False))