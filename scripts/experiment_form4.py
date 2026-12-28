# scripts/experiment_form4.py — отдых/B2B как новый сигнал + бенчмарк против линии БК.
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
sys.path.insert(0, str(ROOT / "scripts"))
from value_engine import implied_probs, ml_from_three_way  # noqa: E402

RNG = np.random.default_rng(11)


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
h["rest"] = grp["ts"].transform(lambda s: s.diff().dt.total_seconds() / 86400.0)
h["b2b"] = (h["rest"] <= 1.5).astype(float)
h["g7"] = grp["ts"].transform(lambda s: s.apply(lambda t: int(((s < t) & (s >= t - pd.Timedelta(days=7))).sum())))
for hl in (5, 10):
  h[f"win_e{hl}"] = grp["win"].transform(lambda s: s.shift(1).ewm(halflife=hl, adjust=False, min_periods=2).mean())
  h[f"gd_e{hl}"] = grp["gd"].transform(lambda s: s.shift(1).ewm(halflife=hl, adjust=False, min_periods=2).mean())

hh, aa = h[h.is_home == 1].set_index("game_id"), h[h.is_home == 0].set_index("game_id")
for c in ("rest", "b2b", "g7", "win_e5", "gd_e5", "win_e10", "gd_e10"):
  f[f"diff_{c}"] = f["game_id"].map(hh[c]) - f["game_id"].map(aa[c])
f["prior_min"] = np.minimum(f["game_id"].map(hh["prior"]), f["game_id"].map(aa["prior"]))
f = f[f.target_home_win.notna() & (f.prior_min >= 3)].sort_values("date").reset_index(drop=True)

odds = pd.read_csv(ROOT / "data" / "processed" / "prematch_odds.csv")
lines = {int(r.game_id): (r.home_win_odds, r.draw_odds, r.away_win_odds) for r in odds.itertuples(index=False)}
K_OT = 0.5
if {"went_ot", "went_so", "home_win"} <= set(g.columns):
  ot = g[((g.went_ot == 1) | (g.went_so == 1)) & g.home_win.notna()]
  if len(ot):
    K_OT = float(ot.home_win.mean())

REST = ["diff_rest", "diff_b2b", "diff_g7"]
EWM = ["diff_win_e5", "diff_gd_e5", "diff_win_e10", "diff_gd_e10"]
variants = {"A baseline": [], "R +rest/b2b": REST, "RG +rest+ewm": REST + EWM}
folds = [("2025-11-01", "2026-01-01"), ("2026-01-01", "2026-05-01"),
         ("2026-10-01", "2026-11-01"), ("2026-11-01", "2026-12-22")]

pooled, fold_rows = [], []
for start, end in folds:
  s, e = pd.Timestamp(start), pd.Timestamp(end)
  tr, te = f[f.date < s], f[(f.date >= s) & (f.date < e)]
  if len(tr) < 300 or len(te) < 40:
    continue
  y = te.target_home_win.astype(int).to_numpy()
  preds = {}
  for name, extra in variants.items():
    cols = [c for c in base_cols + extra if c in f.columns]
    sc = StandardScaler().fit(tr[cols].fillna(0))
    m = CalibratedClassifierCV(LogisticRegression(max_iter=1000, random_state=42), cv=5, method="sigmoid")
    m.fit(sc.transform(tr[cols].fillna(0)), tr.target_home_win.astype(int))
    preds[name] = m.predict_proba(sc.transform(te[cols].fillna(0)))[:, 1]
  row = {"fold": f"{start}..{end}", "n": len(te)}
  for name, p in preds.items():
    row[name] = round(log_loss(y, p), 4)
  fold_rows.append(row)
  pooled.append(pd.DataFrame({"week": te.date.dt.to_period("W").astype(str).to_numpy(),
                              "gid": te.game_id.to_numpy(), "y": y, **preds}))

print(pd.DataFrame(fold_rows).to_string(index=False))
P = pd.concat(pooled, ignore_index=True)
y = P.y.to_numpy()
weeks = P.week.to_numpy()
uw = np.unique(weeks)
idx = {w: np.flatnonzero(weeks == w) for w in uw}
base_ll = per_ll(P["A baseline"].to_numpy(), y)

rows = []
for name in variants:
  p = P[name].to_numpy()
  d = per_ll(p, y) - base_ll
  boots = [d[np.concatenate([idx[w] for w in RNG.choice(uw, len(uw), replace=True)])].mean() for _ in range(2000)]
  lo, hi = np.percentile(boots, [2.5, 97.5])
  wins = sum(1 for r in fold_rows if r[name] < r["A baseline"])
  rows.append({"variant": name, "logloss": round(log_loss(y, p), 4),
               "brier": round(brier_score_loss(y, p), 4),
               "acc": round(accuracy_score(y, (p >= .5).astype(int)), 3),
               "folds_won": f"{wins}/{len(fold_rows)}", "d_logloss": round(float(d.mean()), 4),
               "ci95_block": f"[{lo:+.4f}, {hi:+.4f}]",
               "adopt": "да" if hi < 0 and wins >= len(fold_rows) - 1 else "нет"})
print(f"\npooled n={len(P)}")
print(pd.DataFrame(rows).to_string(index=False))

mask = np.array([int(gid) in lines for gid in P.gid])
if mask.sum() >= 5:
  mp, yp = [], P.y.to_numpy()[mask]
  for gid in P.gid.to_numpy()[mask]:
    imp = implied_probs(*lines[int(gid)])
    ml = ml_from_three_way(imp, K_OT)
    mp.append(ml["home"] if ml else 0.5)
  mp = np.array(mp)
  print(f"\nБЕНЧМАРК РЫНКА на {int(mask.sum())} матчах с линией:")
  print(f"  рынок   logloss={log_loss(yp, mp):.4f}")
  for name in variants:
    print(f"  {name:<14} logloss={log_loss(yp, P[name].to_numpy()[mask]):.4f}")
  print("  (если рынок ниже — мы позади линии; value-ставки в таком режиме минусовые)")
else:
  print("\nБенчмарк рынка невозможен: линий слишком мало. Это главное узкое место.")