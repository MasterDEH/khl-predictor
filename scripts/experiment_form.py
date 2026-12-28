# scripts/experiment_form.py — проверяем, помогает ли усиление веса свежей формы.
# Обучение: сезоны 2025-2026. Проверка: 2027 (out-of-sample), метрики + ROI по сохранённым линиям.
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from value_engine import row_value  # noqa: E402

STAKE, EDGE_MIN, PROB_MIN = 10.0, 4.5, 45.0


def season_of(ts):
  return ts.year + 1 if ts.month >= 7 else ts.year


g = pd.read_csv(ROOT / "data" / "processed" / "games.csv", parse_dates=["start_at_utc"])
f = pd.read_csv(ROOT / "data" / "features" / "matches.csv", parse_dates=["date"])
art = joblib.load(ROOT / "models" / "home_win.joblib")
base_cols = list(art["cols"])

fin = g[(g["state"] == "finished")].dropna(subset=["score_h", "score_a"]).sort_values("start_at_utc")
recs = []
for r in fin.itertuples(index=False):
  recs.append((r.home_team, r.start_at_utc, int(r.game_id), r.score_h, r.score_a, 1))
  recs.append((r.away_team, r.start_at_utc, int(r.game_id), r.score_a, r.score_h, 0))
h = pd.DataFrame(recs, columns=["team", "ts", "game_id", "gf", "ga", "is_home"])
h["win"] = (h["gf"] > h["ga"]).astype(float)
h["gd"] = h["gf"] - h["ga"]
h = h.sort_values(["team", "ts"]).reset_index(drop=True)
grp = h.groupby("team", sort=False)
h["prior"] = grp.cumcount()
for n in (5, 10):
  h[f"win_l{n}"] = grp["win"].transform(lambda s: s.shift(1).rolling(n, min_periods=2).mean())
  h[f"gd_l{n}"] = grp["gd"].transform(lambda s: s.shift(1).rolling(n, min_periods=2).mean())
for hl in (5, 10):
  h[f"win_e{hl}"] = grp["win"].transform(lambda s: s.shift(1).ewm(halflife=hl, adjust=False, min_periods=2).mean())
  h[f"gd_e{hl}"] = grp["gd"].transform(lambda s: s.shift(1).ewm(halflife=hl, adjust=False, min_periods=2).mean())

hh = h[h.is_home == 1].set_index("game_id")
aa = h[h.is_home == 0].set_index("game_id")
form_cols = []
for c in ("win_l5", "gd_l5", "win_l10", "gd_l10", "win_e5", "gd_e5", "win_e10", "gd_e10"):
  name = f"diff_{c}"
  f[name] = f["game_id"].map(hh[c]) - f["game_id"].map(aa[c])
  form_cols.append(name)
f["prior_min"] = np.minimum(f["game_id"].map(hh["prior"]), f["game_id"].map(aa["prior"]))
f["season_end"] = pd.to_datetime(f["date"]).apply(season_of)
f = f[(f["target_home_win"].notna()) & (f["prior_min"] >= 3)].copy()

odds = pd.read_csv(ROOT / "data" / "processed" / "prematch_odds.csv")
lines = {int(r.game_id): (r.home_win_odds, r.draw_odds, r.away_win_odds) for r in odds.itertuples(index=False)}
K_OT = 0.5
if {"went_ot", "went_so", "home_win"} <= set(g.columns):
  ot = g[((g.went_ot == 1) | (g.went_so == 1)) & g.home_win.notna()]
  if len(ot):
    K_OT = float(ot.home_win.mean())

tr = f[f.season_end.isin([2025, 2026])]
te = f[f.season_end == 2027]
print(f"train={len(tr)}  test={len(te)}  линий на тесте={sum(int(g_) in lines for g_ in te.game_id)}")

variants = {
  "A baseline": (base_cols, None),
  "B +last5": (base_cols + ["diff_win_l5", "diff_gd_l5"], None),
  "C +ewm5": (base_cols + ["diff_win_e5", "diff_gd_e5"], None),
  "D +last5+ewm5": (base_cols + ["diff_win_l5", "diff_gd_l5", "diff_win_e5", "diff_gd_e5"], None),
  "E recency-weight": (base_cols, 180.0),
}

rows = []
for name, (cols, tau) in variants.items():
  cols = [c for c in cols if c in f.columns]
  Xtr, ytr = tr[cols].fillna(0), tr["target_home_win"].astype(int)
  Xte, yte = te[cols].fillna(0), te["target_home_win"].astype(int)
  base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
  model = CalibratedClassifierCV(base, cv=5, method="sigmoid")
  if tau:
    age = (tr["date"].max() - tr["date"]).dt.days.to_numpy()
    w = np.exp(-age / tau)
    try:
      model.fit(Xtr, ytr, sample_weight=w)
    except TypeError:
      model.fit(Xtr, ytr)
  else:
    model.fit(Xtr, ytr)
  p = model.predict_proba(Xte)[:, 1]
  ll = log_loss(yte, p)
  br = brier_score_loss(yte, p)
  acc = accuracy_score(yte, (p >= 0.5).astype(int))
  profit, nb, wins = 0.0, 0, 0
  for gid, ph, y in zip(te.game_id, p, yte):
    o = lines.get(int(gid))
    if not o:
      continue
    v = row_value(ph, 1 - ph, None, o, {}, K_OT, EDGE_MIN / 100)
    if v["ml_source"] == "none":
      continue
    cands = [(s, e * 100, pp) for s, e, pp in
             (("home", v["edge_home"], ph), ("away", v["edge_away"], 1 - ph))
             if e is not None and e * 100 > EDGE_MIN and pp * 100 >= PROB_MIN]
    if not cands:
      continue
    side, _, _ = max(cands, key=lambda c: c[1])
    ov = v["ml_odds"][side]
    if not isinstance(ov, (int, float)) or ov <= 1:
      continue
    win = (y == 1) if side == "home" else (y == 0)
    nb += 1
    wins += int(win)
    profit += STAKE * (ov - 1) if win else -STAKE
  rows.append({"variant": name, "logloss": round(ll, 4), "brier": round(br, 4),
               "acc": round(acc, 3), "bets": nb, "winrate": round(wins / nb, 3) if nb else None,
               "profit": round(profit, 2), "roi": round(profit / (STAKE * nb), 3) if nb else None})

print(pd.DataFrame(rows).to_string(index=False))