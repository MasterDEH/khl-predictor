# scripts/experiment_form2.py — корректные веса свежести + значимость разницы + второй срез.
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
from value_engine import row_value  # noqa: E402

RNG = np.random.default_rng(42)
STAKE, EDGE_MIN, PROB_MIN = 10.0, 4.5, 45.0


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
for hl in (3, 5, 10):
  h[f"win_e{hl}"] = grp["win"].transform(lambda s: s.shift(1).ewm(halflife=hl, adjust=False, min_periods=2).mean())
  h[f"gd_e{hl}"] = grp["gd"].transform(lambda s: s.shift(1).ewm(halflife=hl, adjust=False, min_periods=2).mean())
h["win_l5"] = grp["win"].transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
h["gd_l5"] = grp["gd"].transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())

hh, aa = h[h.is_home == 1].set_index("game_id"), h[h.is_home == 0].set_index("game_id")
for c in ("win_e3", "gd_e3", "win_e5", "gd_e5", "win_e10", "gd_e10", "win_l5", "gd_l5"):
  f[f"diff_{c}"] = f["game_id"].map(hh[c]) - f["game_id"].map(aa[c])
f["prior_min"] = np.minimum(f["game_id"].map(hh["prior"]), f["game_id"].map(aa["prior"]))
f["season_end"] = pd.to_datetime(f["date"]).apply(season_of)
f = f[f.target_home_win.notna() & (f.prior_min >= 3)].copy()

odds = pd.read_csv(ROOT / "data" / "processed" / "prematch_odds.csv")
lines = {int(r.game_id): (r.home_win_odds, r.draw_odds, r.away_win_odds) for r in odds.itertuples(index=False)}
K_OT = 0.5
if {"went_ot", "went_so", "home_win"} <= set(g.columns):
  ot = g[((g.went_ot == 1) | (g.went_so == 1)) & g.home_win.notna()]
  if len(ot):
    K_OT = float(ot.home_win.mean())

tr, te = f[f.season_end.isin([2025, 2026])], f[f.season_end == 2027]
y = te.target_home_win.astype(int).to_numpy()
recent_mask = (te.date >= te.date.max() - pd.Timedelta(days=60)).to_numpy()
print(f"train={len(tr)} test={len(te)} recent60={int(recent_mask.sum())} линий={sum(int(x) in lines for x in te.game_id)}")

E5 = ["diff_win_e5", "diff_gd_e5"]
variants = {
    "A baseline": ([], None),
    "C +ewm5": (E5, None),
    "F +ewm3": (["diff_win_e3", "diff_gd_e3"], None),
    "G +ewm5+ewm10": (E5 + ["diff_win_e10", "diff_gd_e10"], None),
    "E180 recency": ([], 180.0),
    "E90 recency": ([], 90.0),
    "H ewm5+rec180": (E5, 180.0),
}

preds, rows = {}, []
for name, (extra, tau) in variants.items():
  cols = [c for c in base_cols + extra if c in f.columns]
  sc = StandardScaler().fit(tr[cols].fillna(0))
  Xtr, Xte = sc.transform(tr[cols].fillna(0)), sc.transform(te[cols].fillna(0))
  model = CalibratedClassifierCV(LogisticRegression(max_iter=1000, random_state=42), cv=5, method="sigmoid")
  if tau:
    w = np.exp(-(tr.date.max() - tr.date).dt.days.to_numpy() / tau)
    model.fit(Xtr, tr.target_home_win.astype(int), sample_weight=w)
  else:
    model.fit(Xtr, tr.target_home_win.astype(int))
  p = model.predict_proba(Xte)[:, 1]
  preds[name] = p
  profit = nb = wins = 0
  for gid, ph, yy in zip(te.game_id, p, y):
    o = lines.get(int(gid))
    if not o:
      continue
    v = row_value(ph, 1 - ph, None, o, {}, K_OT, EDGE_MIN / 100)
    if v["ml_source"] == "none":
      continue
    cands = [(s, e * 100, pp) for s, e, pp in (("home", v["edge_home"], ph), ("away", v["edge_away"], 1 - ph))
             if e is not None and e * 100 > EDGE_MIN and pp * 100 >= PROB_MIN]
    if not cands:
      continue
    side = max(cands, key=lambda c: c[1])[0]
    ov = v["ml_odds"][side]
    if not isinstance(ov, (int, float)) or ov <= 1:
      continue
    win = (yy == 1) if side == "home" else (yy == 0)
    nb += 1
    wins += int(win)
    profit += STAKE * (ov - 1) if win else -STAKE
  rows.append({"variant": name, "logloss": round(log_loss(y, p), 4),
               "brier": round(brier_score_loss(y, p), 4),
               "acc": round(accuracy_score(y, (p >= .5).astype(int)), 3),
               "ll_recent60": round(log_loss(y[recent_mask], p[recent_mask]), 4),
               "bets": nb, "roi": round(profit / (STAKE * nb), 3) if nb else None})

base_ll = per_ll(preds["A baseline"], y)
for r in rows:
  d = per_ll(preds[r["variant"]], y) - base_ll
  idx = RNG.integers(0, len(y), size=(2000, len(y)))
  dist = d[idx].mean(axis=1)
  r["d_logloss"] = round(float(d.mean()), 4)
  r["ci95"] = f"[{np.percentile(dist, 2.5):+.4f}, {np.percentile(dist, 97.5):+.4f}]"
  r["significant"] = "да" if np.percentile(dist, 97.5) < 0 else "нет"

print(pd.DataFrame(rows).to_string(index=False))
print("\nROI здесь не критерий: ставок ~10-13, интервал огромный. Решаем по d_logloss и ci95.")