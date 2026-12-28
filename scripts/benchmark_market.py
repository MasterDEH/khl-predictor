# scripts/benchmark_market.py — рынок против модели на матчах с сохранённой линией.
# Запускать раз в неделю по мере накопления линий._blend λ: 0 = только модель, 1 = только рынок.
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from value_engine import implied_probs, ml_from_three_way, row_value  # noqa: E402

RNG = np.random.default_rng(3)
STAKE, EDGE_MIN, PROB_MIN = 10.0, 4.5, 45.0


def per_ll(p, y):
  p = np.clip(p, 1e-6, 1 - 1e-6)
  return -(y * np.log(p) + (1 - y) * np.log(1 - p))


g = pd.read_csv(ROOT / "data" / "processed" / "games.csv", parse_dates=["start_at_utc"])
f = pd.read_csv(ROOT / "data" / "features" / "matches.csv", parse_dates=["date"])
odds = pd.read_csv(ROOT / "data" / "processed" / "prematch_odds.csv")
art = joblib.load(ROOT / "models" / "home_win.joblib")

lines = {int(r.game_id): (r.home_win_odds, r.draw_odds, r.away_win_odds) for r in odds.itertuples(index=False)}
K_OT = 0.5
if {"went_ot", "went_so", "home_win"} <= set(g.columns):
  ot = g[((g.went_ot == 1) | (g.went_so == 1)) & g.home_win.notna()]
  if len(ot):
    K_OT = float(ot.home_win.mean())

d = f[f.target_home_win.notna()].copy()
d = d[d.game_id.isin(lines)]
d = d[pd.to_datetime(d.date) >= pd.Timestamp("2026-07-01")]  # только out-of-sample сезон 2027
if len(d) < 5:
  print(f"Матчей с линией вне обучения: {len(d)}. Бенчмарк пока невозможен — копим линии.")
  raise SystemExit

p_model = art["model"].predict_proba(d[art["cols"]].fillna(0))[:, 1]
y = d.target_home_win.astype(int).to_numpy()
p_market = np.array([ml_from_three_way(implied_probs(*lines[int(gid)]), K_OT)["home"] for gid in d.game_id])

print(f"матчей с линией (out-of-sample): {len(d)}")
if len(d) < 100:
  print("ВНИМАНИЕ: n < 100 — интервалы огромные, выводы предварительные. Нужно 150+.")
print(f"рынок logloss={log_loss(y, p_market):.4f}  модель logloss={log_loss(y, p_model):.4f}\n")

rows = []
base = per_ll(p_market, y)
for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
  p = (1 - lam) * p_model + lam * p_market
  diff = per_ll(p, y) - base
  boots = [diff[RNG.integers(0, len(y), len(y))].mean() for _ in range(3000)]
  lo, hi = np.percentile(boots, [2.5, 97.5])
  profit = nb = wins = 0
  for gid, ph, yy in zip(d.game_id, p, y):
    v = row_value(ph, 1 - ph, None, lines[int(gid)], {}, K_OT, EDGE_MIN / 100)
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
  rows.append({"lambda": lam, "logloss": round(log_loss(y, p), 4),
               "brier": round(brier_score_loss(y, p), 4),
               "vs_market": round(float(diff.mean()), 4),
               "ci95": f"[{lo:+.4f}, {hi:+.4f}]",
               "better_than_market": "да" if hi < 0 else "нет",
               "bets": nb, "roi": round(profit / (STAKE * nb), 3) if nb else None})

print(pd.DataFrame(rows).to_string(index=False))
print("\nЧитать: better_than_market=да означает, что смесь статистически точнее линии.")
print("Пока ни одна строка не 'да' — value-ставки не обоснованы, держим бумажный режим.")