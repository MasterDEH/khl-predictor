# scripts/experiment_sh_express.py — голы в меньшинстве и экспрессы «гола в меньшинстве нет» по 1.08.
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAMES = ROOT / "data" / "processed" / "games.csv"
TGS = ROOT / "data" / "processed" / "team_game_stats.csv"
SEASON_START = pd.Timestamp("2026-07-01")
STAKE = 10.0
LEG = 1.08
RNG = np.random.default_rng(42)


def pick(cols, cands):
  for c in cands:
    if c in cols:
      return c
  return None


def wilson(k, n, z=1.96):
  if not n:
    return 0.0, 0.0
  p = k / n
  d = 1 + z * z / n
  c = (p + z * z / (2 * n)) / d
  h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  return max(0.0, c - h), min(1.0, c + h)


g = pd.read_csv(GAMES, parse_dates=["start_at_utc"])
g["start_at_utc"] = pd.to_datetime(g["start_at_utc"], utc=True)
g = g[(g.state == "finished") & (g.start_at_utc >= SEASON_START.tz_localize("UTC"))]
t = pd.read_csv(TGS)

gid = pick(t.columns, ["game_id", "match_id", "id"])
shcol = pick(t.columns, ["goals_sh", "sh_goals", "shg", "short_handed_goals",
                         "sh_goals_for", "goals_short_handed", "shgf"])
print(f"колонка голов в меньшинстве: {shcol}")
if not (gid and shcol):
  print("КОЛОНКИ team_game_stats:", list(t.columns))
  raise SystemExit("не нашёл голы в меньшинстве — пришли список колонок выше")
if gid != "game_id":
  t = t.rename(columns={gid: "game_id"})

t["sh"] = pd.to_numeric(t[shcol], errors="coerce").fillna(0)
per_game = t.groupby("game_id")["sh"].sum()
d = g[["game_id", "start_at_utc", "home_team", "away_team"]].copy()
d["sh"] = d.game_id.map(per_game)
d = d.dropna(subset=["sh"]).sort_values("start_at_utc").reset_index(drop=True)
d["no_sh"] = d.sh == 0

n = len(d)
with_sh = int((~d.no_sh).sum())
p = float(d.no_sh.mean())
lo, hi = wilson(n - with_sh, n)
print(f"\nматчей в сезоне: {n}")
print(f"с голом в меньшинстве: {with_sh} ({with_sh / n:.1%})")
print(f"без гола в меньшинстве: {n - with_sh} ({p:.1%}) · CI95 [{lo:.1%}, {hi:.1%}]")
print(f"распределение: 1 гол — {int((d.sh == 1).sum())}, 2+ — {int((d.sh >= 2).sum())}")
print(f"безубыточная вероятность на матч при кэфе {LEG}: {1 / LEG:.2%}")
print(f"запас по вероятности: {(p - 1 / LEG) * 100:+.2f} п.п.")

rows = []
for k in (3, 4, 5):
  blocks = n // k
  flags = d.no_sh.to_numpy()[:blocks * k].reshape(blocks, k)
  wins = flags.all(axis=1)
  odds = LEG ** k
  profit = float(np.where(wins, STAKE * (odds - 1), -STAKE).sum())
  roi = profit / (STAKE * blocks)
  ev = (p * LEG) ** k - 1
  # насколько часто экспресс рушится из-за одного-единственного матча
  one_fail = int(((~flags).sum(axis=1) == 1).sum())
  # разброс ROI при случайной перегруппировке тех же матчей
  sim = []
  for _ in range(2000):
    perm = RNG.permutation(d.no_sh.to_numpy())[:blocks * k].reshape(blocks, k)
    w = perm.all(axis=1)
    sim.append(np.where(w, odds - 1, -1.0).mean())
  rows.append({"экспресс": k, "кэф": round(odds, 3), "экспрессов": blocks,
               "зашло": int(wins.sum()), "винрейт": f"{wins.mean():.1%}",
               "прибыль ₽": round(profit, 2), "ROI": f"{roi:+.1%}",
               "ожидание ROI": f"{ev:+.1%}",
               "ROI случайных групп 5-95%": f"[{np.percentile(sim, 5):+.1%}, {np.percentile(sim, 95):+.1%}]",
               "рухнул из-за 1 матча": one_fail})

print("\nЭкспрессы по хронологии, непересекающиеся блоки, ставка 10 ₽:")
print(pd.DataFrame(rows).to_string(index=False))

print("\nОдиночные ставки для сравнения (тот же рынок, кэф 1.08):")
single_profit = float(np.where(d.no_sh, STAKE * (LEG - 1), -STAKE).sum())
print(f"  ставок {n}, прибыль {single_profit:+.2f} ₽, ROI {single_profit / (STAKE * n):+.1%}")
print("\nВывод: если запас по вероятности отрицательный, экспресс только умножает минус —")
print("каждое плечо добавляет маржу БК, а не преимущество.")