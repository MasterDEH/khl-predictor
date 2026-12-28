# scripts/experiment_sh_filters.py — фильтры по SH-голам и удалениям для рынка «гола в меньшинстве нет».
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAMES = ROOT / "data" / "processed" / "games.csv"
TGS = ROOT / "data" / "processed" / "team_game_stats.csv"
SEASON_START = pd.Timestamp("2026-07-01")
STAKE = 10.0
LEG = 1.08
P_BE = 1 / LEG
N_WIN = 10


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
tname = pick(t.columns, ["team_name", "team", "name"])
shcol = pick(t.columns, ["goals_sh", "sh_goals", "shg", "short_handed_goals"])
pencol = pick(t.columns, ["pim", "pen_min", "penalty_minutes", "pen_minutes"])
print(f"колонки: sh={shcol} pen={pencol}")
if not (gid and tname and shcol and pencol):
  print("КОЛОНКИ:", list(t.columns))
  raise SystemExit("не нашёл нужные колонки")
if gid != "game_id":
  t = t.rename(columns={gid: "game_id"})
t = t.merge(g[["game_id", "home_team", "away_team", "start_at_utc"]], on="game_id", how="inner")
t["is_home"] = t[tname] == t["home_team"]
t["sh"] = pd.to_numeric(t[shcol], errors="coerce").fillna(0)
t["pen"] = pd.to_numeric(t[pencol], errors="coerce").fillna(0) / 2.0  # минуты -> удаления

h = t[[tname, "start_at_utc", "game_id", "is_home", "sh", "pen"]].rename(
    columns={tname: "team", "start_at_utc": "ts"}).sort_values(["team", "ts"]).reset_index(drop=True)
grp = h.groupby("team", sort=False)
h["prior"] = grp.cumcount()
h["sh_r"] = grp["sh"].transform(lambda s: s.shift(1).rolling(N_WIN, min_periods=3).mean())
h["pen_r"] = grp["pen"].transform(lambda s: s.shift(1).rolling(N_WIN, min_periods=3).mean())
hh = h[h.is_home].set_index("game_id")
aa = h[~h.is_home].set_index("game_id")
shg = t.groupby("game_id")["sh"].sum()

d = pd.DataFrame({
    "gid": g.game_id, "date": g.start_at_utc,
    "h_sh": g.game_id.map(hh["sh_r"]), "a_sh": g.game_id.map(aa["sh_r"]),
    "h_pen": g.game_id.map(hh["pen_r"]), "a_pen": g.game_id.map(aa["pen_r"]),
    "prior": np.minimum(g.game_id.map(hh["prior"]), g.game_id.map(aa["prior"])),
}).dropna()
d = d[d.prior >= 3].copy()
d["sh_total"] = d.gid.map(shg).fillna(0)
d["loss"] = d.sh_total >= 1
d["max_sh"] = d[["h_sh", "a_sh"]].max(axis=1)
d["sum_sh"] = d.h_sh + d.a_sh
d["max_pen"] = d[["h_pen", "a_pen"]].max(axis=1)
print(f"матчей с историей: {len(d)} · базовая частота SH-гола: {d.loss.mean():.1%}")

print("\nЕсть ли сигнал вообще: частота SH-гола по квартилям предматчевого риска")
for col in ("max_sh", "max_pen"):
  q = pd.qcut(d[col], 4, duplicates="drop")
  tab = d.groupby(q, observed=True)["loss"].agg(["count", "mean"])
  print(f"  {col}: " + " | ".join(f"{i}: {r['mean']:.1%} (n={int(r['count'])})" for i, r in tab.iterrows()))

variants = {
    "A базовый": lambda x: pd.Series(True, index=x.index),
    "B max_sh < 0.10": lambda x: x.max_sh < 0.10,
    "C max_sh < 0.15": lambda x: x.max_sh < 0.15,
    "D max_sh < 0.20": lambda x: x.max_sh < 0.20,
    "E max_pen <= 4.0": lambda x: x.max_pen <= 4.0,
    "F max_pen <= 3.5": lambda x: x.max_pen <= 3.5,
    "G max_pen <= 3.0": lambda x: x.max_pen <= 3.0,
    "H C+F": lambda x: (x.max_sh < 0.15) & (x.max_pen <= 3.5),
    "I sum_sh < 0.20": lambda x: x.sum_sh < 0.20,
    "J C или F": lambda x: (x.max_sh < 0.15) | (x.max_pen <= 3.5),
}

rows = []
for name, fn in variants.items():
  s = d[fn(d)]
  n = len(s)
  if not n:
    continue
  p = 1 - s.loss.mean()
  lo, hi = wilson(int((~s.loss).sum()), n)
  wins = int((~s.loss).sum())
  losses = n - wins
  roi_single = (wins * (LEG - 1) - losses) / n
  blocks = n // 3
  if blocks:
    flags = (~s.loss).to_numpy()[:blocks * 3].reshape(blocks, 3)
    w = flags.all(axis=1)
    roi_acc = (w.sum() * (LEG ** 3 - 1) - (blocks - w.sum())) / blocks
  else:
    roi_acc = float("nan")
  rows.append({"фильтр": name, "матчей": n, "SH-гол": f"{s.loss.mean():.1%}",
               "p(нет)": f"{p:.1%}", "CI95 p": f"[{lo:.1%}, {hi:.1%}]",
               "ROI одиночные": f"{roi_single:+.1%}", "ROI экспресс-3": f"{roi_acc:+.1%}",
               "нижняя CI >= 92.6%": "ДА" if lo >= P_BE else "нет"})

print(f"\nБезубыточная p = {P_BE:.2%}. Таблица:")
print(pd.DataFrame(rows).to_string(index=False))
print("\nРешение: фильтр имеет смысл, только если нижняя граница CI выше 92.6% И матчей >= 150.")