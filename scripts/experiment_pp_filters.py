# scripts/experiment_pp_filters.py — фильтры для рынка «голы в большинстве», сезон 2027.
# Правило: ставим на фаворита модели, ничья по большинству = проигрыш.
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GAMES = ROOT / "data" / "processed" / "games.csv"
TGS = ROOT / "data" / "processed" / "team_game_stats.csv"
FEAT = ROOT / "data" / "features" / "matches.csv"
MODEL = ROOT / "models" / "pp_home_win.joblib"
SEASON_START = pd.Timestamp("2026-07-01")
N = 10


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
g = g[g.state == "finished"].dropna(subset=["score_h", "score_a"])
t = pd.read_csv(TGS)
gid = pick(t.columns, ["game_id", "match_id", "id"])
tname = pick(t.columns, ["team_name", "team", "name"])
ppcol = pick(t.columns, ["pp_goals", "pp_gf", "power_play_goals", "pp_goals_for", "goals_pp", "ppg", "pp_goals_scored"])
pencol = pick(t.columns, ["pen_min", "penalty_minutes", "pim", "pen_minutes", "penalties_minutes"])
cntcol = pick(t.columns, ["penalties", "pen_count", "violations", "penalty_count", "num_penalties"])
oppcol = pick(t.columns, ["pp_opportunities", "pp_chances", "power_play_opportunities", "pp_attempts", "power_plays"])
print(f"колонки: pp={ppcol} pen_min={pencol} pen_cnt={cntcol} opps={oppcol}")
if not (gid and tname and ppcol and (pencol or cntcol)):
  print("КОЛОНКИ team_game_stats:", list(t.columns))
  raise SystemExit("не нашёл голы в большинстве или удаления — пришли список колонок выше")

if gid != "game_id":
  t = t.rename(columns={gid: "game_id"})
t = t.merge(g[["game_id", "home_team", "away_team", "start_at_utc"]], on="game_id", how="inner")
t["is_home"] = t[tname] == t["home_team"]
t["pp_gf"] = pd.to_numeric(t[ppcol], errors="coerce").fillna(0)
t["pen"] = pd.to_numeric(t[cntcol] if cntcol else t[pencol], errors="coerce")
if not cntcol:
  t["pen"] = t["pen"] / 2.0  # минуты -> примерное число удалений
t["opps"] = pd.to_numeric(t[oppcol], errors="coerce") if oppcol else np.nan
hp = t[t.is_home].set_index("game_id")["pp_gf"]
ap = t[~t.is_home].set_index("game_id")["pp_gf"]
t["pp_ga"] = np.where(t.is_home, t.game_id.map(ap), t.game_id.map(hp))

h = t[[tname, "start_at_utc", "game_id", "is_home", "pp_gf", "pp_ga", "pen", "opps"]]
h = h.rename(columns={tname: "team", "start_at_utc": "ts"}).sort_values(["team", "ts"]).reset_index(drop=True)
grp = h.groupby("team", sort=False)
h["prior"] = grp.cumcount()
for c in ("pp_gf", "pp_ga", "pen", "opps"):
  h[f"{c}_m"] = grp[c].transform(lambda s: s.shift(1).rolling(N, min_periods=3).mean())
h["scored_sh"] = grp["pp_gf"].transform(
    lambda s: s.shift(1).rolling(N, min_periods=3).apply(lambda x: float((x > 0.5).mean()), raw=True))
hh = h[h.is_home].set_index("game_id")
aa = h[~h.is_home].set_index("game_id")

f = pd.read_csv(FEAT, parse_dates=["date"])
f = f[(f.date >= SEASON_START) & f.target_home_win.notna()].copy()
art = joblib.load(MODEL)
f["p_home"] = art["model"].predict_proba(f[art["cols"]].fillna(0))[:, 1]

recs = []
for r in f.itertuples(index=False):
  g_ = int(r.game_id)
  if g_ not in hp.index or g_ not in ap.index or g_ not in hh.index or g_ not in aa.index:
    continue
  side = "home" if r.p_home >= 0.5 else "away"
  me, opp = (hh, aa) if side == "home" else (aa, hh)
  ps = float(r.p_home) if side == "home" else 1 - float(r.p_home)
  gf, ga = (hp[g_], ap[g_]) if side == "home" else (ap[g_], hp[g_])
  recs.append({
      "gid": g_, "p": ps, "win": gf > ga, "tie": gf == ga,
      "my_pp": me.loc[g_, "pp_gf_m"], "my_ga": me.loc[g_, "pp_ga_m"],
      "my_sh": me.loc[g_, "scored_sh"], "my_pen": me.loc[g_, "pen_m"],
      "op_pen": opp.loc[g_, "pen_m"], "op_ga": opp.loc[g_, "pp_ga_m"],
      "my_opps": me.loc[g_, "opps_m"], "op_opps": opp.loc[g_, "opps_m"],
      "prior": min(me.loc[g_, "prior"], opp.loc[g_, "prior"]),
  })
d = pd.DataFrame(recs)
d = d[(d.prior >= 3) & d.my_pp.notna() & d.op_pen.notna()]
print(f"\nматчей сезона 2027 с данными: {len(d)} · ничьих по большинству: {int(d.tie.sum())} "
      f"({d.tie.mean():.1%})")

variants = {
    "A базовый: фаворит всегда": lambda x: pd.Series(True, index=x.index),
    "B удаления соперника >= 3": lambda x: x.op_pen >= 3,
    "C удаления соперника >= 4": lambda x: x.op_pen >= 4,
    "D удаления соперника >= 5": lambda x: x.op_pen >= 5,
    "E свои голы PP >= 0.5": lambda x: x.my_pp >= 0.5,
    "F свои голы PP >= 0.7": lambda x: x.my_pp >= 0.7,
    "G доля матчей с голом >= 0.5": lambda x: x.my_sh >= 0.5,
    "H доля матчей с голом >= 0.6": lambda x: x.my_sh >= 0.6,
    "I E + C": lambda x: (x.my_pp >= 0.5) & (x.op_pen >= 4),
    "J G + C": lambda x: (x.my_sh >= 0.5) & (x.op_pen >= 4),
    "K перевес PP >= 0.3": lambda x: (x.my_pp - x.op_ga) >= 0.3,
    "L уверенность >= 0.55": lambda x: x.p >= 0.55,
    "M уверенность >= 0.60": lambda x: x.p >= 0.60,
    "N L + C": lambda x: (x.p >= 0.55) & (x.op_pen >= 4),
}

rows = []
for name, fn in variants.items():
  s = d[fn(d).fillna(False)]
  n = len(s)
  w = int(s.win.sum())
  ties = int(s.tie.sum())
  lo, hi = wilson(w, n)
  nt = s[~s.tie]
  rows.append({"вариант": name, "ставок": n, "побед": w, "винрейт": f"{w / n:.1%}" if n else "—",
               "CI95": f"[{lo:.0%}, {hi:.0%}]" if n else "—",
               "ничьи": f"{ties / n:.0%}" if n else "—",
               "винрейт без ничьих": f"{nt.win.mean():.1%}" if len(nt) else "—",
               "пропуск": f"{1 - n / len(d):.0%}"})
print(pd.DataFrame(rows).to_string(index=False))
print("\nСмотрим: винрейт при ничья=проигрыш, долю ничьих и размер выборки.")
print("Менять стоит, только если ставок >= 60 и нижняя граница CI выше базового винрейта.")
