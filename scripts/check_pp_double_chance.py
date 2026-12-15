# scripts/check_pp_double_chance.py — двойной шанс (1X/X2) по голам в большинстве, сезон 2027
import joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "features" / "matches.csv")
art = joblib.load(ROOT / "models" / "pp_home_win.joblib")
d = df[(df["season_end_year"] == 2027) & df["target_home_win"].notna()].copy()


def pick(cols, candidates):
  for c in candidates:
    if c in cols:
      return c
  return None


if not {"pp_gf_home", "pp_gf_away"} <= set(d.columns):
  t = pd.read_csv(ROOT / "data" / "processed" / "team_game_stats.csv")
  g = pd.read_csv(ROOT / "data" / "processed" / "games.csv")[["game_id", "home_team", "away_team"]]
  gid = pick(t.columns, ["game_id", "match_id", "id"])
  tname = pick(t.columns, ["team_name", "team", "name"])
  ppcol = pick(t.columns, ["pp_goals", "pp_gf", "power_play_goals", "pp_goals_for",
                           "goals_pp", "ppg", "pp_goals_scored"])
  if not (gid and tname and ppcol):
    print("КОЛОНКИ team_game_stats:", list(t.columns))
    raise SystemExit("не нашёл колонку голов в большинстве — пришли список колонок выше")
  t = t.merge(g, on=gid, how="left")
  t["is_home"] = t[tname] == t["home_team"]
  hp = t[t["is_home"]].groupby(gid)[ppcol].sum().rename("pp_gf_home")
  ap = t[~t["is_home"]].groupby(gid)[ppcol].sum().rename("pp_gf_away")
  d = d.merge(hp, on="game_id", how="left").merge(ap, on="game_id", how="left")
  d = d.dropna(subset=["pp_gf_home", "pp_gf_away"])

d["p"] = art["model"].predict_proba(d[art["cols"]].fillna(0))[:, 1]
d["side_home"] = d["p"] >= 0.5
d["conf"] = d["p"].where(d["side_home"], 1 - d["p"])
d["tie"] = d["pp_gf_home"] == d["pp_gf_away"]
d["plus"] = ((d["side_home"]) & (d["pp_gf_home"] >= d["pp_gf_away"])) | \
            ((~d["side_home"]) & (d["pp_gf_away"] >= d["pp_gf_home"]))
n = len(d); plus = int(d["plus"].sum()); tie = int(d["tie"].sum())
print(f"матчей 2027: {n}")
print(f"плюсов: {plus} из {n}  ({plus / n:.1%})")
print(f"минусов: {n - plus}")
print(f"ничьих по PP: {tie} ({tie / n:.1%}) — они всегда дают плюс")
nt = d[~d["tie"]]
print(f"без ничьих: {int(nt['plus'].sum())} из {len(nt)} ({nt['plus'].mean():.1%})")
print(f"база 1X (всегда хозяева): {(d['pp_gf_home'] >= d['pp_gf_away']).mean():.1%}")
print(f"база X2 (всегда гости): {(d['pp_gf_away'] >= d['pp_gf_home']).mean():.1%}")
for lo, hi in [(0.5, 0.6), (0.6, 0.7), (0.7, 1.01)]:
  b = d[(d["conf"] >= lo) & (d["conf"] < hi)]
  if len(b):
    print(f"уверенность {lo:.0%}-{hi:.0%}: {int(b['plus'].sum())}/{len(b)} = {b['plus'].mean():.1%}")