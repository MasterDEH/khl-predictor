# scripts/experiment_pp_confirm.py — подтверждение порога уверенности + экономика ничьей.
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEASON_START = pd.Timestamp("2026-07-01")
SPLIT = pd.Timestamp("2026-11-01")


def pick(cols, cands):
  for c in cands:
    if c in cols:
      return c
  return None


g = pd.read_csv(ROOT / "data" / "processed" / "games.csv", parse_dates=["start_at_utc"])
g = g[g.state == "finished"]
t = pd.read_csv(ROOT / "data" / "processed" / "team_game_stats.csv")
gid = pick(t.columns, ["game_id", "match_id", "id"])
tname = pick(t.columns, ["team_name", "team", "name"])
ppcol = pick(t.columns, ["goals_pp", "pp_goals", "pp_gf", "power_play_goals", "pp_goals_for", "ppg"])
if gid != "game_id":
  t = t.rename(columns={gid: "game_id"})
t = t.merge(g[["game_id", "home_team", "away_team"]], on="game_id", how="inner")
t["is_home"] = t[tname] == t["home_team"]
t["pp"] = pd.to_numeric(t[ppcol], errors="coerce").fillna(0)
hp = t[t.is_home].set_index("game_id")["pp"].groupby(level=0).sum()
ap = t[~t.is_home].set_index("game_id")["pp"].groupby(level=0).sum()

f = pd.read_csv(ROOT / "data" / "features" / "matches.csv", parse_dates=["date"])
f = f[(f.date >= SEASON_START) & f.target_home_win.notna()].copy()
art = joblib.load(ROOT / "models" / "pp_home_win.joblib")
f["p_home"] = art["model"].predict_proba(f[art["cols"]].fillna(0))[:, 1]

recs = []
for r in f.itertuples(index=False):
  g_ = int(r.game_id)
  if g_ not in hp.index or g_ not in ap.index:
    continue
  side_home = r.p_home >= 0.5
  ps = float(r.p_home) if side_home else 1 - float(r.p_home)
  gf, ga = (hp[g_], ap[g_]) if side_home else (ap[g_], hp[g_])
  recs.append({"date": r.date, "p": ps, "win": gf > ga, "tie": gf == ga})
d = pd.DataFrame(recs).sort_values("date")
print(f"матчей: {len(d)} · ничьих: {d.tie.mean():.1%}\n")


def stat(s, name):
  n, w, ties = len(s), int(s.win.sum()), int(s.tie.sum())
  nt = s[~s.tie]
  return {"выборка": name, "ставок": n, "винрейт": f"{w / n:.1%}" if n else "—",
          "ничьи": f"{ties / n:.0%}" if n else "—",
          "без ничьих": f"{nt.win.mean():.1%}" if len(nt) else "—"}


rows = []
for label, sub in [("весь сезон", d), ("до 01.11", d[d.date < SPLIT]), ("с 01.11", d[d.date >= SPLIT])]:
  rows.append(stat(sub, f"A · {label}"))
  rows.append(stat(sub[sub.p >= 0.60], f"M p>=0.60 · {label}"))
print(pd.DataFrame(rows).to_string(index=False))

m, rest = d[d.p >= 0.60], d[d.p < 0.60]
k1, n1, k2, n2 = int(m.win.sum()), len(m), int(rest.win.sum()), len(rest)
p_pool = (k1 + k2) / (n1 + n2)
se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
z = (k1 / n1 - k2 / n2) / se
print(f"\nM против дополнения: {k1 / n1:.1%} vs {k2 / n2:.1%} · z={z:.2f} · p={math.erfc(abs(z) / math.sqrt(2)):.4f}")

print("\nКалибровка по уверенности (без ничьих):")
buckets = [(0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 1.01)]
cal = []
for lo, hi in buckets:
  s = d[(d.p >= lo) & (d.p < hi)]
  nt = s[~s.tie]
  cal.append({"интервал": f"{lo:.2f}-{hi:.2f}", "матчей": len(s),
              "средняя p": f"{s.p.mean():.3f}" if len(s) else "—",
              "факт без ничьих": f"{nt.win.mean():.3f}" if len(nt) else "—",
              "ничьи": f"{s.tie.mean():.0%}" if len(s) else "—"})
print(pd.DataFrame(cal).to_string(index=False))

print("\nБезубыточный коэффициент:")
for name, s in [("A базовый", d), ("M p>=0.60", m)]:
  w, l = int(s.win.sum()), int((~s.win & ~s.tie).sum())
  print(f"  {name:<12} ничья=проигрыш: {len(s) / w:.2f}   ничья=возврат: {1 + l / w:.2f}")

print("\nROI при разных коэффициентах (ставка 1):")
grid = [1.40, 1.50, 1.60, 1.80, 2.00, 2.50, 2.80, 3.00, 3.50]
roi = []
for name, s in [("A", d), ("M", m)]:
  for rule in ("ничья=проигрыш", "ничья=возврат"):
    row = {"вариант": name, "правило": rule}
    for o in grid:
      pr = np.where(s.win, o - 1, np.where(s.tie & (rule == "ничья=возврат"), 0.0, -1.0))
      row[f"{o:.2f}"] = f"{pr.mean():+.1%}"
    roi.append(row)
print(pd.DataFrame(roi).to_string(index=False))