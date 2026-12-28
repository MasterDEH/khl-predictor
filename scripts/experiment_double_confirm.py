# scripts/experiment_double_confirm.py — устойчивость фильтров «Дубль - нет» и минимальный кэф.
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
GAMES = ROOT / "data" / "processed" / "games.csv"
PBP = ROOT / "data" / "processed" / "play_by_play.csv"
RAW = ROOT / "data" / "raw"
SEASON_START = pd.Timestamp("2026-07-01", tz="UTC")
STAKE = 10.0
BASE_ODDS = 1.45
N_WIN = 10
LOW_TEAMS = {"Амур", "Адмирал", "Нефтехимик", "ХК Сочи", "Сочи", "Лада"}
ODDS_GRID = [1.25, 1.30, 1.33, 1.35, 1.40, 1.45, 1.50]


def norm_name(s):
  s = re.sub(r"[^А-Яа-яЁёA-Za-z\-\s]", " ", str(s or ""))
  parts = [p for p in s.split() if len(p) > 1]
  return " ".join(sorted(p.lower() for p in parts[:3]))


def goals_from_raw(gid):
  p = RAW / f"event_{gid}.json"
  if not p.exists():
    return None
  try:
    ev = json.loads(p.read_text(encoding="utf-8"))
  except Exception:
    return None
  ev = ev.get("event", ev) if isinstance(ev, dict) else {}
  items = ev.get("goals")
  if isinstance(items, dict):
    items = items.get("items") or items.get("goals") or []
  if not isinstance(items, list) or not items:
    return None
  names = []
  for gg in items:
    if not isinstance(gg, dict):
      continue
    try:
      per = int(gg.get("period"))
    except (TypeError, ValueError):
      per = None
    if per == 5:
      continue
    a = gg.get("author") or gg.get("player") or {}
    nm = a.get("name") if isinstance(a, dict) else a
    nm = nm or gg.get("scorer") or gg.get("player_name")
    if nm:
      names.append(norm_name(nm))
  return names or None


g = pd.read_csv(GAMES, parse_dates=["start_at_utc"])
g["start_at_utc"] = pd.to_datetime(g["start_at_utc"], utc=True)
g = g[g.state == "finished"].dropna(subset=["score_h", "score_a"]).sort_values("start_at_utc")

pbp_names = {}
if PBP.exists():
  pbp = pd.read_csv(PBP)
  gcol = next((c for c in ("game_id", "match_id", "id") if c in pbp.columns), None)
  tcol = next((c for c in ("text", "description", "event_text") if c in pbp.columns), None)
  ycol = next((c for c in ("type", "event_type") if c in pbp.columns), None)
  acol = next((c for c in ("author", "player", "scorer", "player_name") if c in pbp.columns), None)
  if gcol and (tcol or acol):
    pat = re.compile(r"\d+\s*:\s*\d+\.?\s*(?:№?\s*\d+[.)]\s*)?([А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+)")
    for r in pbp.itertuples(index=False):
      dd = r._asdict()
      txt = str(dd.get(tcol) or "") if tcol else ""
      typ = str(dd.get(ycol) or "").lower() if ycol else ""
      low = txt.lower()
      if not (typ in ("goal", "гол", "score") or low.startswith("гол")
              or "изменение счет" in low or "забрасывает" in low or "забивает" in low):
        continue
      nm = dd.get(acol) if acol else None
      if not nm:
        m = pat.search(txt)
        nm = m.group(1) if m else None
      if nm:
        pbp_names.setdefault(int(dd[gcol]), []).append(norm_name(nm))

cur = g[g.start_at_utc >= SEASON_START]
rows = []
for r in cur.itertuples(index=False):
  gid = int(r.game_id)
  total = int(r.score_h) + int(r.score_a)
  names = goals_from_raw(gid) or pbp_names.get(gid)
  if names:
    mx = max(Counter(names).values())
  elif total <= 1:
    mx = total
  else:
    continue
  rows.append({"gid": gid, "date": r.start_at_utc, "home": r.home_team, "away": r.away_team,
               "total": total, "double": mx >= 2})
d = pd.DataFrame(rows)

hist = []
for r in g.itertuples(index=False):
  hist.append((r.home_team, r.start_at_utc, int(r.game_id), int(r.score_h), int(r.score_a)))
  hist.append((r.away_team, r.start_at_utc, int(r.game_id), int(r.score_a), int(r.score_h)))
h = pd.DataFrame(hist, columns=["team", "ts", "gid", "gf", "ga"]).sort_values(["team", "ts"]).reset_index(drop=True)
h["tot"] = h.gf + h.ga
h["dbl"] = h.gid.map(d.set_index("gid")["double"])
grp = h.groupby("team", sort=False)
for c in ("gf", "tot"):
  h[f"{c}_m"] = grp[c].transform(lambda s: s.shift(1).rolling(N_WIN, min_periods=3).mean())
h["dbl_m"] = grp["dbl"].transform(lambda s: s.shift(1).rolling(N_WIN, min_periods=3).mean())
sub = h[h.gid.isin(d.gid)]
hh = sub.drop_duplicates("gid", keep="first").set_index("gid")
ha = sub.drop_duplicates("gid", keep="last").set_index("gid")
d["exp_total"] = (d.gid.map(hh.tot_m) + d.gid.map(ha.tot_m)) / 2
d["max_gf"] = np.maximum(d.gid.map(hh.gf_m), d.gid.map(ha.gf_m))
d["max_dbl"] = np.maximum(d.gid.map(hh.dbl_m), d.gid.map(ha.dbl_m))
d["low_team"] = d.home.isin(LOW_TEAMS) | d.away.isin(LOW_TEAMS)

mid = d.date.quantile(0.5)
print(f"матчей {len(d)} · база {(1 - d.double.mean()):.1%} · граница половин {mid.date()}")
print(f"при кэфе {BASE_ODDS} нужен винрейт ≥ {1 / BASE_ODDS:.1%}\n")

variants = {
  "A все": pd.Series(True, index=d.index),
  "C тотал<=5.0": d.exp_total <= 5.0,
  "E атаки<=2.5": d.max_gf <= 2.5,
  "I C+ТМ": (d.exp_total <= 5.0) & d.low_team,
  "L редкие дубли<=0.25": d.max_dbl <= 0.25,
  "M C+L": (d.exp_total <= 5.0) & (d.max_dbl <= 0.25),
}

stab, odds_rows = [], []
for name, mask in variants.items():
  s = d[mask.fillna(False)]
  n = len(s)
  if not n:
    continue
  w = int((~s.double).sum())
  p = w / n
  pv = binomtest(w, n, 1 / BASE_ODDS, alternative="greater").pvalue
  a, b = s[s.date <= mid], s[s.date > mid]
  stab.append({"фильтр": name, "n": n, "винрейт": f"{p:.1%}",
               "1-я пол.": f"{(1 - a.double.mean()):.1%} (n={len(a)})" if len(a) else "—",
               "2-я пол.": f"{(1 - b.double.mean()):.1%} (n={len(b)})" if len(b) else "—",
               "p-value": f"{pv:.4f}", "безубыт. кэф": f"{1 / p:.2f}",
               "устойчив": "да" if len(a) > 20 and len(b) > 20
                           and (1 - a.double.mean()) > 1 / BASE_ODDS
                           and (1 - b.double.mean()) > 1 / BASE_ODDS else "нет"})
  row = {"фильтр": name, "n": n}
  for o in ODDS_GRID:
    profit = w * STAKE * (o - 1) - (n - w) * STAKE
    row[f"{o:.2f}"] = f"{profit / (STAKE * n):+.1%}"
  odds_rows.append(row)

print("Устойчивость на половинах сезона (p-value односторонний против 1/1.45):")
print(pd.DataFrame(stab).to_string(index=False))
print("\nROI при разных коэффициентах — видно, с какого кэфа фильтр живёт:")
print(pd.DataFrame(odds_rows).to_string(index=False))
print(f"\nПоправка на 6 проверок: значимо при p < {0.05 / 6:.4f}.")
print("Практика: открой роспись 5-10 матчей с ожид. тоталом <= 5.0 и запиши реальный кэф")
print("на «Дубль - нет». Если он ниже безубыточного из таблицы — перевеса нет.")