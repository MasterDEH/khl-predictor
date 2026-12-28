# scripts/experiment_double_no.py — «Дубль - нет» по текущему сезону: базовый расчёт и фильтры.
# Проигрыш = любой игрок забил 2+ шайбы. Буллиты (5-й период) не учитываются.
# Запуск: python scripts/experiment_double_no.py [коэффициент]   (по умолчанию 1.45)
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GAMES = ROOT / "data" / "processed" / "games.csv"
TGS = ROOT / "data" / "processed" / "team_game_stats.csv"
PBP = ROOT / "data" / "processed" / "play_by_play.csv"
RAW = ROOT / "data" / "raw"
SEASON_START = pd.Timestamp("2026-07-01", tz="UTC")
STAKE = 10.0
ODDS = float(sys.argv[1]) if len(sys.argv) > 1 else 1.45
N_WIN = 10
LOW_TEAMS = {"Амур", "Адмирал", "Нефтехимик", "ХК Сочи", "Сочи", "Лада"}


def norm_name(s):
  s = re.sub(r"[^А-Яа-яЁёA-Za-z\-\s]", " ", str(s or ""))
  parts = [p for p in s.split() if len(p) > 1]
  return " ".join(sorted(p.lower() for p in parts[:3]))


def wilson(k, n, z=1.96):
  if not n:
    return 0.0, 0.0
  p = k / n
  d = 1 + z * z / n
  c = (p + z * z / (2 * n)) / d
  h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  return max(0.0, c - h), min(1.0, c + h)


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
  for g in items:
    if not isinstance(g, dict):
      continue
    try:
      per = int(g.get("period"))
    except (TypeError, ValueError):
      per = None
    if per == 5:
      continue
    a = g.get("author") or g.get("player") or {}
    nm = a.get("name") if isinstance(a, dict) else a
    nm = nm or g.get("scorer") or g.get("player_name")
    if nm:
      names.append(norm_name(nm))
  return names or None


g = pd.read_csv(GAMES, parse_dates=["start_at_utc"])
g["start_at_utc"] = pd.to_datetime(g["start_at_utc"], utc=True)
g = g[(g.state == "finished")].dropna(subset=["score_h", "score_a"]).sort_values("start_at_utc")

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
      d = r._asdict()
      txt = str(d.get(tcol) or "") if tcol else ""
      typ = str(d.get(ycol) or "").lower() if ycol else ""
      low = txt.lower()
      is_goal = (typ in ("goal", "гол", "score") or low.startswith("гол")
                 or "изменение счет" in low or "забрасывает" in low or "забивает" in low)
      if not is_goal:
        continue
      nm = d.get(acol) if acol else None
      if not nm:
        m = pat.search(txt)
        nm = m.group(1) if m else None
      if nm:
        pbp_names.setdefault(int(d[gcol]), []).append(norm_name(nm))

cur = g[g.start_at_utc >= SEASON_START].copy()
rows, src_raw, src_pbp, src_total, unknown = [], 0, 0, 0, 0
for r in cur.itertuples(index=False):
  gid = int(r.game_id)
  total = int(r.score_h) + int(r.score_a)
  names = goals_from_raw(gid)
  if names:
    src_raw += 1
  elif gid in pbp_names:
    names = pbp_names[gid]
    src_pbp += 1
  if names:
    mx = max(Counter(names).values())
  elif total <= 1:
    mx = total
    src_total += 1
  else:
    unknown += 1
    continue
  rows.append({"gid": gid, "date": r.start_at_utc, "home": r.home_team, "away": r.away_team,
               "total": total, "max_by_player": mx, "double": mx >= 2})

d = pd.DataFrame(rows)
print(f"сезон с {SEASON_START.date()}: матчей {len(cur)}, распознано {len(d)} "
      f"(raw {src_raw}, pbp {src_pbp}, по счёту {src_total}), без авторов пропущено {unknown}")
if d.empty:
  raise SystemExit("нет данных об авторах голов — запусти refresh, чтобы наполнился data/raw")

# Предматчевые rolling-признаки (только прошлые матчи, shift(1))
hist = []
for r in g.itertuples(index=False):
  hist.append((r.home_team, r.start_at_utc, int(r.game_id), int(r.score_h), int(r.score_a)))
  hist.append((r.away_team, r.start_at_utc, int(r.game_id), int(r.score_a), int(r.score_h)))
h = pd.DataFrame(hist, columns=["team", "ts", "gid", "gf", "ga"]).sort_values(["team", "ts"]).reset_index(drop=True)
h["tot"] = h.gf + h.ga
dbl = d.set_index("gid")["double"]
h["dbl"] = h.gid.map(dbl)
grp = h.groupby("team", sort=False)
h["prior"] = grp.cumcount()
for c in ("gf", "ga", "tot"):
  h[f"{c}_m"] = grp[c].transform(lambda s: s.shift(1).rolling(N_WIN, min_periods=3).mean())
h["dbl_m"] = grp["dbl"].transform(lambda s: s.shift(1).rolling(N_WIN, min_periods=3).mean())
hh = h[h.gid.isin(d.gid)].drop_duplicates("gid", keep="first").set_index("gid")
ha = h[h.gid.isin(d.gid)].drop_duplicates("gid", keep="last").set_index("gid")
d["h_gf"] = d.gid.map(hh.gf_m); d["a_gf"] = d.gid.map(ha.gf_m)
d["h_tot"] = d.gid.map(hh.tot_m); d["a_tot"] = d.gid.map(ha.tot_m)
d["h_dbl"] = d.gid.map(hh.dbl_m); d["a_dbl"] = d.gid.map(ha.dbl_m)
d["exp_total"] = (d.h_tot + d.a_tot) / 2
d["max_gf"] = d[["h_gf", "a_gf"]].max(axis=1)
d["max_dbl"] = d[["h_dbl", "a_dbl"]].max(axis=1)
d["low_team"] = d.home.isin(LOW_TEAMS) | d.away.isin(LOW_TEAMS)

base_p = 1 - d.double.mean()
print(f"\nБАЗА: матчей {len(d)}, с дублем {int(d.double.sum())} ({d.double.mean():.1%}), "
      f"«Дубль - нет» проходит {base_p:.1%}")
print(f"безубыточный кэф = {1 / base_p:.2f}; при кэфе {ODDS:.2f} нужен винрейт ≥ {1 / ODDS:.1%}")

variants = {
  "A все матчи": pd.Series(True, index=d.index),
  "B ожид. тотал <= 4.5": d.exp_total <= 4.5,
  "C ожид. тотал <= 5.0": d.exp_total <= 5.0,
  "D ожид. тотал <= 5.5": d.exp_total <= 5.5,
  "E обе атаки <= 2.5 гола": d.max_gf <= 2.5,
  "F есть ТМ-команда": d.low_team,
  "G обе команды редкие дубли": d.max_dbl <= 0.15,
  "H C + G": (d.exp_total <= 5.0) & (d.max_dbl <= 0.15),
  "I ожид. тотал <= 5.0 + ТМ-команда": (d.exp_total <= 5.0) & d.low_team,
  "J постфактум тотал <= 4 (НЕ ставить)": d.total <= 4,
  "K постфактум тотал <= 5 (НЕ ставить)": d.total <= 5,
}

out = []
for name, mask in variants.items():
  s = d[mask.fillna(False)]
  n = len(s)
  if not n:
    continue
  w = int((~s.double).sum())
  p = w / n
  lo, hi = wilson(w, n)
  profit = w * STAKE * (ODDS - 1) - (n - w) * STAKE
  out.append({"фильтр": name, "матчей": n, "дублей": int(s.double.sum()),
              "винрейт": f"{p:.1%}", "CI95": f"[{lo:.0%}, {hi:.0%}]",
              "прибыль ₽": round(profit, 2), "ROI": f"{profit / (STAKE * n):+.1%}",
              "безубыт. кэф": f"{1 / p:.2f}" if p else "—",
              "valuy при кэфе": "ДА" if lo > 1 / ODDS else "нет"})
print(f"\nСтавка {STAKE:.0f} ₽, кэф {ODDS:.2f}:")
print(pd.DataFrame(out).to_string(index=False))

top = Counter()
for r in cur.itertuples(index=False):
  names = goals_from_raw(int(r.game_id)) or pbp_names.get(int(r.game_id)) or []
  for nm, cnt in Counter(names).items():
    if cnt >= 2:
      top[nm] += 1
print("\nКто чаще делает дубли (топ-10):")
for nm, c in top.most_common(10):
  print(f"  {nm}: {c}")
print("\nJ и K — диагностика post-factum: тотал известен только после матча, ставить по ним нельзя.")
print("Валуй засчитываем, только если нижняя граница CI выше 1/кэф и матчей >= 100.")