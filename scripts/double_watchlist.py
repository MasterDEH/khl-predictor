# scripts/double_watchlist.py — снайперский фильтр (бэктест + половины) и список матчей с минимальным кэфом.
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GAMES = ROOT / "data" / "processed" / "games.csv"
PBP = ROOT / "data" / "processed" / "play_by_play.csv"
PRED = ROOT / "data" / "features" / "next_predictions.csv"
RAW = ROOT / "data" / "raw"
SEASON_START = pd.Timestamp("2026-07-01", tz="UTC")
N_WIN = 10
STAKE = 10.0
GRID = [1.25, 1.30, 1.33, 1.35, 1.40, 1.45, 1.50]


def norm_name(s):
  s = re.sub(r"[^А-Яа-яЁёA-Za-z\-\s]", " ", str(s or ""))
  parts = [p for p in s.split() if len(p) > 1]
  return " ".join(sorted(p.lower() for p in parts[:3]))


def score_pair(v):
  m = re.search(r"(?<!\d)(\d+)\s*:\s*(\d+)(?!\d)", str(v or ""))
  return (int(m.group(1)), int(m.group(2))) if m else None


pbp_rows = defaultdict(list)
if PBP.exists():
  pbp = pd.read_csv(PBP)
  gcol = next((c for c in ("game_id", "match_id", "id") if c in pbp.columns), None)
  tcol = next((c for c in ("text", "description", "event_text") if c in pbp.columns), None)
  ycol = next((c for c in ("type", "event_type") if c in pbp.columns), None)
  acol = next((c for c in ("author", "player", "scorer", "player_name") if c in pbp.columns), None)
  scol = next((c for c in ("score", "current_score") if c in pbp.columns), None)
  if gcol:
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
      sc = score_pair(dd.get(scol)) if scol else None
      if sc is None:
        sc = score_pair(txt)
      if nm and sc:
        pbp_rows[int(dd[gcol])].append((sc, norm_name(nm)))


def match_goals(gid, home, away):
  recs = []
  p = RAW / f"event_{gid}.json"
  if p.exists():
    try:
      ev = json.loads(p.read_text(encoding="utf-8"))
      ev = ev.get("event", ev) if isinstance(ev, dict) else {}
      items = ev.get("goals")
      if isinstance(items, dict):
        items = items.get("items") or []
      for gg in items if isinstance(items, list) else []:
        if not isinstance(gg, dict):
          continue
        try:
          per = int(gg.get("period"))
        except (TypeError, ValueError):
          per = None
        if per == 5:
          continue
        sc = score_pair(gg.get("score") or gg.get("current_score") or gg.get("sscore"))
        a = gg.get("author") or gg.get("player") or {}
        nm = a.get("name") if isinstance(a, dict) else a
        nm = nm or gg.get("scorer") or gg.get("player_name")
        if sc and nm:
          recs.append((sc, norm_name(nm)))
    except Exception:
      recs = []
  if not recs:
    recs = pbp_rows.get(gid, [])
  recs = sorted(set(recs), key=lambda x: (x[0][0] + x[0][1], x[0][0]))
  out, prev = [], (0, 0)
  for (h, a), nm in recs:
    team = home if h > prev[0] and a == prev[1] else (away if a > prev[1] and h == prev[0] else None)
    if team:
      out.append((team, nm))
    prev = (h, a)
  return out


g = pd.read_csv(GAMES, parse_dates=["start_at_utc"])
g["start_at_utc"] = pd.to_datetime(g["start_at_utc"], utc=True)
fin = g[g.state == "finished"].dropna(subset=["score_h", "score_a"]).sort_values("start_at_utc")
cur = fin[fin.start_at_utc >= SEASON_START]

rows, dbl_events = [], []
for r in cur.itertuples(index=False):
  gid = int(r.game_id)
  goals = match_goals(gid, r.home_team, r.away_team)
  total = int(r.score_h) + int(r.score_a)
  if not goals and total > 1:
    continue
  per_team = defaultdict(Counter)
  for team, nm in goals:
    per_team[team][nm] += 1
  mx = max((max(c.values()) for c in per_team.values()), default=0)
  rows.append({"gid": gid, "date": r.start_at_utc, "home": r.home_team,
               "away": r.away_team, "double": mx >= 2})
  for team, cnt in per_team.items():
    for nm, k in cnt.items():
      if k >= 2:
        dbl_events.append({"date": r.start_at_utc, "team": team, "player": nm})

d = pd.DataFrame(rows)
de = pd.DataFrame(dbl_events).sort_values("date")
print(f"матчей с авторами: {len(d)} · база {(1 - d.double.mean()):.1%} · дублей-событий {len(de)}")

# сколько дублей уже было у игроков каждой команды ДО матча
prior = defaultdict(Counter)
snipe = {}
ei = 0
for r in d.itertuples(index=False):
  while ei < len(de) and de.iloc[ei].date < r.date:
    e = de.iloc[ei]
    prior[e.team][e.player] += 1
    ei += 1
  snipe[r.gid] = max(max(prior[r.home].values(), default=0),
                     max(prior[r.away].values(), default=0))
d["snipe"] = d.gid.map(snipe)

hist = []
for r in fin.itertuples(index=False):
  hist.append((r.home_team, r.start_at_utc, int(r.game_id), int(r.score_h)))
  hist.append((r.away_team, r.start_at_utc, int(r.game_id), int(r.score_a)))
h = pd.DataFrame(hist, columns=["team", "ts", "gid", "gf"]).sort_values(["team", "ts"]).reset_index(drop=True)
h["tot"] = h.groupby("gid")["gf"].transform("sum")
grp = h.groupby("team", sort=False)
for c in ("gf", "tot"):
  h[f"{c}_m"] = grp[c].transform(lambda s: s.shift(1).rolling(N_WIN, min_periods=3).mean())
s = h[h.gid.isin(d.gid)]
hh = s.drop_duplicates("gid", keep="first").set_index("gid")
ha = s.drop_duplicates("gid", keep="last").set_index("gid")
d["exp_total"] = (d.gid.map(hh.tot_m) + d.gid.map(ha.tot_m)) / 2
d["max_gf"] = np.maximum(d.gid.map(hh.gf_m), d.gid.map(ha.gf_m))

mid = d.date.quantile(0.5)
variants = {
  "E атаки<=2.5": d.max_gf <= 2.5,
  "C тотал<=5.0": d.exp_total <= 5.0,
  "S1 без снайпера (>=2 дублей)": d.snipe < 2,
  "S2 без снайпера (>=3 дублей)": d.snipe < 3,
  "E + S1": (d.max_gf <= 2.5) & (d.snipe < 2),
  "C + S1": (d.exp_total <= 5.0) & (d.snipe < 2),
}
out = []
be = {}
for name, mask in variants.items():
  x = d[mask.fillna(False)]
  n = len(x)
  if not n:
    continue
  p = 1 - x.double.mean()
  be[name] = 1 / p if p else np.nan
  a, b = x[x.date <= mid], x[x.date > mid]
  row = {"фильтр": name, "n": n, "винрейт": f"{p:.1%}",
         "1-я пол.": f"{(1 - a.double.mean()):.1%} (n={len(a)})" if len(a) else "—",
         "2-я пол.": f"{(1 - b.double.mean()):.1%} (n={len(b)})" if len(b) else "—",
         "безубыт. кэф": f"{1 / p:.2f}"}
  for o in GRID:
    w = int((~x.double).sum())
    row[f"{o:.2f}"] = f"{(w * (o - 1) - (n - w)) / n:+.1%}"
  out.append(row)
print("\nБэктест со снайперским фильтром:")
print(pd.DataFrame(out).to_string(index=False))

now = pd.Timestamp.now(tz="UTC")
team_now = h.groupby("team").tail(N_WIN).groupby("team")[["gf", "tot"]].mean()
sn_now = {t: max(c.values(), default=0) for t, c in prior.items()}
up = g[(g.state != "finished") & (g.start_at_utc > now)].sort_values("start_at_utc").head(20)
if up.empty and PRED.exists():
  pr = pd.read_csv(PRED, parse_dates=["date"])
  up = pr.rename(columns={"home_team_name": "home_team", "away_team_name": "away_team",
                          "date": "start_at_utc"}).head(20)
print("\nБлижайшие матчи: флаги и минимально приемлемый кэф")
wl = []
for r in up.itertuples(index=False):
  ht, at = r.home_team, r.away_team
  if ht not in team_now.index or at not in team_now.index:
    continue
  et = (team_now.loc[ht, "tot"] + team_now.loc[at, "tot"]) / 2
  mg = max(team_now.loc[ht, "gf"], team_now.loc[at, "gf"])
  sn = max(sn_now.get(ht, 0), sn_now.get(at, 0))
  flags = []
  need = []
  if mg <= 2.5:
    flags.append("E"); need.append(be.get("E атаки<=2.5", np.nan))
  if et <= 5.0:
    flags.append("C"); need.append(be.get("C тотал<=5.0", np.nan))
  if mg <= 2.5 and sn < 2:
    flags.append("E+S1"); need.append(be.get("E + S1", np.nan))
  wl.append({"матч": f"{ht} — {at}",
             "старт": pd.to_datetime(r.start_at_utc).tz_convert("Europe/Moscow").strftime("%d.%m %H:%M"),
             "ожид.тотал": round(et, 2), "макс.атака": round(mg, 2), "снайпер": sn,
             "флаги": ",".join(flags) or "—",
             "кэф не ниже": f"{max(need):.2f}" if need else "пропуск"})
print(pd.DataFrame(wl).to_string(index=False) if wl else "нет ближайших матчей в данных")
print("\nСтавим только если реальный кэф БК на «Дубль - нет» ВЫШЕ колонки «кэф не ниже».")