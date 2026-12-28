# scripts/double_bet_check.py — проверка матча с реальным кэфом, журнал ставок и расчёт результатов.
# Проверка:  python scripts/double_bet_check.py "Амур:Адмирал:1.52" "Барыс:Трактор:1.57"
# Расчёт:    python scripts/double_bet_check.py --settle
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GAMES = ROOT / "data" / "processed" / "games.csv"
PBP = ROOT / "data" / "processed" / "play_by_play.csv"
RAW = ROOT / "data" / "raw"
LOG = ROOT / "data" / "processed" / "double_bets.csv"
SEASON_START = pd.Timestamp("2026-07-01", tz="UTC")
STAKE = 10.0
N_WIN = 10
LOW_TEAMS = {"Амур", "Адмирал", "Нефтехимик", "ХК Сочи", "Сочи", "Лада"}
LOG_COLS = ["logged_at", "gid", "home", "away", "odds", "flags", "p_est", "stake"]


def norm_name(s):
  s = re.sub(r"[^А-Яа-яЁёA-Za-z\-\s]", " ", str(s or ""))
  parts = [p for p in s.split() if len(p) > 1]
  return " ".join(sorted(p.lower() for p in parts[:3]))


def wilson_lo(k, n, z=1.96):
  if not n:
    return 0.0
  p = k / n
  d = 1 + z * z / n
  c = (p + z * z / (2 * n)) / d
  h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  return max(0.0, c - h)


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


def max_by_player(gid):
  p = RAW / f"event_{gid}.json"
  names = []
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
        a = gg.get("author") or gg.get("player") or {}
        nm = a.get("name") if isinstance(a, dict) else a
        nm = nm or gg.get("scorer") or gg.get("player_name")
        if nm:
          names.append(norm_name(nm))
    except Exception:
      names = []
  if not names:
    names = pbp_names.get(gid, [])
  return max(Counter(names).values()) if names else None


g = pd.read_csv(GAMES, parse_dates=["start_at_utc"])
g["start_at_utc"] = pd.to_datetime(g["start_at_utc"], utc=True)
fin = g[g.state == "finished"].dropna(subset=["score_h", "score_a"]).sort_values("start_at_utc")
cur = fin[fin.start_at_utc >= SEASON_START]

rows = []
for r in cur.itertuples(index=False):
  gid = int(r.game_id)
  mx = max_by_player(gid)
  total = int(r.score_h) + int(r.score_a)
  if mx is None:
    if total > 1:
      continue
    mx = total
  rows.append({"gid": gid, "date": r.start_at_utc, "home": r.home_team,
               "away": r.away_team, "double": mx >= 2})
d = pd.DataFrame(rows)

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
d["low_team"] = d.home.isin(LOW_TEAMS) | d.away.isin(LOW_TEAMS)

masks = {
  "E": d.max_gf <= 2.5,
  "C": d.exp_total <= 5.0,
  "I": (d.exp_total <= 5.0) & d.low_team,
}
stats = {}
for name, m in masks.items():
  x = d[m.fillna(False)]
  n = len(x)
  w = int((~x.double).sum())
  stats[name] = {"n": n, "p": w / n if n else 0.0, "lo": wilson_lo(w, n)}
print("Исторические винрейты фильтров:",
      {k: f"{v['p']:.1%} (n={v['n']}, CI_low {v['lo']:.1%})" for k, v in stats.items()})

team_now = h.groupby("team").tail(N_WIN).groupby("team")[["gf", "tot"]].mean()


def settle():
  if not LOG.exists():
    print("журнал пуст")
    return
  lg = pd.read_csv(LOG)
  out = []
  for r in lg.itertuples(index=False):
    gid = int(r.gid) if pd.notna(r.gid) else None
    if gid is None:
      cand = fin[(fin.home_team == r.home) & (fin.away_team == r.away)]
      gid = int(cand.iloc[0].game_id) if len(cand) else None
    if gid is None or gid not in set(fin.game_id):
      out.append({"матч": f"{r.home} — {r.away}", "кэф": r.odds, "статус": "не сыгран", "прибыль": None})
      continue
    mx = max_by_player(gid)
    row = fin[fin.game_id == gid].iloc[0]
    total = int(row.score_h) + int(row.score_a)
    if mx is None:
      mx = total if total <= 1 else None
    if mx is None:
      out.append({"матч": f"{r.home} — {r.away}", "кэф": r.odds, "статус": "нет авторов", "прибыль": None})
      continue
    win = mx < 2
    profit = r.stake * (r.odds - 1) if win else -r.stake
    out.append({"матч": f"{r.home} — {r.away}", "кэф": r.odds,
                "статус": "✅ без дубля" if win else "❌ дубль", "прибыль": round(profit, 2)})
  t = pd.DataFrame(out)
  print(t.to_string(index=False))
  done = t[t.прибыль.notna()]
  if len(done):
    st = lg.stake.sum() if len(done) == len(lg) else done.прибыль.count() * STAKE
    print(f"\nрассчитано {len(done)} · прибыль {done.прибыль.sum():+.2f} ₽ · "
          f"ROI {done.прибыль.sum() / (STAKE * len(done)):+.1%}")


if "--settle" in sys.argv:
  settle()
  raise SystemExit

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if not args:
  print('использование: python scripts/double_bet_check.py "Хозяева:Гости:кэф" ...')
  raise SystemExit

now = pd.Timestamp.now(tz="UTC")
lg = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=LOG_COLS)
res = []
for a in args:
  try:
    home, away, odds = a.split(":")
    odds = float(odds.replace(",", "."))
  except ValueError:
    print(f"пропуск аргумента {a}: формат Хозяева:Гости:кэф")
    continue
  home, away = home.strip(), away.strip()
  if home not in team_now.index or away not in team_now.index:
    print(f"{home} — {away}: нет истории по командам, пропускаем")
    continue
  et = (team_now.loc[home, "tot"] + team_now.loc[away, "tot"]) / 2
  mg = max(team_now.loc[home, "gf"], team_now.loc[away, "gf"])
  low = home in LOW_TEAMS or away in LOW_TEAMS
  ok = []
  if mg <= 2.5:
    ok.append("E")
  if et <= 5.0:
    ok.append("C")
  if et <= 5.0 and low:
    ok.append("I")
  best = max(ok, key=lambda k: stats[k]["p"]) if ok else None
  p = stats[best]["p"] if best else 1 - d.double.mean()
  lo = stats[best]["lo"] if best else wilson_lo(int((~d.double).sum()), len(d))
  ev = p * odds - 1
  verdict = "СТАВИМ" if ok and lo > 1 / odds else ("тонко" if ok and ev > 0 else "ПРОПУСК")
  gid = None
  up = g[(g.state != "finished") & (g.home_team == home) & (g.away_team == away) &
         (g.start_at_utc > now)].sort_values("start_at_utc")
  if len(up):
    gid = int(up.iloc[0].game_id)
  res.append({"матч": f"{home} — {away}", "кэф": odds, "ожид.тотал": round(et, 2),
              "макс.атака": round(mg, 2), "флаги": ",".join(ok) or "—",
              "фильтр": best or "нет", "p": f"{p:.1%}", "CI_low": f"{lo:.1%}",
              "ROI ожид.": f"{ev:+.1%}", "решение": verdict})
  if verdict != "ПРОПУСК":
    lg = pd.concat([lg, pd.DataFrame([{"logged_at": now.isoformat(), "gid": gid, "home": home,
                                       "away": away, "odds": odds, "flags": ",".join(ok),
                                       "p_est": p, "stake": STAKE}])], ignore_index=True)
print()
print(pd.DataFrame(res).to_string(index=False))
LOG.parent.mkdir(parents=True, exist_ok=True)
lg.to_csv(LOG, index=False)
print(f"\nжурнал: {LOG} · записей {len(lg)} · расчёт результатов: --settle")