# scripts/diag_double_api.py — что API реально отдаёт по матчу: id, команды, статус, счёт, авторы голов.
# запуск: python scripts/diag_double_api.py 3001787
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
GAMES = ROOT / "data" / "processed" / "games.csv"
BASE = "https://khl.api.webcaster.pro/api/khl_mobile"
UA = {"User-Agent": "KHL/4.11.2 (iPhone; iOS 16.3; Scale/2.00)", "Accept": "application/json"}
gid = int(sys.argv[1])


def get(url, **params):
  try:
    r = requests.get(BASE + url, params={"locale": "ru", **params}, headers=UA, timeout=25)
  except Exception as e:
    return None, f"сетевая ошибка: {e}"
  try:
    return r.status_code, r.json()
  except Exception:
    return r.status_code, r.text[:300]


def unwrap(payload):
  if isinstance(payload, dict):
    ev = payload.get("event")
    if isinstance(ev, dict):
      return ev
    if "id" in payload or "khl_id" in payload:
      return payload
  return None


def show(ev, label):
  print(f"\n--- {label} ---")
  if not isinstance(ev, dict):
    print("  карточки нет")
    return
  ta, tb = ev.get("team_a") or {}, ev.get("team_b") or {}
  print(f"  id={ev.get('id')} khl_id={ev.get('khl_id')} match_id={ev.get('match_id')}")
  print(f"  команды: {ta.get('name')} — {tb.get('name')}")
  print(f"  game_state_key={ev.get('game_state_key')!r} state={ev.get('state')!r} period={ev.get('period')!r}")
  print(f"  sscore={ev.get('sscore')!r} score={ev.get('score')!r} "
        f"team scores: {ta.get('score')} : {tb.get('score')}")
  goals = ev.get("goals")
  if isinstance(goals, dict):
    goals = goals.get("items") or goals.get("goals") or []
  goals = goals if isinstance(goals, list) else []
  print(f"  goals: {len(goals)}")
  for gg in goals:
    if not isinstance(gg, dict):
      continue
    a = gg.get("author") or gg.get("player") or {}
    nm = a.get("name") if isinstance(a, dict) else a
    nm = nm or gg.get("scorer") or gg.get("player_name")
    print(f"     score={gg.get('score')} period={gg.get('period')} author={nm!r}")
  te = ev.get("text_events")
  if isinstance(te, dict):
    te = te.get("items") or te.get("events") or []
  te = te if isinstance(te, list) else []
  goal_rows = [e for e in te if isinstance(e, dict)
               and ("гол" in str(e.get("text") or "").lower()
                    or "изменение счет" in str(e.get("text") or "").lower())]
  print(f"  text_events: {len(te)}, голевых строк: {len(goal_rows)}")
  for e in goal_rows[:8]:
    print(f"     type={e.get('type')!r} score={e.get('score')!r} text={str(e.get('text'))[:110]!r}")


expected = None
if GAMES.exists():
  g = pd.read_csv(GAMES)
  row = g[g.game_id == gid]
  if not row.empty:
    r = row.iloc[0]
    expected = (r.home_team, r.away_team)
    print(f"games.csv: {r.home_team} — {r.away_team} · {r.start_at_utc} · "
          f"state={r.state} счёт={r.score_h}:{r.score_a}")

code, payload = get("/event_v2.json", id=gid)
print(f"\nпрямой запрос event_v2?id={gid}: HTTP {code}")
if isinstance(payload, dict):
  print(f"  ключи ответа: {list(payload.keys())[:12]}")
ev = unwrap(payload)
show(ev, "прямой запрос по id")

if isinstance(ev, dict):
  ta, tb = ev.get("team_a") or {}, ev.get("team_b") or {}
  names = (ta.get("name"), tb.get("name"))
  id_hit = str(ev.get("id")) == str(gid)
  khl_hit = str(ev.get("khl_id")) == str(gid)
  print(f"\n  id совпал: {id_hit} · khl_id совпал: {khl_hit}")
  if expected and names != expected:
    print(f"  ⚠️ КОЛЛИЗИЯ: ожидали {expected}, API вернул {names} — это ДРУГОЙ матч")
  elif expected:
    print("  ✅ команды совпадают с games.csv")

year = datetime.now().year if datetime.now().month >= 7 else datetime.now().year - 1
for season in (year, year + 1, year - 1):
  found, pages = None, 0
  for page in range(1, 41):
    code, payload = get("/events_v2.json", season=season, stage="regular", page=page)
    if code != 200 or not isinstance(payload, (dict, list)):
      break
    rows = (payload.get("events") or payload.get("data") or payload.get("items") or []) \
      if isinstance(payload, dict) else payload
    if not rows:
      break
    pages += 1
    for row in rows:
      e = row.get("event") if isinstance(row, dict) and isinstance(row.get("event"), dict) else row
      if not isinstance(e, dict):
        continue
      if str(e.get("khl_id")) == str(gid) or str(e.get("match_id")) == str(gid):
        found = e.get("id")
        break
    if found:
      break
  print(f"\nрасписание season={season}: страниц {pages}, найден event.id={found}")
  if found:
    code, payload = get("/event_v2.json", id=found)
    show(unwrap(payload), f"по event.id={found} из расписания season={season}")
    break