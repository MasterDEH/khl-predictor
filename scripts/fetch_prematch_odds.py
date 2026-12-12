# scripts/fetch_prematch_odds.py — доматчевые коэффициенты Fonbet для будущих матчей
# запуск: python scripts/fetch_prematch_odds.py [--force] [--horizon 30]
#   --force      перезапросить все снимки, игнорируя кэш (добор недостающих линий прямо сейчас)
#   --horizon N  горизонт в днях; 0 = все будущие матчи без обрезки
"""
Источник: event_v2.json ДО начала матча (поле bets). В календаре events_v2 котировок нет.
Почему линий на сайте было меньше, чем на khl.ru:
  1) горизонт обрезал дальние матчи, у которых линия уже опубликована;
  2) снимок БЕЗ bets кэшировался на 6 часов и не перезапрашивался,
     хотя БК публиковал линию позже — новые линии не подхватывались.
Теперь: горизонт 30 дней по умолчанию (0 = все будущие), снимок без bets никогда не кэшируется,
снимок с линией освежается раз в 6 часов, --force перезапрашивает всё.
История линий сохраняется в data/processed/prematch_odds.csv (старые строки не теряются).
После прогона витрина подхватит линии сама: app.py мержит prematch_odds.csv в value-доску.
"""
import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from khl_parser import KHLClient, OUT_DIR, RAW_DIR, write_json

REFRESH_HOURS = 6  # снимок С линией считаем свежим столько часов


def future_events() -> list[dict]:
  # Будущие матчи из всех сохранённых расписаний, без дублей
  seen: dict[int, dict] = {}
  for f in sorted(RAW_DIR.glob("schedule_*.json")):
    data = json.loads(f.read_text(encoding="utf-8"))
    if isinstance(data, list):
      for e in data:
        if e.get("game_state_key") not in ("finished", "in_progress"):
          seen[e["id"]] = e
  return list(seen.values())


def match_name(e: dict) -> str:
  return e.get("name") or (
      f"{(e.get('team_a') or {}).get('name', '?')} — {(e.get('team_b') or {}).get('name', '?')}")


def main() -> None:
  ap = argparse.ArgumentParser(description="Доматчевые коэффициенты Fonbet из event_v2.bets")
  ap.add_argument("--force", action="store_true", help="игнорировать кэш снимков")
  ap.add_argument("--horizon", type=int, default=30, help="дней вперёд; 0 = все будущие")
  args = ap.parse_args()

  client = KHLClient()
  now = datetime.now(timezone.utc)
  limit = now + timedelta(days=args.horizon) if args.horizon > 0 else None

  todo = []
  for e in future_events():
    start = e.get("start_at")
    if not isinstance(start, (int, float)):
      continue
    dt = datetime.fromtimestamp(start / 1000, tz=timezone.utc)
    if limit is None or dt <= limit:
      todo.append((e, dt))
  todo.sort(key=lambda x: x[1])
  print(f"Будущих матчей в горизонте: {len(todo)}")

  rows, empty = [], []
  for e, dt in todo:
    gid = e["id"]
    path = RAW_DIR / f"prematch_{gid}.json"
    ev = None
    if path.exists() and not args.force:
      try:
        cached = json.loads(path.read_text(encoding="utf-8"))
      except Exception:
        cached = None
      if isinstance(cached, dict):
        age_h = (time.time() - path.stat().st_mtime) / 3600
        # кэшируем только снимки С линией; пустые перезапрашиваем каждый прогон
        if cached.get("bets") and age_h < REFRESH_HOURS:
          ev = cached
    if ev is None:
      payload = client.get("/event_v2.json", {"id": gid})
      ev = payload.get("event") if isinstance(payload, dict) else None
      if not isinstance(ev, dict) and isinstance(payload, dict) and "khl_id" in payload:
        ev = payload
      if not isinstance(ev, dict):
        print(f"  {gid}: нет event, пропуск")
        continue
      write_json(path, ev)

    bets = ev.get("bets") or {}
    if not bets:
      empty.append((gid, match_name(e), dt))
      continue
    rows.append({
        "game_id": gid,
        "start_at_utc": dt.isoformat(),
        "home_win_odds": bets.get("team_a_win"),
        "draw_odds": bets.get("draw"),
        "away_win_odds": bets.get("team_b_win"),
        "bookmaker_url": bets.get("url"),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(f"  ✓ {dt:%d.%m %H:%M} {match_name(e)}: "
          f"{bets.get('team_a_win')} / {bets.get('draw')} / {bets.get('team_b_win')}")

  # Дописываем к истории: линии уже сыгранных матчей сохраняем для бэктеста
  out_path = OUT_DIR / "prematch_odds.csv"
  history: dict[int, dict] = {}
  if out_path.exists():
    history = {int(r["game_id"]): r for r in pd.read_csv(out_path).to_dict("records")}
  for r in rows:
    history[r["game_id"]] = r
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  pd.DataFrame(list(history.values())).to_csv(out_path, index=False, encoding="utf-8-sig")

  print(f"\nЛиний снято/обновлено за прогон: {len(rows)}; всего в истории: {len(history)}")
  print(f"Сохранено: {out_path}")
  if empty:
    print(f"\nЕщё без линии ({len(empty)}) — БК опубликует ближе к матчу, подхватится следующим прогоном:")
    for gid, name, dt in empty[:12]:
      print(f"  · {dt:%d.%m %H:%M} {name} (id {gid})")
    if len(empty) > 12:
      print(f"  … и ещё {len(empty) - 12}")


if __name__ == "__main__":
  main()