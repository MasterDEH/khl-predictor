# scripts/probe_bets.py — смотрим содержимое bets / transactions / видео-полей в сырых JSON
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
files = sorted(RAW.glob("event_*.json"))
print(f"event-файлов: {len(files)}")

with_bets = 0
sample_shown = False
for f in files:
  ev = json.loads(f.read_text(encoding="utf-8"))
  ev = ev.get("event", ev)
  bets = ev.get("bets")
  if bets:
    with_bets += 1
    if not sample_shown:
      print(f"\n=== Пример bets из {f.name} ===")
      print(json.dumps(bets, ensure_ascii=False, indent=2)[:2500])
      sample_shown = True
print(f"\nМатчей с непустым bets: {with_bets} из {len(files)}")

# Видео-доступность на свежем матче (последний файл)
ev = json.loads(files[-1].read_text(encoding="utf-8"))
ev = ev.get("event", ev)
print("\n=== Видео на последнем матче ===")
for key in ("iframe_url", "outer_url", "free", "has_video"):
  print(f"  {key}: {str(ev.get(key))[:140]}")
for key in ("condensed_game", "highlight"):
  obj = ev.get(key) or {}
  print(f"  {key}.iframe_url: {str(obj.get('iframe_url'))[:140]}")
g = (ev.get("goals") or [{}])[0]
q = g.get("quote") or {}
print(f"  goals[0].quote.iframe_url: {str(q.get('iframe_url'))[:140]}")