# scripts/probe_odds.py — смотрим, есть ли котировки и видео в уже сохранённых сырых JSON
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

ODDS_HINTS = ("odd", "koef", "coeff", "bet", "stavka", "line", "total", "fora", "quota", "quote")
VIDEO_HINTS = ("m3u8", "iframe", "feed_url", "yandex_id", "broadcast", "video")

files = sorted(RAW.glob("event_*.json"))
print(f"Сырых event-файлов: {len(files)}")
if not files:
  print("Нет data/raw/event_*.json — сначала собери детали матчей парсером.")
  raise SystemExit

sample = json.loads(files[len(files) // 2].read_text(encoding="utf-8"))
event = sample.get("event", sample)

def scan(obj, prefix=""):
  hits = []
  if isinstance(obj, dict):
    for k, v in obj.items():
      key = f"{prefix}.{k}" if prefix else k
      low = k.lower()
      if any(h in low for h in ODDS_HINTS):
        hits.append(("ODDS?", key, str(v)[:120]))
      if any(h in low for h in VIDEO_HINTS):
        hits.append(("VIDEO?", key, str(v)[:120]))
      hits += scan(v, key)
  elif isinstance(obj, list) and obj:
    hits += scan(obj[0], prefix + "[0]")
  return hits

hits = scan(event)
print("\nПоля-кандидаты (котировки / видео):")
for tag, key, val in hits[:60]:
  print(f"  {tag:7s} {key} = {val}")
if not hits:
  print("  ничего похожего не найдено — котировок в этом API, видимо, нет.")

print("\nКлючи верхнего уровня event:")
print(", ".join(list(event.keys())[:80]))