# scripts/probe_khl.py
import json
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "probe"
OUT.mkdir(parents=True, exist_ok=True)
WC = "https://khl.api.webcaster.pro/api/khl_mobile"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

def dump(obj, limit=1500):
  print(json.dumps(obj, ensure_ascii=False, indent=1)[:limit])

def get(name, params):
  path = OUT / f"{name}.json"
  if path.exists():
    return json.loads(path.read_text(encoding="utf-8"))
  r = requests.get(f"{WC}/{name}", params=params, headers=HEADERS, timeout=30)
  r.raise_for_status()
  data = r.json()
  path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
  return data

events = get("events_v2.json", {"stage_id": 370, "page": 1, "locale": "ru"})
print("events:", type(events).__name__, "len =", len(events))
item = events[0]
print("--- klyuchi elementa spiska ---")
print(list(item) if isinstance(item, dict) else type(item).__name__)
ev = item.get("event", item) if isinstance(item, dict) else {}
print("--- klyuchi event ---")
print(list(ev)[:40])
unwrap = lambda e: e.get("event") or e
print("type_id:", Counter(str(unwrap(e).get("type_id")) for e in events))
print("state:", Counter(str(unwrap(e).get("game_state_key")) for e in events))
print("--- pervyy element ---")
dump(item)

data = get("data.json", {"locale": "ru"})
sv = data.get("stages_v2")
print("--- stages_v2:", type(sv).__name__)
first = next(iter(sv.values())) if isinstance(sv, dict) else sv[0]
dump(first, 700)

detail = get("event_v2.json", {"id": ev.get("id"), "locale": "ru"})
body = detail.get("event", detail) if isinstance(detail, dict) else {}
print("--- event_v2 klyuchi ---")
print(list(body)[:40])
for key in ("goals", "violations", "text_events"):
  v = body.get(key)
  print(key, "->", type(v).__name__,
        len(v) if isinstance(v, (list, dict)) else "-")
if isinstance(body.get("goals"), list) and body["goals"]:
  print("--- pervyy gol ---")
  dump(body["goals"][0], 600)