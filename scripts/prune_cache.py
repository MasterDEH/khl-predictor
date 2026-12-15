# scripts/prune_cache.py — убираем из кэша незавершённые матчи текущего сезона,
# чтобы парсер перекачал именно их; завершённые и старые сезоны остаются в кэше.
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
g = pd.read_csv(ROOT / "data" / "processed" / "games.csv")
removed = 0
for r in g[g["season_end_year"] == 2027].itertuples(index=False):
  p = RAW / f"event_{int(r.game_id)}.json"
  if not p.exists():
    continue
  try:
    ev = json.loads(p.read_text(encoding="utf-8"))
    ev = ev.get("event", ev)
  except Exception:
    ev = {}
  state = str(ev.get("game_state_key") or ev.get("state") or "").lower()
  if "finished" not in state:
    p.unlink()
    removed += 1
for f in RAW.glob("schedule_*.json"):
  f.unlink()
print(f"pruned {removed} non-finished event caches + schedules")