# scripts/probe_prematch_odds.py — ищем доматчевые котировки в календаре
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

for f in sorted(RAW.glob("schedule_*.json")):
  events = json.loads(f.read_text(encoding="utf-8"))
  if not isinstance(events, list):
    continue
  future = [e for e in events if e.get("game_state_key") not in ("finished",)]
  print(f"\n=== {f.name}: всего {len(events)}, не сыграно {len(future)} ===")
  sample = (future or events)[-1]
  print("Ключи элемента:", ", ".join(sample.keys()))
  for k, v in sample.items():
    if any(h in k.lower() for h in ("bet", "odd", "koef", "coeff", "quota")):
      print(f"  {k} = {json.dumps(v, ensure_ascii=False)[:400]}")
  break