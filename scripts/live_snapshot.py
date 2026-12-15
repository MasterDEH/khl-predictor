# scripts/live_snapshot.py — снимок идущих матчей для вкладки Live
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://khl.api.webcaster.pro/api/khl_mobile"
UA = {"User-Agent": "KHL/4.11.2 (iPhone; iOS 16.3; Scale/2.00)", "Accept": "application/json"}
now = datetime.now(timezone.utc)
g = pd.read_csv(ROOT / "data" / "processed" / "games.csv", parse_dates=["start_at_utc"])
g["start_at_utc"] = pd.to_datetime(g["start_at_utc"], utc=True)
win = g[(g["start_at_utc"] >= now - timedelta(hours=4)) &
        (g["start_at_utc"] <= now + timedelta(minutes=30))]
matches = []
for r in win.itertuples(index=False):
  try:
    d = requests.get(BASE + "/event_v2.json", params={"id": r.game_id, "locale": "ru"},
                     headers=UA, timeout=20).json()
  except Exception:
    continue
  ev = d.get("event") if isinstance(d, dict) else None
  if not isinstance(ev, dict) and isinstance(d, dict) and "khl_id" in d:
    ev = d
  if not isinstance(ev, dict):
    continue
  state = str(ev.get("game_state_key") or ev.get("state") or "").lower()
  print(f"game {r.game_id}: state={state} period={ev.get('period')}")
  finished = "finished" in state
  live = ("in_progress" in state) or ("live" in state) or (ev.get("period") and not finished)
  if not live or finished:
    continue
  matches.append({
      "home": (ev.get("team_a") or {}).get("name", "?"),
      "away": (ev.get("team_b") or {}).get("name", "?"),
      "score": ev.get("sscore") or ev.get("score") or "—",
      "period": ev.get("period", "?"),
      "events": (ev.get("text_events") or [])[-15:],
  })
out = ROOT / "data" / "live.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"matches": matches, "updated_at": now.isoformat()}, ensure_ascii=False))
print(f"live matches: {len(matches)}")