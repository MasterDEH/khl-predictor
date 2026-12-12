# scripts/parse_prematch_odds.py — доматчевые коэффициенты из календаря (schedule_*.json)
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

ODDS_KEYS = ("bets", "odds", "coefficients", "koefs")


def find_odds(event: dict) -> dict:
  # Ищем блок котировок в элементе календаря (имя поля уточняется probe'ом)
  for k in ODDS_KEYS:
    v = event.get(k)
    if isinstance(v, dict) and v:
      return v
  return {}


def main() -> None:
  rows = []
  for f in sorted(RAW.glob("schedule_*.json")):
    events = json.loads(f.read_text(encoding="utf-8"))
    if not isinstance(events, list):
      continue
    for e in events:
      b = find_odds(e)
      if not b:
        continue
      rows.append({
        "game_id": e.get("id"),
        "home_win_odds": b.get("team_a_win"),
        "draw_odds": b.get("draw"),
        "away_win_odds": b.get("team_b_win"),
        "bookmaker_url": b.get("url"),
      })
  if not rows:
    print("Доматчевых котировок в календаре не найдено — нужен probe_prematch_odds.py")
    return
  df = pd.DataFrame(rows).drop_duplicates("game_id")
  OUT.mkdir(parents=True, exist_ok=True)
  df.to_csv(OUT / "prematch_odds.csv", index=False, encoding="utf-8-sig")
  print(f"Сохранено {len(df)} строк доматчевых котировок: {OUT / 'prematch_odds.csv'}")


if __name__ == "__main__":
  main()