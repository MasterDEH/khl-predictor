# scripts/diag_double.py — что именно видит расчёт по конкретному матчу.
# запуск: python scripts/diag_double.py 3001849
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GAMES = ROOT / "data" / "processed" / "games.csv"
PBP = ROOT / "data" / "processed" / "play_by_play.csv"
RAW = ROOT / "data" / "raw"

gid = int(sys.argv[1])
g = pd.read_csv(GAMES)
row = g[g.game_id == gid]
if row.empty:
  raise SystemExit("матч не найден в games.csv")
r = row.iloc[0]
print(f"{r.home_team} — {r.away_team} · счёт {r.score_h}:{r.score_a} · "
      f"ОТ={getattr(r, 'went_ot', None)} Б={getattr(r, 'went_so', None)} · state={r.state}")
expected = int(r.score_h) + int(r.score_a) - (1 if getattr(r, "went_so", 0) == 1 else 0)
print(f"ожидаемо голов (без буллитов): {expected}\n")

p = RAW / f"event_{gid}.json"
print(f"RAW файл: {p} · существует: {p.exists()}")
if p.exists():
  ev = json.loads(p.read_text(encoding="utf-8"))
  ev = ev.get("event", ev)
  goals = ev.get("goals")
  if isinstance(goals, dict):
    goals = goals.get("items") or []
  goals = goals if isinstance(goals, list) else []
  print(f"  goals в кэше: {len(goals)}")
  for gg in goals:
    a = gg.get("author") or gg.get("player") or {}
    nm = a.get("name") if isinstance(a, dict) else a
    print(f"   score={gg.get('score')} period={gg.get('period')} author={nm!r}")

if PBP.exists():
  pbp = pd.read_csv(PBP)
  gcol = next((c for c in ("game_id", "match_id", "id") if c in pbp.columns), None)
  tcol = next((c for c in ("text", "description", "event_text") if c in pbp.columns), None)
  ycol = next((c for c in ("type", "event_type") if c in pbp.columns), None)
  acol = next((c for c in ("author", "player", "scorer", "player_name") if c in pbp.columns), None)
  scol = next((c for c in ("score", "current_score") if c in pbp.columns), None)
  sub = pbp[pbp[gcol] == gid]
  print(f"\nPBP строк всего: {len(sub)} · колонка автора: {acol}")
  pat = re.compile(r"\d+\s*:\s*\d+\.?\s*(?:№?\s*\d+[.)]\s*)?([А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+)")
  shown = 0
  for _, e in sub.iterrows():
    txt = str(e[tcol]) if tcol else ""
    typ = str(e[ycol]).lower() if ycol else ""
    low = txt.lower()
    is_goal = (typ in ("goal", "гол", "score") or low.startswith("гол")
               or "изменение счет" in low or "забрасывает" in low or "забивает" in low)
    if not is_goal:
      continue
    shown += 1
    nm = e[acol] if acol else None
    m = pat.search(txt)
    print(f"   score={e[scol] if scol else None!r} author_col={nm!r} "
          f"regex={'OK ' + m.group(1) if m else 'НЕ СРАБОТАЛ'}")
    print(f"     text: {txt}")
  print(f"  голевых строк: {shown}")