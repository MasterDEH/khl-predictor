# scripts/clear_pp_bet.py — снять PP-ставку с матча: удалить коэффициент и фиксацию.
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed" / "manual_odds.csv"
ids = [int(x) for x in sys.argv[1:]]
if not ids or not P.exists():
  raise SystemExit("использование: python scripts/clear_pp_bet.py GAME_ID [GAME_ID ...]")
df = pd.read_csv(P)
for c in ("pp_home", "pp_away", "pp_side", "pp_prob"):
  if c not in df.columns:
    df[c] = None
mask = df["game_id"].isin(ids)
df.loc[mask, ["pp_home", "pp_away", "pp_side", "pp_prob"]] = None
df.to_csv(P, index=False)
print(f"очищено строк: {int(mask.sum())}")
print(df[mask].to_string(index=False))