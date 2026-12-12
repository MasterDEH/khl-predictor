# scripts/check_data.py
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
games = pd.read_csv(ROOT / "data" / "processed" / "games.csv")
goals = pd.read_csv(ROOT / "data" / "processed" / "goals.csv")

home = games.groupby("home_team").size()
away = games.groupby("away_team").size()
print("matchey na komandu (dolzhno byt' 68):")
print(home.add(away, fill_value=0).sort_values().to_string())

print("\nsituatsii golov:")
print(goals["situation"].value_counts().to_string())
print("\nsyrye statusy -> situatsiya:")
print(goals[["status", "status_abbr", "situation"]]
      .drop_duplicates().to_string(index=False))