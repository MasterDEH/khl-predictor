# scripts/add_elo_to_features.py
"""
Добавить Elo-разницу в matches.csv для всех рынков.
Читает games.csv, считает Elo хронологически, записывает elo_diff в matches.csv.
"""
from pathlib import Path

import pandas as pd

ELO_START = 1500
ELO_K = 20


def add_elo():
  ROOT = Path(__file__).resolve().parents[1]
  PROCESSED = ROOT / "data" / "processed"
  FEATURES_DIR = ROOT / "data" / "features"

  games = pd.read_csv(PROCESSED / "games.csv", parse_dates=["start_at_utc"])
  features = pd.read_csv(FEATURES_DIR / "matches.csv", parse_dates=["date"])

  finished = games[games["state"] == "finished"].sort_values("start_at_utc").reset_index(drop=True)

  ratings: dict[int, float] = {}
  elo_diffs = []
  for game in finished.itertuples(index=False):
    home_id, away_id = game.home_team_id, game.away_team_id
    elo_h = ratings.get(home_id, ELO_START)
    elo_a = ratings.get(away_id, ELO_START)
    elo_diffs.append(elo_h - elo_a)
    expected = 1 / (1 + 10 ** (-(elo_h - elo_a) / 400))
    delta = ELO_K * (game.home_win - expected)
    ratings[home_id] = elo_h + delta
    ratings[away_id] = elo_a - delta

  features["elo_diff"] = elo_diffs
  features.to_csv(FEATURES_DIR / "matches.csv", index=False, encoding="utf-8-sig")
  print(f"Elo добавлен в {FEATURES_DIR / 'matches.csv'}")


if __name__ == "__main__":
  add_elo()