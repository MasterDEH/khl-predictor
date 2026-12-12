# scripts/check_consistency.py
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
games = pd.read_csv(P / "games.csv")
goals = pd.read_csv(P / "goals.csv")
tot = pd.read_csv(P / "player_season_totals.csv")

# голы без буллитов = счёт минус победный буллит
g = (goals[goals["is_shootout"] == 0]
     .groupby(["game_id", "side"]).size().unstack(fill_value=0))
j = games.set_index("game_id").join(g, how="left")
so_home = ((j["went_so"] == 1) & (j["score_h"] > j["score_a"])).astype(int)
so_away = ((j["went_so"] == 1) & (j["score_h"] < j["score_a"])).astype(int)
bad = ((j["home"].fillna(0) != j["score_h"] - so_home)
       | (j["away"].fillna(0) != j["score_a"] - so_away))
print("raskhozhdeniy golov so schetom:", int(bad.sum()))
print("\ngp igrokov (u osnovy dolzhno byt' do 68):")
print(tot["gp"].describe().to_string())