"""
Построение признаков и целей для моделей КХЛ.
Читает: games.csv, team_game_stats.csv, penalties.csv из data/processed/
Пишет: data/features/matches.csv — одна строка на сыгранный матч.
Цель продакшена: target_home_win. Остальные цели сохранены для отчёта об отрицательных результатах.
Признаки: Elo до матча, overall rolling 10, домашняя/дорожная форма (5), отдых, b2b, сыгранные игры.
Всё считается только по матчам ДО даты целевого — никаких утечек из будущего.
Хелперы экспортируются для scripts/predict_next.py, чтобы признаки были идентичны.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ELO_START = 1500
ELO_K = 20

# Колонки продакшен-модели home_win (порядок важен для сохранения/загрузки scaler)
FEATURE_COLS = [
  "elo_diff",
  "diff_last10_gf", "diff_last10_ga", "diff_last10_shots", "diff_last10_sv_pct", "diff_last10_wins",
  "home_hf_gf", "home_hf_ga", "away_rf_gf", "away_rf_ga",
  "diff_hf_gf_vs_rf_ga", "diff_rf_gf_vs_hf_ga",
  "diff_rest_days", "home_b2b", "away_b2b", "home_gp", "away_gp",
]
# Признаки рынка «победитель в большинстве» (сравнение, не тотал)
PP_HOME_COLS = [
  "elo_diff", "diff_last10_pp_gf", "diff_last10_pp_ga",
  "diff_last10_minors", "diff_last10_minors_against",
]
ROLL_KEYS = ("gf", "ga", "wins", "shots", "sv_pct")


def game_side_tables(games: pd.DataFrame, stats: pd.DataFrame, penalties: pd.DataFrame) -> pd.DataFrame:
  # Броски, голы в большинстве, удаления и минуты обеих сторон по каждому матчу
  shots = stats.pivot_table(index="game_id", columns="side", values="shots")
  shots.columns = [f"shots_{s}" for s in shots.columns]
  pp = stats.pivot_table(index="game_id", columns="side", values="goals_pp")
  pp.columns = [f"pp_gf_{s}" for s in pp.columns]
  pen = penalties.copy()
  pen["is_minor"] = (pen["minutes"] == 2).astype(int)
  agg = pen.groupby(["game_id", "side"]).agg(minors=("is_minor", "sum"), pim=("minutes", "sum"))
  minors = agg["minors"].unstack(fill_value=0)
  minors.columns = [f"minors_{s}" for s in minors.columns]
  pim = agg["pim"].unstack(fill_value=0)
  pim.columns = [f"pim_{s}" for s in pim.columns]
  out = games.merge(shots, left_on="game_id", right_index=True, how="left")
  out = out.merge(pp, left_on="game_id", right_index=True, how="left")
  out = out.merge(minors, left_on="game_id", right_index=True, how="left")
  out = out.merge(pim, left_on="game_id", right_index=True, how="left")
  for col in ("shots_home", "shots_away", "pp_gf_home", "pp_gf_away",
              "minors_home", "minors_away", "pim_home", "pim_away"):
    out[col] = out[col].fillna(0)
  return out


def team_history(games: pd.DataFrame, team_id: int) -> pd.DataFrame:
  # Матчи команды хронологически: свои/чужие голы, броски, большинство, удаления, исход
  mask = (games["home_team_id"] == team_id) | (games["away_team_id"] == team_id)
  tg = games[mask].copy()
  is_home = tg["home_team_id"] == team_id
  tg["gf"] = np.where(is_home, tg["score_h"], tg["score_a"])
  tg["ga"] = np.where(is_home, tg["score_a"], tg["score_h"])
  tg["sf"] = np.where(is_home, tg["shots_home"], tg["shots_away"])
  tg["sa"] = np.where(is_home, tg["shots_away"], tg["shots_home"])
  tg["pp_gf"] = np.where(is_home, tg["pp_gf_home"], tg["pp_gf_away"])
  tg["pp_ga"] = np.where(is_home, tg["pp_gf_away"], tg["pp_gf_home"])
  tg["minors"] = np.where(is_home, tg["minors_home"], tg["minors_away"])
  tg["minors_against"] = np.where(is_home, tg["minors_away"], tg["minors_home"])
  tg["pim"] = np.where(is_home, tg["pim_home"], tg["pim_away"])
  tg["was_home"] = is_home
  tg["win"] = np.where(is_home, tg["home_win"] == 1, tg["home_win"] == 0)
  return tg


def rolling_features(history: pd.DataFrame, prefix: str) -> dict:
  # Overall форма за последние 10 игр
  out = {}
  last = history.tail(10)
  if last.empty:
    for name in ROLL_KEYS + ("pp_gf", "pp_ga", "minors", "minors_against", "pim"):
      out[f"{prefix}_last10_{name}"] = None
    return out
  sa_sum = float(last["sa"].sum())
  out[f"{prefix}_last10_gf"] = round(float(last["gf"].mean()), 3)
  out[f"{prefix}_last10_ga"] = round(float(last["ga"].mean()), 3)
  out[f"{prefix}_last10_wins"] = int(last["win"].sum())
  out[f"{prefix}_last10_shots"] = round(float(last["sf"].mean()), 2)
  out[f"{prefix}_last10_sv_pct"] = round(1 - float(last["ga"].sum()) / sa_sum, 4) if sa_sum > 0 else None
  out[f"{prefix}_last10_pp_gf"] = round(float(last["pp_gf"].mean()), 3)
  out[f"{prefix}_last10_pp_ga"] = round(float(last["pp_ga"].mean()), 3)
  out[f"{prefix}_last10_minors"] = round(float(last["minors"].mean()), 3)
  out[f"{prefix}_last10_minors_against"] = round(float(last["minors_against"].mean()), 3)
  out[f"{prefix}_last10_pim"] = round(float(last["pim"].mean()), 2)
  return out


def split_form(history: pd.DataFrame, want_home: bool, tag: str, window: int = 5) -> dict:
  # Форма только дома (want_home=True) или только в гостях (False) за последние window игр
  sub = history[history["was_home"] == want_home].tail(window)
  if sub.empty:
    return {f"{tag}_gf": None, f"{tag}_ga": None}
  return {f"{tag}_gf": round(float(sub["gf"].mean()), 3),
          f"{tag}_ga": round(float(sub["ga"].mean()), 3)}


def build_row(game, hist: pd.DataFrame, ratings: dict) -> dict:
  # Одна строка признаков для матча game; hist — завершённые игры строго до его даты
  home_id, away_id = game.home_team_id, game.away_team_id
  home_hist = team_history(hist, home_id)
  away_hist = team_history(hist, away_id)
  row = {
    "game_id": game.game_id,
    "date": game.start_at_utc.date(),
    "season_end_year": game.season_end_year,
    "home_team": home_id, "away_team": away_id,
    "home_team_name": game.home_team, "away_team_name": game.away_team,
    "elo_diff": ratings.get(home_id, ELO_START) - ratings.get(away_id, ELO_START),
    "target_home_win": game.home_win,
          "target_total_over45": int(game.score_h + game.score_a > 4.5),
      "target_total_over55": int(game.score_h + game.score_a > 5.5),
      "target_pen_home": (int(game.minors_home > game.minors_away)
                          if game.minors_home != game.minors_away else None),
      # double chance по удалениям: пересекаются на ничьих (обе = 1 при равенстве)
      "target_pen_1x": int(game.minors_home >= game.minors_away),
      "target_pen_x2": int(game.minors_away >= game.minors_home),
      "target_pp_over15": int(game.pp_gf_home + game.pp_gf_away > 1.5),
      # «кто забил больше в бол-во» среди не-ничьих (0=0 -> NaN, двойной шанс не даём: база ~0.75)
      "target_pp_home_win": (int(game.pp_gf_home > game.pp_gf_away)
                             if game.pp_gf_home != game.pp_gf_away else None),
  }
  row.update(rolling_features(home_hist, "home"))
  row.update(rolling_features(away_hist, "away"))
  row.update({f"home_{k}": v for k, v in split_form(home_hist, True, "hf").items()})
  row.update({f"away_{k}": v for k, v in split_form(away_hist, False, "rf").items()})
  home_last = home_hist["start_at_utc"].max() if not home_hist.empty else pd.NaT
  away_last = away_hist["start_at_utc"].max() if not away_hist.empty else pd.NaT
  row["home_rest_days"] = (game.start_at_utc.date() - home_last.date()).days if pd.notna(home_last) else None
  row["away_rest_days"] = (game.start_at_utc.date() - away_last.date()).days if pd.notna(away_last) else None
  row["home_b2b"] = int(row["home_rest_days"] <= 1) if row["home_rest_days"] is not None else 0
  row["away_b2b"] = int(row["away_rest_days"] <= 1) if row["away_rest_days"] is not None else 0
  row["home_gp"] = len(home_hist)
  row["away_gp"] = len(away_hist)
  return row


def add_derived(f: pd.DataFrame) -> pd.DataFrame:
  # diff_ = перевес одной команды (исход, удаления), lvl_ = общий уровень матча (тоталы)
  diff_cols = ROLL_KEYS + ("pp_gf", "pp_ga", "minors", "minors_against", "pim")
  lvl_cols = ROLL_KEYS + ("pp_gf", "pp_ga", "minors")
  for c in diff_cols:
    f[f"diff_last10_{c}"] = f[f"home_last10_{c}"] - f[f"away_last10_{c}"]
  for c in lvl_cols:
    f[f"lvl_last10_{c}"] = f[f"home_last10_{c}"] + f[f"away_last10_{c}"]
  f["diff_rest_days"] = f["home_rest_days"] - f["away_rest_days"]
  f["diff_hf_gf_vs_rf_ga"] = f["home_hf_gf"] - f["away_rf_ga"]
  f["diff_rf_gf_vs_hf_ga"] = f["away_rf_gf"] - f["home_hf_ga"]
  return f


def elo_trajectory(finished: pd.DataFrame):
  # Хронологический проход по завершённым матчам: снимок рейтингов ДО каждой игры + финальные
  ratings: dict[int, float] = {}
  snaps = []
  for game in finished.itertuples(index=False):
    snaps.append(dict(ratings))
    elo_h = ratings.get(game.home_team_id, ELO_START)
    elo_a = ratings.get(game.away_team_id, ELO_START)
    expected = 1 / (1 + 10 ** (-(elo_h - elo_a) / 400))
    delta = ELO_K * (game.home_win - expected)
    ratings[game.home_team_id] = elo_h + delta
    ratings[game.away_team_id] = elo_a - delta
  return snaps, ratings


def build_features() -> None:
  ROOT = Path(__file__).resolve().parents[1]
  PROCESSED = ROOT / "data" / "processed"
  FEATURES_DIR = ROOT / "data" / "features"
  FEATURES_DIR.mkdir(parents=True, exist_ok=True)

  games = pd.read_csv(PROCESSED / "games.csv", parse_dates=["start_at_utc"])
  stats = pd.read_csv(PROCESSED / "team_game_stats.csv")
  penalties = pd.read_csv(PROCESSED / "penalties.csv")
  games = game_side_tables(games, stats, penalties)
  finished = games[games["state"] == "finished"].sort_values("start_at_utc").reset_index(drop=True)

  snaps, _ = elo_trajectory(finished)
  rows = []
  for game, snap in zip(finished.itertuples(index=False), snaps):
    hist = finished[finished["start_at_utc"] < game.start_at_utc]
    rows.append(build_row(game, hist, snap))

  features = add_derived(pd.DataFrame(rows))
  features.to_csv(FEATURES_DIR / "matches.csv", index=False, encoding="utf-8-sig")
  print(f"Сохранено {len(features)} матчей с признаками: {FEATURES_DIR / 'matches.csv'}")


if __name__ == "__main__":
  build_features()