# scripts/predict_next.py
"""Прогнозы боевых моделей + расчёт ценности против линии БК.
Пишет data/features/next_predictions.csv со всеми колонками для витрины.
ML-линия оценивается из 3-way (поле bets API), ручные коэффициенты имеют приоритет."""
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from build_features import add_derived, build_row, elo_trajectory, game_side_tables
from value_engine import row_value

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FEATURES_DIR = ROOT / "data" / "features"
MIN_EDGE = 0.04


def ot_home_share(games: pd.DataFrame) -> float:
  ot = games[((games["went_ot"] == 1) | (games["went_so"] == 1)) & games["home_win"].notna()]
  return float(ot["home_win"].mean()) if len(ot) else 0.5


def load_manual() -> dict:
  p = PROCESSED / "manual_odds.csv"
  if not p.exists():
    return {}
  df = pd.read_csv(p)
  return {int(r["game_id"]): {k: (None if pd.isna(r[k]) else float(r[k]))
                              for k in ("ml_home", "ml_away", "pp_home", "pp_away")
                              if k in df.columns}
          for _, r in df.iterrows()}


def main() -> None:
  models = []
  for path in sorted((ROOT / "models").glob("*.joblib")):
    art = joblib.load(path)
    models.append((art["market"], art["model"], art["cols"]))
  if not models:
    print("Нет моделей: запусти scripts/train_model.py")
    return

  games = pd.read_csv(PROCESSED / "games.csv", parse_dates=["start_at_utc"])
  stats = pd.read_csv(PROCESSED / "team_game_stats.csv")
  pen = pd.read_csv(PROCESSED / "penalties.csv")
  games = game_side_tables(games, stats, pen)
  finished = games[games["state"] == "finished"].sort_values("start_at_utc").reset_index(drop=True)
  _, ratings = elo_trajectory(finished)
  k = ot_home_share(finished)

  now = datetime.now(timezone.utc)
  upcoming = games[(games["home_win"].isna()) & (games["start_at_utc"] > now)] \
      .sort_values("start_at_utc").reset_index(drop=True)
  if upcoming.empty:
    print("Будущих матчей в расписании нет.")
    return

  rows = [build_row(g, finished[finished["start_at_utc"] < g.start_at_utc], ratings)
          for g in upcoming.itertuples(index=False)]
  feats = add_derived(pd.DataFrame(rows))
  out = feats[["game_id", "date", "home_team_name", "away_team_name", "elo_diff"]].copy()
  for market, model, cols in models:
    out[f"prob_{market}"] = model.predict_proba(feats[cols].fillna(0))[:, 1]
  out["prob_away_win"] = 1 - out["prob_home_win"]

  odds_p = PROCESSED / "prematch_odds.csv"
  odds = pd.read_csv(odds_p) if odds_p.exists() else pd.DataFrame(
      columns=["game_id", "home_win_odds", "draw_odds", "away_win_odds", "bookmaker_url"])
  out = out.merge(odds[["game_id", "home_win_odds", "draw_odds", "away_win_odds", "bookmaker_url"]],
                  on="game_id", how="left")
  manual = load_manual()

  calc = []
  for r in out.itertuples(index=False):
    v = row_value(r.prob_home_win, r.prob_away_win, getattr(r, "prob_pp_home_win", None),
                  (getattr(r, "home_win_odds", None), getattr(r, "draw_odds", None),
                   getattr(r, "away_win_odds", None)),
                  manual.get(int(r.game_id), {}), k, MIN_EDGE)
    calc.append(v)
  out["ml_home_odds"] = [v["ml_odds"]["home"] for v in calc]
  out["ml_away_odds"] = [v["ml_odds"]["away"] for v in calc]
  out["ml_source"] = [v["ml_source"] for v in calc]
  out["edge_home"] = [v["edge_home"] for v in calc]
  out["edge_away"] = [v["edge_away"] for v in calc]
  out["ev_home"] = [v["ev_home"] for v in calc]
  out["ev_away"] = [v["ev_away"] for v in calc]
  out["rec"] = [v["rec"] for v in calc]
  out["edge_pp"] = [v["edge_pp"] for v in calc]

  FEATURES_DIR.mkdir(parents=True, exist_ok=True)
  out_path = FEATURES_DIR / "next_predictions.csv"
  out.to_csv(out_path, index=False, encoding="utf-8-sig")
  n_rec = sum(1 for v in calc if v["rec"])
  print(f"Матчей: {len(out)}, value-сигналов: {n_rec}, доля хозяев в ОТ/Б: {k:.3f}")
  print(f"Сохранено: {out_path}")


if __name__ == "__main__":
  main()