"""
CatBoost для четырёх рынков КХЛ.
Train: сезоны 2025 и 2026, test: 2027 — split только по времени.
Признаки: Elo + rolling 10 игр (голы, броски, sv%, большинство, удаления).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[1]

TASKS = {
  "home_win": ("target_home_win", [
    "elo_diff", "diff_last10_gf", "diff_last10_ga", "diff_last10_wins",
    "diff_last10_shots", "diff_last10_sv_pct", "diff_rest_days",
  ]),
  "total_over45": ("target_total_over45", [
    "elo_diff", "lvl_last10_gf", "lvl_last10_ga", "lvl_last10_shots", "lvl_last10_sv_pct",
  ]),
  "pen_home": ("target_pen_home", [
    "elo_diff", "diff_last10_minors", "diff_last10_pim", "diff_last10_minors_against", "diff_rest_days",
  ]),
  "pp_over15": ("target_pp_over15", [
    "elo_diff", "lvl_last10_pp_gf", "lvl_last10_pp_ga", "lvl_last10_minors",
  ]),
}


def evaluate(name: str, df: pd.DataFrame, target: str, cols: list[str]) -> pd.DataFrame:
  train = df[(df["season_end_year"].isin([2025, 2026])) & df[target].notna()]
  test = df[(df["season_end_year"] == 2027) & df[target].notna()]
  X_train, y_train = train[cols].fillna(0), train[target].astype(int)
  X_test, y_test = test[cols].fillna(0), test[target].astype(int)

  model = CatBoostClassifier(iterations=200, depth=6, learning_rate=0.1,
                             random_state=42, verbose=False)
  model.fit(X_train, y_train)

  proba = model.predict_proba(X_test)[:, 1]
  pred = (proba >= 0.5).astype(int)
  base_p = float(y_train.mean())
  const_proba = np.full(len(y_test), base_p)

  print(f"\n=== {name} === train {len(train)}, test {len(test)}, база {base_p:.3f}")
  print(f"Accuracy: {accuracy_score(y_test, pred):.3f} | константа: {accuracy_score(y_test, np.full(len(y_test), int(base_p >= 0.5))):.3f}")
  print(f"LogLoss:  {log_loss(y_test, proba):.3f} | константа: {log_loss(y_test, const_proba):.3f}")
  print(f"Brier:    {brier_score_loss(y_test, proba):.3f} | константа: {brier_score_loss(y_test, const_proba):.3f}")

  importance = pd.DataFrame({"feature": cols, "importance": model.get_feature_importance()})
  importance = importance.sort_values("importance", ascending=False)
  print("Важность признаков:")
  print(importance.to_string(index=False))

  return test[["game_id", "date", "home_team_name", "away_team_name"]].assign(
    prob=proba, fact=y_test.values)


def train_models() -> None:
  df = pd.read_csv(ROOT / "data" / "features" / "matches.csv", parse_dates=["date"])
  needed = sorted({c for _, cols in TASKS.values() for c in cols} |
                  {target for target, _ in TASKS.values()})
  missing = [c for c in needed if c not in df.columns]
  if missing:
    raise RuntimeError(f"В matches.csv нет колонок: {missing}. Перезапусти scripts/build_features.py")

  preds = []
  for name, (target, cols) in TASKS.items():
    preds.append(evaluate(name, df, target, cols).assign(task=name))

  out = ROOT / "data" / "features" / "test_predictions_catboost.csv"
  pd.concat(preds, ignore_index=True).to_csv(out, index=False, encoding="utf-8-sig")
  print(f"\nПрогнозы CatBoost сохранены: {out}")


if __name__ == "__main__":
  train_models()