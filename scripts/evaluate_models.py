"""
Честная оценка рынков КХЛ: rolling-origin CV на двух сплитах
(2025 -> 2026 и 2025+2026 -> 2027) и попарная t-проверка преимущества над константой.
Рынки: победа, тоталы 4.5/5.5, удаления (исход + 1Х/Х2), большинство (тотал + победитель).
Модель: логистическая регрессия (CatBoost на ~1500 строках переобучается).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from build_features import FEATURE_COLS

ROOT = Path(__file__).resolve().parents[1]
MIN_GP = 3

PEN_COLS = ["elo_diff", "diff_last10_minors", "diff_last10_pim",
            "diff_last10_minors_against", "diff_rest_days"]
PP_COMP_COLS = ["elo_diff", "diff_last10_pp_gf", "diff_last10_pp_ga",
                "diff_last10_minors", "diff_last10_minors_against"]
TOTAL_COLS = ["elo_diff", "lvl_last10_gf", "lvl_last10_ga", "lvl_last10_shots", "lvl_last10_sv_pct"]

TASKS = {
  "home_win": ("target_home_win", FEATURE_COLS),
  "total_over45": ("target_total_over45", TOTAL_COLS),
  "total_over55": ("target_total_over55", TOTAL_COLS),
  "pen_home": ("target_pen_home", PEN_COLS),
  "pen_1x": ("target_pen_1x", PEN_COLS),
  "pen_x2": ("target_pen_x2", PEN_COLS),
  "pp_over15": ("target_pp_over15", ["elo_diff", "lvl_last10_pp_gf", "lvl_last10_pp_ga", "lvl_last10_minors"]),
  "pp_home_win": ("target_pp_home_win", PP_COMP_COLS),
}

SPLITS = [([2025], 2026), ([2025, 2026], 2027)]


def per_game_logloss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
  p = np.clip(p, 1e-6, 1 - 1e-6)
  return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def evaluate_market(name: str, df: pd.DataFrame, target: str, cols: list[str]) -> None:
  missing = [c for c in cols if c not in df.columns]
  if missing:
    raise RuntimeError(f"В matches.csv нет {missing} для {name}. Перезапусти build_features.py")
  print(f"\n=== {name} ===")
  diffs = []
  for train_years, test_year in SPLITS:
    tr = df[df["season_end_year"].isin(train_years) & df[target].notna()
            & (df["home_gp"] >= MIN_GP) & (df["away_gp"] >= MIN_GP)]
    te = df[(df["season_end_year"] == test_year) & df[target].notna()]
    if len(te) < 50 or len(tr) < 100:
      print(f"  split {train_years} -> {test_year}: мало матчей, пропуск")
      continue
    y_tr, y_te = tr[target].to_numpy(int), te[target].to_numpy(int)
    scaler = StandardScaler().fit(tr[cols].fillna(0))
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(scaler.transform(tr[cols].fillna(0)), y_tr)
    proba = model.predict_proba(scaler.transform(te[cols].fillna(0)))[:, 1]
    const = float(y_tr.mean())
    loss_m = per_game_logloss(y_te, proba)
    loss_c = per_game_logloss(y_te, np.full(len(y_te), const))
    diffs.append(loss_c - loss_m)
    acc = accuracy_score(y_te, (proba >= 0.5).astype(int))
    acc_c = accuracy_score(y_te, np.full(len(y_te), int(const >= 0.5)))
    print(f"  train {train_years} -> test {test_year}: n={len(te)}, база {const:.3f}, "
          f"acc {acc:.3f} (константа {acc_c:.3f}), logloss {loss_m.mean():.3f} (константа {loss_c.mean():.3f})")
  if not diffs:
    print("  нет данных для оценки")
    return
  d = np.concatenate(diffs)
  mean = float(d.mean())
  se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
  t = mean / se if se > 0 else 0.0
  verdict = "сигнал есть" if t >= 2 else ("слабый сигнал" if t >= 1 else "сигнала нет")
  print(f"  преимущество по logloss: {mean:+.4f} +/- {se:.4f} (t={t:.2f}) -> {verdict}")


def main() -> None:
  df = pd.read_csv(ROOT / "data" / "features" / "matches.csv", parse_dates=["date"])
  for name, (target, cols) in TASKS.items():
    evaluate_market(name, df, target, cols)


if __name__ == "__main__":
  main()