"""
Обучение и калибровка боевых моделей КХЛ: home_win и pp_home_win.
Train: сезоны 2025 и 2026 с фильтром home_gp>=3 и away_gp>=3 (не учим на тонкой истории).
Для pp_home_win дополнительно отсекаются ничьи по PP (цель NaN).
Оценка на двух сплитах: 2025 -> 2026 и 2025+2026 -> 2027.
Сравниваем сырую и калиброванную (Platt) модель; объединённый t считается для калиброванной.
Сохраняет калиброванные пайплайны (скейлер внутри) в models/ для scripts/predict_next.py.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_features import FEATURE_COLS, PP_HOME_COLS

ROOT = Path(__file__).resolve().parents[1]
MIN_GP = 3

MARKETS = {
  "home_win": ("target_home_win", FEATURE_COLS),
  "pp_home_win": ("target_pp_home_win", PP_HOME_COLS),
}
SPLITS = [([2025], 2026), ([2025, 2026], 2027)]


def per_game_logloss(y, p):
  p = np.clip(p, 1e-6, 1 - 1e-6)
  return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def make_pipe():
  # Скейлер внутри пайплайна: при калибровке обучается только на фолдах CV (без утечки)
  return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))


def load_xy(df, train_years, test_year, target, cols):
  tr = df[df["season_end_year"].isin(train_years) & df[target].notna()
          & (df["home_gp"] >= MIN_GP) & (df["away_gp"] >= MIN_GP)]
  te = df[(df["season_end_year"] == test_year) & df[target].notna()]
  return (tr[cols].fillna(0), tr[target].to_numpy(int),
          te[cols].fillna(0), te[target].to_numpy(int))


def report(tag, y_te, proba, const):
  acc = accuracy_score(y_te, (proba >= 0.5).astype(int))
  acc_c = accuracy_score(y_te, np.full(len(y_te), int(const >= 0.5)))
  lm = per_game_logloss(y_te, proba).mean()
  lc = per_game_logloss(y_te, np.full(len(y_te), const)).mean()
  br = brier_score_loss(y_te, proba)
  br_c = brier_score_loss(y_te, np.full(len(y_te), const))
  print(f"    {tag:12s} acc {acc:.3f} (конст {acc_c:.3f}) | "
        f"logloss {lm:.3f} (конст {lc:.3f}, край {lc - lm:+.3f}) | "
        f"brier {br:.3f} (конст {br_c:.3f})")
  return lc - lm  # per-game край калиброванной/сырой возвращаем вызывающему через outer


def train_market(name, target, cols, df):
  print(f"\n=== {name} ===")
  cal_edges = []
  for train_years, test_year in SPLITS:
    X_tr, y_tr, X_te, y_te = load_xy(df, train_years, test_year, target, cols)
    if len(y_te) < 50 or len(y_tr) < 100:
      print(f"  split {train_years} -> {test_year}: мало матчей, пропуск")
      continue
    const = float(y_tr.mean())
    print(f"  train {train_years} -> test {test_year}: n_train={len(y_tr)}, n_test={len(y_te)}, база {const:.3f}")

    raw = make_pipe().fit(X_tr, y_tr)
    raw_edge = report("сырая", y_te, raw.predict_proba(X_te)[:, 1], const)

    cal = CalibratedClassifierCV(estimator=make_pipe(), cv=5, method="sigmoid").fit(X_tr, y_tr)
    cal_edge_per_game = per_game_logloss(y_te, np.full(len(y_te), const)) - per_game_logloss(y_te, cal.predict_proba(X_te)[:, 1])
    report("калибр.", y_te, cal.predict_proba(X_te)[:, 1], const)
    cal_edges.append(cal_edge_per_game)
    print(f"    (сырая край по mean logloss: {raw_edge:+.3f})")

  # Финальная боевая модель: калиброванная, обучена на всём допустимом train (2025+2026)
  X_tr, y_tr, _, _ = load_xy(df, [2025, 2026], 2027, target, cols)
  final = CalibratedClassifierCV(estimator=make_pipe(), cv=5, method="sigmoid").fit(X_tr, y_tr)
  out_dir = ROOT / "models"
  out_dir.mkdir(parents=True, exist_ok=True)
  joblib.dump({"model": final, "cols": cols, "market": name}, out_dir / f"{name}.joblib")
  print(f"  модель сохранена: {out_dir / (name + '.joblib')}")

  # Объединённый t для калиброванной боевой оценки
  if cal_edges:
    d = np.concatenate(cal_edges)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
    t = mean / se if se > 0 else 0.0
    verdict = "сигнал есть" if t >= 2 else ("слабый сигнал" if t >= 1 else "сигнала нет")
    print(f"  КАЛИБР. объединённый край: {mean:+.4f} +/- {se:.4f} (t={t:.2f}) -> {verdict}")


def train_model() -> None:
  df = pd.read_csv(ROOT / "data" / "features" / "matches.csv", parse_dates=["date"])
  for name, (target, cols) in MARKETS.items():
    train_market(name, target, cols, df)


if __name__ == "__main__":
  train_model()