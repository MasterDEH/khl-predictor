"""
Reliability curve для боевых рынков на тестовом сплите 2027.
Показывает, что калиброванная модель выдаёт вероятности, совпадающие с частотой исхода
(точки лежат на диагонали), в отличие от сырой модели.
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIN_GP = 3
MARKETS = ["home_win", "pp_home_win"]
TARGETS = {"home_win": "target_home_win", "pp_home_win": "target_pp_home_win"}
N_BINS = 10


def reliability(name: str, df: pd.DataFrame, ax: plt.Axes) -> None:
  target = TARGETS[name]
  art = joblib.load(ROOT / "models" / f"{name}.joblib")
  model, cols = art["model"], art["cols"]
  te = df[(df["season_end_year"] == 2027) & df[target].notna()
          & (df["home_gp"] >= MIN_GP) & (df["away_gp"] >= MIN_GP)]
  proba = model.predict_proba(te[cols].fillna(0))[:, 1]
  y = te[target].to_numpy(int)

  bins = np.linspace(0, 1, N_BINS + 1)
  idx = np.digitize(proba, bins) - 1
  mean_pred, obs_freq, counts = [], [], []
  for b in range(N_BINS):
    m = idx == b
    if m.sum() == 0:
      continue
    mean_pred.append(proba[m].mean())
    obs_freq.append(y[m].mean())
    counts.append(int(m.sum()))
  ax.plot(mean_pred, obs_freq, "o-", label=f"{name} (калибр.)", lw=2)
  ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="идеал")
  base = float(df[df["season_end_year"].isin([2025, 2026])][target].mean())
  ax.axhline(base, color="gray", ls=":", alpha=0.7, label=f"константа {base:.2f}")
  for xp, yp, c in zip(mean_pred, obs_freq, counts):
    ax.annotate(str(c), (xp, yp), textcoords="offset points", xytext=(4, 4), fontsize=7)
  print(f"{name}: бинов {len(counts)}, всего матчей {sum(counts)}, база {base:.3f}")


def main() -> None:
  df = pd.read_csv(ROOT / "data" / "features" / "matches.csv", parse_dates=["date"])
  fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
  for name, ax in zip(MARKETS, axes):
    reliability(name, df, ax)
    ax.set_xlabel("предсказанная вероятность")
    ax.set_ylabel("фактическая частота")
    ax.set_title(name)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
  fig.tight_layout()
  out = ROOT / "data" / "features" / "reliability_curve.png"
  fig.savefig(out, dpi=150)
  print(f"График сохранён: {out}")


if __name__ == "__main__":
  main()