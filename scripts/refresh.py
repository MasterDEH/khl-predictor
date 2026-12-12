# scripts/refresh.py — ежедневное обновление: данные, доматчевая линия, признаки, модели, прогнозы
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LOG = ROOT / "data" / "refresh.log"

STEPS = [
  ["scripts/khl_parser.py", "--seasons", "2025", "2026", "2027", "--stages", "regular"],
  ["scripts/fetch_prematch_odds.py"],
  ["scripts/build_features.py"],
  ["scripts/train_model.py"],
  ["scripts/predict_next.py"],
]


def log(msg: str) -> None:
  line = f"{datetime.now(timezone.utc).isoformat()} | {msg}"
  print(line)
  with LOG.open("a", encoding="utf-8") as f:
    f.write(line + "\n")


def main() -> None:
  log("=== refresh start ===")
  for step in STEPS:
    log("run: " + " ".join(step))
    r = subprocess.run([PY, *step], cwd=ROOT, capture_output=True, text=True)
    for t in (r.stdout or "").strip().splitlines()[-3:]:
      log("  " + t)
    if r.returncode != 0:
      log("  ERROR: " + (r.stderr or "").strip()[-500:])
      log("=== refresh aborted ===")
      sys.exit(r.returncode)
  log("=== refresh done ===")


if __name__ == "__main__":
  main()