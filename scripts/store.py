# scripts/store.py — хранилище ручных коэффициентов.
# На Streamlit Cloud файловая система эфемерная, поэтому общее хранилище = файл в GitHub-репозитории
# (читают все, пишет редактор через API). Локально без secrets — обычный CSV.
import base64
import io
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "data" / "processed" / "manual_odds.csv"
FIELDS = ("ml_home", "ml_away", "pp_home", "pp_away")


def _gh():
  try:
    return st.secrets["github"]
  except Exception:
    return None


def _parse(text):
  if not text or not text.strip():
    return {}
  df = pd.read_csv(io.StringIO(text))
  out = {}
  for _, r in df.iterrows():
    out[int(r["game_id"])] = {k: (None if pd.isna(r.get(k)) else float(r.get(k))) for k in FIELDS}
  return out


def _serialize(rows):
  recs = [{"game_id": g, **{k: f.get(k) for k in FIELDS}} for g, f in rows.items()]
  return pd.DataFrame(recs, columns=["game_id", *FIELDS]).to_csv(index=False)


@st.cache_data(ttl=60, show_spinner=False)
def _gh_read(token, repo, branch, path):
  r = requests.get(f"https://api.github.com/repos/{repo}/contents/{path}",
                   params={"ref": branch},
                   headers={"Authorization": f"Bearer {token}",
                            "Accept": "application/vnd.github+json"}, timeout=30)
  if r.status_code == 404:
    return "", None
  r.raise_for_status()
  j = r.json()
  return base64.b64decode(j["content"]).decode("utf-8"), j["sha"]


def load_manual():
  gh = _gh()
  if gh:
    text, _ = _gh_read(gh["token"], gh["repo"], gh.get("branch", "main"),
                       gh.get("path", "data/processed/manual_odds.csv"))
    return _parse(text)
  if not MANUAL.exists():
    return {}
  return _parse(MANUAL.read_text(encoding="utf-8-sig"))


def save_manual(gid, fields):
  rows = load_manual()
  rows[gid] = {**rows.get(gid, {}), **fields}
  gh = _gh()
  if gh:
    token, repo = gh["token"], gh["repo"]
    branch = gh.get("branch", "main")
    path = gh.get("path", "data/processed/manual_odds.csv")
    _, sha = _gh_read(token, repo, branch, path)
    body = {"message": f"manual odds: game {gid}",
            "content": base64.b64encode(_serialize(rows).encode()).decode(),
            "branch": branch}
    if sha:
      body["sha"] = sha
    r = requests.put(f"https://api.github.com/repos/{repo}/contents/{path}",
                     headers={"Authorization": f"Bearer {token}",
                              "Accept": "application/vnd.github+json"},
                     json=body, timeout=30)
    r.raise_for_status()
    _gh_read.clear()
    return
  MANUAL.parent.mkdir(parents=True, exist_ok=True)
  MANUAL.write_text(_serialize(rows), encoding="utf-8-sig")