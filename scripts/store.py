# scripts/store.py — хранилище ручных коэффициентов: GitHub (общее для всех) или локальный CSV.
# Показывает реальную ошибку GitHub, повторяет при конфликте, не роняет приложение.
import base64
import io
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "data" / "processed" / "manual_odds.csv"
FIELDS = ("ml_home", "ml_away", "pp_home", "pp_away")
API = "https://api.github.com"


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


def _gh_get(token, repo, branch, path):
  r = requests.get(f"{API}/repos/{repo}/contents/{path}", params={"ref": branch},
                   headers={"Authorization": f"Bearer {token}",
                            "Accept": "application/vnd.github+json"}, timeout=30)
  if r.status_code == 404:
    return "", None
  r.raise_for_status()
  j = r.json()
  return base64.b64decode(j["content"]).decode("utf-8"), j["sha"]


@st.cache_data(ttl=60, show_spinner=False)
def _gh_read(token, repo, branch, path):
  return _gh_get(token, repo, branch, path)


def load_manual():
  gh = _gh()
  rows = {}
  if gh:
    try:
      text, _ = _gh_read(gh["token"], gh["repo"], gh.get("branch", "main"),
                         gh.get("path", "data/processed/manual_odds.csv"))
      rows = _parse(text)
    except Exception as e:
      st.warning(f"Не удалось прочитать линии из GitHub: {e}")
  elif MANUAL.exists():
    rows = _parse(MANUAL.read_text(encoding="utf-8-sig"))
  rows.update(st.session_state.get("manual_overlay", {}))
  return rows


def _gh_write(rows, gid, gh):
  token = gh.get("token", "")
  repo = gh.get("repo", "")
  branch = gh.get("branch", "main")
  path = gh.get("path", "data/processed/manual_odds.csv")
  if not token or token.startswith("ghp_xxx") or not repo or "USERNAME" in repo:
    return False, "secrets не настроены: проверь token и repo в Settings → Secrets"
  for attempt in range(2):
    try:
      if attempt:
        _, sha = _gh_get(token, repo, branch, path)
      else:
        _, sha = _gh_read(token, repo, branch, path)
    except Exception as e:
      return False, f"чтение файла: {e}"
    body = {"message": f"manual odds: game {gid}",
            "content": base64.b64encode(_serialize(rows).encode()).decode(),
            "branch": branch}
    if sha:
      body["sha"] = sha
    r = requests.put(f"{API}/repos/{repo}/contents/{path}",
                     headers={"Authorization": f"Bearer {token}",
                              "Accept": "application/vnd.github+json"},
                     json=body, timeout=30)
    if r.status_code in (200, 201):
      _gh_read.clear()
      return True, ""
    if r.status_code == 409 and attempt == 0:
      _gh_read.clear()
      continue
    return False, f"HTTP {r.status_code}: {r.text[:300]}"
  return False, "конфликт версий файла"


def save_manual(gid, fields):
  rows = load_manual()
  rows[gid] = {**rows.get(gid, {}), **fields}
  gh = _gh()
  if gh:
    ok, msg = _gh_write(rows, gid, gh)
    if ok:
      st.session_state.get("manual_overlay", {}).pop(gid, None)
      return True
    st.session_state.setdefault("manual_overlay", {})[gid] = rows[gid]
    st.error(f"GitHub не принял сохранение: {msg}. Значение применено только для текущей сессии.")
    return False
  MANUAL.parent.mkdir(parents=True, exist_ok=True)
  MANUAL.write_text(_serialize(rows), encoding="utf-8-sig")
  return True