# scripts/store.py — общее хранилище ручных коэффициентов и зафиксированных сторон ставок.
import base64
import io
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "data" / "processed" / "manual_odds.csv"
FIELDS = ("ml_home", "ml_away", "pp_home", "pp_away", "pp_side", "pp_prob")
API = "https://api.github.com"


def _gh():
  try:
    return st.secrets["github"]
  except Exception:
    return None


def _f(v):
  try:
    f = float(v)
    return f if f == f else None
  except (TypeError, ValueError):
    return None


def _side(v):
  s = str(v or "").strip().lower()
  return s if s in ("home", "away") else None


def _parse(text):
  if not text or not text.strip():
    return {}
  df = pd.read_csv(io.StringIO(text))
  out = {}
  for _, r in df.iterrows():
    out[int(r["game_id"])] = {
        "ml_home": _f(r.get("ml_home")), "ml_away": _f(r.get("ml_away")),
        "pp_home": _f(r.get("pp_home")), "pp_away": _f(r.get("pp_away")),
        "pp_side": _side(r.get("pp_side")), "pp_prob": _f(r.get("pp_prob")),
    }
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


def _gh_write(token, repo, branch, path, content, message):
  for attempt in range(2):
    try:
      _, sha = _gh_get(token, repo, branch, path) if attempt else _gh_read(token, repo, branch, path)
    except Exception as e:
      return False, f"чтение файла: {e}"
    body = {"message": message, "content": base64.b64encode(content.encode()).decode(), "branch": branch}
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
    return False, f"HTTP {r.status_code}: {r.text[:200]}"
  return False, "конфликт версий файла"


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


def save_manual(gid, fields):
  rows = load_manual()
  rows[gid] = {**rows.get(gid, {}), **fields}
  gh = _gh()
  if gh:
    ok, msg = _gh_write(gh["token"], gh["repo"], gh.get("branch", "main"),
                        gh.get("path", "data/processed/manual_odds.csv"),
                        _serialize(rows), f"manual odds: game {gid}")
    if ok:
      st.session_state.get("manual_overlay", {}).pop(gid, None)
      return True
    st.session_state.setdefault("manual_overlay", {})[gid] = rows[gid]
    st.error(f"GitHub не принял сохранение: {msg}. Значение применено только для текущей сессии.")
    return False
  MANUAL.parent.mkdir(parents=True, exist_ok=True)
  MANUAL.write_text(_serialize(rows), encoding="utf-8-sig")
  return True


def load_journal():
  return {}