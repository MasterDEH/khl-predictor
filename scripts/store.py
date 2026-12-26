# scripts/store.py — общее хранилище: ручные коэффициенты, фиксация сторон и фильтров, журнал прогнозов.
import base64
import io
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MANUAL = PROC / "manual_odds.csv"
JOURNAL = PROC / "pred_journal.csv"
FIELDS = ("ml_home", "ml_away", "pp_home", "pp_away", "pp_side", "pp_prob", "dbl_odds", "dbl_flags")
JFIELDS = ("p_h", "p_a", "oh", "od", "oa", "mh", "ma")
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


def _flags(v):
  s = str(v or "").strip().upper()
  if not s or s in ("NAN", "NONE"):
    return None
  parts = [p.strip() for p in s.split(",") if p.strip() in ("E", "C", "I")]
  return ",".join(parts) if parts else None


def _parse_manual(text):
  if not text or not text.strip():
    return {}
  df = pd.read_csv(io.StringIO(text))
  out = {}
  for _, r in df.iterrows():
    out[int(r["game_id"])] = {
        "ml_home": _f(r.get("ml_home")), "ml_away": _f(r.get("ml_away")),
        "pp_home": _f(r.get("pp_home")), "pp_away": _f(r.get("pp_away")),
        "pp_side": _side(r.get("pp_side")), "pp_prob": _f(r.get("pp_prob")),
        "dbl_odds": _f(r.get("dbl_odds")), "dbl_flags": _flags(r.get("dbl_flags")),
    }
  return out


def _serialize_manual(rows):
  recs = [{"game_id": g, **{k: f.get(k) for k in FIELDS}} for g, f in rows.items()]
  return pd.DataFrame(recs, columns=["game_id", *FIELDS]).to_csv(index=False)


def _parse_journal(text):
  if not text or not text.strip():
    return {}
  df = pd.read_csv(io.StringIO(text))
  return {int(r["game_id"]): {k: _f(r.get(k)) for k in JFIELDS} for _, r in df.iterrows()}


def _serialize_journal(rows):
  recs = [{"game_id": g, **{k: v.get(k) for k in JFIELDS}} for g, v in rows.items()]
  return pd.DataFrame(recs, columns=["game_id", *JFIELDS]).to_csv(index=False)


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


def _read_shared(path, gh_key, parser):
  gh = _gh()
  if gh:
    try:
      text, _ = _gh_read(gh["token"], gh["repo"], gh.get("branch", "main"),
                         gh.get(gh_key, str(path.relative_to(ROOT))))
      return parser(text)
    except Exception:
      return {}
  if path.exists():
    return parser(path.read_text(encoding="utf-8-sig"))
  return {}


def _write_shared(path, gh_key, content, message, overlay_key, gid, val):
  gh = _gh()
  if gh:
    ok, msg = _gh_write(gh["token"], gh["repo"], gh.get("branch", "main"),
                        gh.get(gh_key, str(path.relative_to(ROOT))), content, message)
    if ok:
      st.session_state.get(overlay_key, {}).pop(gid, None)
      return True
    st.session_state.setdefault(overlay_key, {})[gid] = val
    st.error(f"GitHub не принял сохранение: {msg}. Применено только для текущей сессии.")
    return False
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(content, encoding="utf-8-sig")
  return True


def load_manual():
  rows = _read_shared(MANUAL, "path", _parse_manual)
  rows.update(st.session_state.get("manual_overlay", {}))
  return rows


def save_manual(gid, fields):
  rows = load_manual()
  rows[gid] = {**rows.get(gid, {}), **fields}
  return _write_shared(MANUAL, "path", _serialize_manual(rows),
                       f"manual odds: game {gid}", "manual_overlay", gid, rows[gid])


@st.cache_data(ttl=60, show_spinner=False)
def load_journal():
  return _read_shared(JOURNAL, "journal_path", _parse_journal)


def save_journal(new_rows):
  """Храним ПЕРВЫЙ предматчевый снимок на матч — история не переписывается."""
  rows = load_journal()
  added = [r for r in new_rows if int(r["game_id"]) not in rows]
  if not added:
    return True
  for r in added:
    rows[int(r["game_id"])] = {k: r.get(k) for k in JFIELDS}
  content = _serialize_journal(rows)
  gh = _gh()
  if gh:
    ok, msg = _gh_write(gh["token"], gh["repo"], gh.get("branch", "main"),
                        gh.get("journal_path", "data/processed/pred_journal.csv"),
                        content, f"pred journal: +{len(added)}")
    load_journal.clear()
    if not ok:
      st.warning(f"Журнал прогнозов не сохранён в GitHub: {msg}")
    return ok
  JOURNAL.parent.mkdir(parents=True, exist_ok=True)
  JOURNAL.write_text(content, encoding="utf-8-sig")
  load_journal.clear()
  return True