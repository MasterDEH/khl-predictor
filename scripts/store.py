# scripts/store.py — общее хранилище: ручные коэффициенты, метки архива, журнал прогнозов, ручные ставки.
# На Cloud общее хранилище = файлы в GitHub-репозитории; локально без secrets — CSV на диске.
import base64
import io
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MANUAL = PROC / "manual_odds.csv"
MARKS = PROC / "manual_marks.csv"
JOURNAL = PROC / "pred_journal.csv"
MBETS = PROC / "manual_bets.csv"
FIELDS = ("ml_home", "ml_away", "pp_home", "pp_away")
API = "https://api.github.com"


def _gh():
  try:
    return st.secrets["github"]
  except Exception:
    return None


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


def _gh_put(token, repo, branch, path, content, message):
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


def _read_csv_text(text):
  if not text or not text.strip():
    return pd.DataFrame()
  return pd.read_csv(io.StringIO(text))


def _load(path, gh_key, parser):
  gh = _gh()
  if gh:
    try:
      text, _ = _gh_read(gh["token"], gh["repo"], gh.get("branch", "main"), gh.get(gh_key, str(path.relative_to(ROOT))))
      return parser(_read_csv_text(text))
    except Exception:
      return {}
  if path.exists():
    return parser(_read_csv_text(path.read_text(encoding="utf-8-sig")))
  return {}


def _save(path, gh_key, content, message, overlay_key, gid, val):
  gh = _gh()
  if gh:
    ok, msg = _gh_put(gh["token"], gh["repo"], gh.get("branch", "main"),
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


def _parse_odds(df):
  out = {}
  for _, r in df.iterrows():
    out[int(r["game_id"])] = {k: (None if pd.isna(r.get(k)) else float(r.get(k))) for k in FIELDS}
  return out


def load_manual():
  rows = _load(MANUAL, "path", _parse_odds)
  rows.update(st.session_state.get("manual_overlay", {}))
  return rows


def save_manual(gid, fields):
  rows = load_manual()
  rows[gid] = {**rows.get(gid, {}), **fields}
  recs = [{"game_id": g, **{k: f.get(k) for k in FIELDS}} for g, f in rows.items()]
  content = pd.DataFrame(recs, columns=["game_id", *FIELDS]).to_csv(index=False)
  return _save(MANUAL, "path", content, f"manual odds: game {gid}", "manual_overlay", gid, rows[gid])


def _parse_marks(df):
  return {int(r["game_id"]): str(r["mark"]) for _, r in df.iterrows() if str(r.get("mark") or "")}


def load_marks():
  rows = _load(MARKS, "marks_path", _parse_marks)
  rows.update({g: v for g, v in st.session_state.get("marks_overlay", {}).items() if v})
  return rows


def save_mark(gid, val):
  rows = load_marks()
  if val:
    rows[gid] = val
  else:
    rows.pop(gid, None)
  content = pd.DataFrame([{"game_id": g, "mark": m} for g, m in rows.items()],
                         columns=["game_id", "mark"]).to_csv(index=False)
  return _save(MARKS, "marks_path", content, f"manual mark: game {gid}", "marks_overlay", gid, val or "")


def _parse_journal(df):
  out = {}
  for _, r in df.iterrows():
    out[int(r["game_id"])] = {k: (None if pd.isna(r.get(k)) else float(r.get(k)))
                              for k in ("p_h", "p_a", "oh", "od", "oa", "mh", "ma")}
  return out


def load_journal():
  return _load(JOURNAL, "journal_path", _parse_journal)


def save_journal(new_rows):
  # new_rows: list of dict(game_id,p_h,p_a,oh,od,oa,mh,ma); храним ПЕРВЫЙ снимок на матч
  rows = load_journal()
  added = [r for r in new_rows if int(r["game_id"]) not in rows]
  if not added:
    return True
  for r in added:
    rows[int(r["game_id"])] = {k: r.get(k) for k in ("p_h", "p_a", "oh", "od", "oa", "mh", "ma")}
  cols = ["game_id", "p_h", "p_a", "oh", "od", "oa", "mh", "ma"]
  content = pd.DataFrame([{"game_id": g, **v} for g, v in rows.items()], columns=cols).to_csv(index=False)
  gh = _gh()
  if gh:
    ok, msg = _gh_put(gh["token"], gh["repo"], gh.get("branch", "main"),
                      gh.get("journal_path", "data/processed/pred_journal.csv"),
                      content, f"pred journal: +{len(added)}")
    if not ok:
      st.warning(f"Журнал прогнозов не сохранён в GitHub: {msg}")
    return ok
  JOURNAL.parent.mkdir(parents=True, exist_ok=True)
  JOURNAL.write_text(content, encoding="utf-8-sig")
  return True


def _parse_mbets(df):
  out = {}
  for _, r in df.iterrows():
    out[int(r["game_id"])] = {"side": str(r["side"]), "odds": float(r["odds"])}
  return out


def load_manual_bets():
  return _load(MBETS, "mbets_path", _parse_mbets)


def save_manual_bet(gid, side, odds):
  rows = load_manual_bets()
  rows[gid] = {"side": side, "odds": odds}
  content = pd.DataFrame([{"game_id": g, **v} for g, v in rows.items()],
                         columns=["game_id", "side", "odds"]).to_csv(index=False)
  return _save(MBETS, "mbets_path", content, f"manual bet: game {gid}", "mbets_overlay", gid, rows[gid])