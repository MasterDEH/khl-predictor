# scripts/khlru.py — разбор статистики «Время в атаке» из официального API КХЛ.
# HTML khl.ru используется только как запасной источник для признака перерыва
# и только если API не содержит нужной статистики.
import re

import requests
import streamlit as st

URL = "https://www.khl.ru/games/{gid}/"
UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"),
      "Accept-Language": "ru-RU,ru;q=0.9"}
TIME = re.compile(r"^(\d{1,2}):(\d{2})$")
ATTACK = re.compile(r"Время\s+в\s+атаке\s*:\s*(\d{1,2}:\d{2})\s*[-–—]\s*(\d{1,2}:\d{2})", re.I)


def _sec(tok):
  m = TIME.match(str(tok or "").strip())
  if not m:
    return None
  mm, ss = int(m.group(1)), int(m.group(2))
  return mm * 60 + ss if ss < 60 else None


def _from_event(event):
  """Берёт итоговую/самую свежую сводку, не смешивая её с периодными сводками."""
  if not isinstance(event, dict):
    return None
  if isinstance(event.get("event"), dict):
    event = event["event"]
  candidates = []
  raw_events = event.get("text_events") or event.get("events") or []
  if isinstance(raw_events, dict):
    raw_events = raw_events.get("items") or raw_events.get("events") or []
  for e in raw_events if isinstance(raw_events, list) else []:
    if not isinstance(e, dict):
      continue
    text = str(e.get("text") or "")
    if "время в атаке" not in text.lower():
      continue
    match = ATTACK.search(text)
    if not match:
      continue
    left, right = match.group(1), match.group(2)
    lh, la = _sec(left), _sec(right)
    if lh is None or la is None:
      continue
    # Итоговая сводка содержит «Статистика матча», периодные и промежуточные
    # сводки — отдельные подписи. Предпочитаем итоговую, затем наиболее позднюю.
    label = text.lower()
    rank = 3 if "статистика матча:" in label else (2 if "после трех периодов" in label or "после трёх периодов" in label else (1 if "после" in label else 0))
    order = e.get("seconds") if isinstance(e.get("seconds"), (int, float)) else 0
    candidates.append((rank, order, left, right, lh, la))
  latest_state = ""
  states = [e for e in raw_events if isinstance(e, dict)
            and str(e.get("type") or "").lower() == "state"]
  if states:
    states.sort(key=lambda e: e.get("seconds") if isinstance(e.get("seconds"), (int, float)) else -1)
    latest_state = str(states[-1].get("text") or "").lower()
  intermission = "окончание" in latest_state and "период" in latest_state
  if not candidates:
    # Не обращаемся к HTML-странице, если API уже передал состояние матча:
    # на ней могут оставаться старые слова «Перерыв».
    if states or event.get("game_state_key"):
      return {"attack_h": None, "attack_a": None, "attack_h_s": "",
              "attack_a_s": "", "intermission": intermission}
    return None
  _, _, left, right, lh, la = max(candidates, key=lambda x: (x[0], x[1]))
  return {"attack_h": lh, "attack_a": la,
          "attack_h_s": left, "attack_a_s": right, "intermission": intermission}


@st.cache_data(ttl=20, show_spinner=False)
def khlru_live(gid, event=None):
  # Источник API предпочтительнее HTML: значения связаны с теми же командами,
  # что и team_a/team_b в event_v2.json.
  api_data = _from_event(event)
  if api_data is not None:
    return api_data

  try:
    r = requests.get(URL.format(gid=gid), headers=UA, timeout=12)
    r.raise_for_status()
    html = r.text
  except Exception:
    return {"attack_h": None, "attack_a": None, "attack_h_s": "",
            "attack_a_s": "", "intermission": False}

  html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
  toks = [t.strip() for t in re.sub(r"<[^>]+>", "|", html).split("|") if t.strip()]
  out = {"attack_h": None, "attack_a": None, "attack_h_s": "",
         "attack_a_s": "", "intermission": False}
  for i, token in enumerate(toks):
    low = token.lower()
    if "время в атаке" in low:
      left = toks[i - 1] if i > 0 else ""
      right = toks[i + 1] if i + 1 < len(toks) else ""
      lh, la = _sec(left), _sec(right)
      if lh is not None and la is not None:
        out.update(attack_h=lh, attack_a=la,
                   attack_h_s=left, attack_a_s=right)
    if low == "перерыв":
      out["intermission"] = True
  return out
