# scripts/khlru.py — официальные данные матча с khl.ru: «Время в атаке» и признак перерыва.
# Парсим только фактическую статистику (факты не являются объектом авторского права);
# видеоплееры и трансляции сайта не встраиваем и не проксируем.
# Период и игровые часы отсюда НЕ берём: на странице есть переключатели периодов,
# которые легко спутать с текущим периодом; авторитетный период — из official API.
import re

import requests
import streamlit as st

URL = "https://www.khl.ru/games/{gid}/"
UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"),
      "Accept-Language": "ru-RU,ru;q=0.9"}
TIME = re.compile(r"^(\d{1,2}):(\d{2})$")


def _sec(tok):
  m = TIME.match(tok or "")
  if not m:
    return None
  return int(m.group(1)) * 60 + int(m.group(2))


@st.cache_data(ttl=20, show_spinner=False)
def khlru_live(gid):
  try:
    r = requests.get(URL.format(gid=gid), headers=UA, timeout=20)
    r.raise_for_status()
    html = r.text
  except Exception:
    return None
  html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
  toks = [t.strip() for t in re.sub(r"<[^>]+>", "|", html).split("|") if t.strip()]
  out = {"attack_h": None, "attack_a": None, "attack_h_s": "", "attack_a_s": "",
         "intermission": False}
  for i, t in enumerate(toks):
    low = t.lower()
    if "время в атаке" in low:
      left = toks[i - 1] if i > 0 else ""
      right = toks[i + 1] if i + 1 < len(toks) else ""
      lh, la = _sec(left), _sec(right)
      if lh is not None and la is not None:
        out["attack_h_s"], out["attack_a_s"] = left, right
        out["attack_h"], out["attack_a"] = lh, la
    if low == "перерыв":
      out["intermission"] = True
  if out["attack_h"] is None and not out["intermission"]:
    return None
  return out