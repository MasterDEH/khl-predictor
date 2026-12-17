# scripts/liveball.py — factual scoreboard fallback (status / minute / score) с liveball.sx.
# Парсим только фактические данные табло (счёт, статус, минута) — они не являются объектом
# авторского права; видеоплееры сайта НЕ встраиваем и не проксируем.
import re
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
URL = "https://liveball.sx/hockey"
UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"),
      "Accept-Language": "ru-RU,ru;q=0.9"}
ALIASES = {
    "Спартак Москва": "Спартак",
    "Динамо Москва": "Динамо М",
    "Динамо Минск": "Динамо Мн",
    "Металлург Магнитогорск": "Металлург Мг",
    "Шанхайские Драконы": "Драконы",
    "Локомотив Ярославль": "Локомотив",
    "ЦСКА Москва": "ЦСКА",
    "СКА Санкт-Петербург": "СКА",
    "Сибирь Новосибирск": "Сибирь",
    "Авангард Омск": "Авангард",
    "Ак Барс Казань": "Ак Барс",
    "Салават Юлаев Уфа": "Салават Юлаев",
    "Нефтехимик Нижнекамск": "Нефтехимик",
    "Автомобилист Екатеринбург": "Автомобилист",
    "Торпедо Нижний Новгород": "Торпедо",
    "Северсталь Череповец": "Северсталь",
    "Лада Тольятти": "Лада",
    "ХК Сочи": "Сочи",
    "Адмирал Владивосток": "Адмирал",
    "Амур Хабаровск": "Амур",
    "Барыс Астана": "Барыс",
    "Трактор Челябинск": "Трактор",
    "Югра Ханты-Мансийск": "Югра",
}
SCORE_RE = re.compile(r"^(\d+|–|-)\s*:\s*(\d+|–|-)$")


def _teams():
  p = ROOT / "data" / "processed" / "games.csv"
  if not p.exists():
    return []
  g = pd.read_csv(p)
  return sorted(set(g["home_team"]) | set(g["away_team"]), key=len, reverse=True)


def _norm(name):
  return ALIASES.get(name, name)


@st.cache_data(ttl=20, show_spinner=False)
def liveball_rows():
  try:
    r = requests.get(URL, headers=UA, timeout=20)
    r.raise_for_status()
    html = r.text
  except Exception:
    return []
  html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
  toks = [t.strip() for t in re.sub(r"<[^>]+>", "|", html).split("|") if t.strip()]
  teams = set(_teams())
  rows = []
  i = 0
  while i < len(toks) - 2:
    home = _norm(toks[i])
    if home in teams and SCORE_RE.match(toks[i + 1]):
      away = _norm(toks[i + 2])
      if away in teams:
        status = toks[i - 1] if i > 0 else ""
        if re.match(r"^\d{1,2}:\d{2}$", status) or status in ("→", ""):
          status = ""
        m_min = re.search(r"(\d+)\s*'", status)
        m_clk = re.search(r"(\d{1,2}):(\d{2})", status)
        minute = int(m_min.group(1)) if m_min else (int(m_clk.group(1)) + 1 if m_clk else None)
        sh, sa = (x.strip() for x in toks[i + 1].split(":"))
        rows.append({"home": home, "away": away,
                     "score_h": int(sh) if sh.isdigit() else None,
                     "score_a": int(sa) if sa.isdigit() else None,
                     "status": status, "minute": minute})
        i += 3
        continue
    i += 1
  return rows


def row_for(home, away, rows):
  for r in rows:
    if r["home"] == home and r["away"] == away:
      return r
  return None