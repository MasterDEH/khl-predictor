# scripts/liveball.py — factual scoreboard fallback (status / period / clock / score) с liveball.sx.
# Парсим только фактические данные табло — они не являются объектом авторского права;
# видеоплееры сайта НЕ встраиваем и не проксируем.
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
TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


def _teams():
  p = ROOT / "data" / "processed" / "games.csv"
  if not p.exists():
    return []
  g = pd.read_csv(p)
  return sorted(set(g["home_team"]) | set(g["away_team"]), key=len, reverse=True)


def _norm(name):
  return ALIASES.get(name, name)


def _is_time(tok):
  return bool(TIME_RE.match(tok or ""))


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
        sh, sa = (x.strip() for x in toks[i + 1].split(":"))
        live_score = sh.isdigit() and sa.isdigit()
        prev1 = toks[i - 1] if i > 0 else ""
        prev2 = toks[i - 2] if i > 1 else ""
        clock_sec = None
        status = ""
        period = None
        minute = None
        if live_score:
          # у идущего матча preceding time-токен — это игровые часы периода, а не время старта
          if _is_time(prev1):
            mm, ss = (int(x) for x in prev1.split(":"))
            clock_sec = mm * 60 + ss
            minute = mm + 1
            status = prev2 if (prev2 and not _is_time(prev2) and prev2 != "→") else ""
          else:
            status = prev1 if (prev1 and not _is_time(prev1) and prev1 != "→") else ""
            m_min = re.search(r"(\d+)\s*'", status)
            m_clk = TIME_RE.search(status)
            if m_min:
              minute = int(m_min.group(1))
            elif m_clk:
              clock_sec = int(m_clk.group(1)) * 60 + int(m_clk.group(2))
              minute = int(m_clk.group(1)) + 1
          m_per = re.search(r"(\d)\s*-?\s*(й|ый)?\s*период", status.lower())
          if m_per:
            period = int(m_per.group(1))
          elif "овертайм" in status.lower():
            period = 4
          elif "буллит" in status.lower():
            period = 5
        rows.append({"home": home, "away": away,
                     "score_h": int(sh) if sh.isdigit() else None,
                     "score_a": int(sa) if sa.isdigit() else None,
                     "status": status, "minute": minute,
                     "clock_sec": clock_sec, "period": period})
        i += 3
        continue
    i += 1
  return rows


def row_for(home, away, rows):
  for r in rows:
    if r["home"] == home and r["away"] == away:
      return r
  return None