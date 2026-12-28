# app.py — витрина KHL Predictor: value-доска, статистика ставок, live 2D-трекер, архив матчей
# запуск локально: streamlit run app.py ; деплой: Streamlit Community Cloud (см. README.md)
import html as html_lib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from value_engine import row_value  # noqa: E402
from store import load_manual, save_manual, load_journal, save_journal  # noqa: E402
from liveball import liveball_rows, row_for  # noqa: E402
from khlru import khlru_live  # noqa: E402

PRED = ROOT / "data" / "features" / "next_predictions.csv"
FEAT = ROOT / "data" / "features" / "matches.csv"
GAMES = ROOT / "data" / "processed" / "games.csv"
TGS = ROOT / "data" / "processed" / "team_game_stats.csv"
PBP = ROOT / "data" / "processed" / "play_by_play.csv"
ODDS = ROOT / "data" / "processed" / "prematch_odds.csv"
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
BASE_API = "https://khl.api.webcaster.pro/api/khl_mobile"
UA = {"User-Agent": "KHL/4.11.2 (iPhone; iOS 16.3; Scale/2.00)", "Accept": "application/json"}

DBL_COL = "Дубль — нет"
COLS = ["Дата", "Хозяева", "Гости", "П1 %", "П2 %", "ML П1", "ML П2", "Край п.п.", "Рекомендация",
        "Голы в большинстве", "Коэффициент", DBL_COL]
EDITABLE = ("ML П1", "ML П2", "Коэффициент", DBL_COL)
BET_COLS = ["Дата", "Матч", "Счёт", "Рекомендация", "Край п.п.", "Результат ставки", "Итог"]
PP_COLS = ["Дата", "Матч", "Счёт (PP)", "Рекомендация", "Край п.п.", "Результат ставки", "Итог"]
DBL_COLS = ["Дата", "Матч", "Макс. голов игроком", "Кэф", "Фильтр", "Результат ставки", "Итог"]

STAKE = 10.0
EDGE_MIN = 4.5
PROB_MIN = 45.0
ARCHIVE_EDGE = 0.0
PP_PROB_MIN = 0.60
PP_BE_LOSS = 2.75
PP_BE_REFUND = 1.43

DBL_N = 10
DBL_MAX_GF = 2.5
DBL_MAX_TOTAL = 5.0
DBL_LOW_TEAMS = {"Амур", "Адмирал", "Нефтехимик", "ХК Сочи", "Сочи", "Лада"}
DBL_FALLBACK = {"E": (93, 0.785, 1.27), "C": (167, 0.754, 1.33), "I": (67, 0.791, 1.26)}
DBL_LABEL = {"E": "обе атаки ≤ 2.5", "C": "ожид. тотал ≤ 5.0", "I": "тотал ≤ 5.0 + ТМ-команда"}

POSS_HOME = "#22c55e"
POSS_AWAY = "#ef4444"
CATCHUP_HOURS = 72
CLOCK_ANCHOR = {}
FINISHED_CACHE = {}

TEAM_COLORS = {
    "Сибирь": "#0b57d0", "Амур": "#f97316", "СКА": "#d0021b", "ЦСКА": "#c8102e",
    "Авангард": "#e11d48", "Барыс": "#0ea5e9", "Трактор": "#f59e0b", "Локомотив": "#2563eb",
    "Металлург Мг": "#3b82f6", "Динамо М": "#0b57d0", "Динамо Мн": "#dc2626", "Спартак": "#c8102e",
    "Торпедо": "#2563eb", "Автомобилист": "#eab308", "Нефтехимик": "#0ea5e9", "Ак Барс": "#16a34a",
    "Салават Юлаев": "#16a34a", "Северсталь": "#94a3b8", "Лада": "#3b82f6", "Сочи": "#0ea5e9",
    "ХК Сочи": "#0ea5e9", "Драконы": "#dc2626", "Адмирал": "#1e40af", "Югра": "#16a34a",
}

st.set_page_config(page_title="KHL Predictor · value-доска", layout="wide", page_icon="🏒")

CSS = """
<style>
:root{
  --ice:#06121f; --surface:#0b1e30; --overlay:#10293d; --line:#1d3a52;
  --cyan:#22d3ee; --green:#22c55e; --red:#ef4444; --amber:#f59e0b;
  --magenta:#e879f9; --blue:#60a5fa; --violet:#a78bfa; --lime:#a3e635;
  --text:#e2e8f0; --muted:#8fa8bd;
  --header-h:52px; --tabs-h:46px;
}
[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(1100px 520px at 12% -8%, rgba(34,211,238,.14), transparent 60%),
    radial-gradient(900px 480px at 88% 4%, rgba(232,121,249,.10), transparent 62%),
    radial-gradient(700px 700px at 50% 110%, rgba(96,165,250,.10), transparent 60%),
    linear-gradient(180deg,#06121f 0%,#081827 55%,#06121f 100%);
  color:var(--text);
}
[data-testid="stHeader"]{
  position:sticky; top:0; z-index:60; height:var(--header-h);
  background:rgba(6,18,31,.78); backdrop-filter:blur(14px);
  border-bottom:1px solid var(--line);
}
[data-testid="stTabs"] [role="tablist"]{
  position:fixed; top:var(--header-h); left:0; right:0; z-index:55;
  display:flex; gap:4px; overflow-x:auto; overflow-y:hidden;
  background:rgba(6,18,31,.92); backdrop-filter:blur(14px);
  border-bottom:1px solid var(--line);
  padding:6px clamp(1rem, 4vw, 3.5rem) 0;
  box-shadow:0 12px 32px rgba(0,0,0,.45);
  scrollbar-width:thin; scrollbar-color:var(--cyan) var(--surface);
}
[data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar{height:6px}
[data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar-track{background:var(--surface)}
[data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar-thumb{
  background:linear-gradient(90deg,var(--cyan),var(--blue)); border-radius:6px}
[data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar-thumb:hover{
  background:linear-gradient(90deg,var(--magenta),var(--cyan))}
[data-testid="stTabs"] [role="tablist"] ~ *{ margin-top:var(--tabs-h); }
button[role="tab"]{color:var(--muted); font-weight:600; white-space:nowrap}
button[role="tab"][aria-selected="true"]{color:var(--cyan)}
::-webkit-scrollbar{width:10px; height:10px}
::-webkit-scrollbar-track{background:var(--surface)}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,var(--cyan),var(--blue)); border-radius:8px; border:2px solid var(--surface)}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,var(--magenta),var(--cyan))}
@keyframes rise{from{opacity:0; transform:translateY(10px)}to{opacity:1; transform:none}}
.badge{display:inline-block; padding:3px 10px; border-radius:999px; font-weight:700; font-size:.8rem}
.badge.warn{background:rgba(245,158,11,.12); color:#fde68a; border:1px solid rgba(245,158,11,.45)}
.note{color:var(--muted); font-size:.85rem}
.kpi{background:linear-gradient(160deg,var(--overlay),var(--surface)); border:1px solid var(--line);
  border-radius:14px; padding:14px 16px; animation:rise .5s ease both; position:relative; overflow:hidden}
.kpi::after{content:""; position:absolute; inset:0 0 auto 0; height:2px;
  background:linear-gradient(90deg,var(--cyan),var(--magenta),var(--amber))}
.kpi .v{font-size:1.6rem; font-weight:800}
.kpi .l{font-size:.74rem; color:var(--muted); text-transform:uppercase; letter-spacing:.08em}
.kpi.green .v{color:var(--green)} .kpi.red .v{color:var(--red)}
.kpi.cyan .v{color:var(--cyan)} .kpi.amber .v{color:var(--amber)}
div[data-testid="stDataFrame"], div[data-testid="stDataEditor"]{
  border:1px solid var(--line); border-radius:12px}
.stButton>button, .stDownloadButton>button{
  background:linear-gradient(135deg,rgba(34,211,238,.16),rgba(96,165,250,.16));
  border:1px solid var(--line); color:var(--text); border-radius:10px; font-weight:600;
  transition:transform .12s ease, box-shadow .12s ease}
.stButton>button:hover, .stDownloadButton>button:hover{
  transform:translateY(-1px); box-shadow:0 6px 18px rgba(34,211,238,.25); border-color:var(--cyan)}
h1{background:linear-gradient(90deg,var(--cyan),var(--blue) 45%,var(--magenta));
  -webkit-background-clip:text; background-clip:text; color:transparent; font-weight:900}
.gl{border:1px solid var(--line); border-radius:12px; background:rgba(11,30,48,.65);
  padding:6px 10px; margin-bottom:10px}
.gl .r{display:flex; align-items:baseline; gap:8px; padding:5px 2px; font-size:.85rem;
  border-top:1px solid rgba(29,58,82,.5)}
.gl .r:first-child{border-top:0}
.gl .gm{color:var(--cyan); font-family:ui-monospace,SFMono-Regular,Menlo,monospace; min-width:34px; font-weight:700}
.gl .gn{color:var(--text); font-weight:600}
.gl .gt{color:var(--muted); font-size:.78rem}
.gl .gs{margin-left:auto; color:var(--text); font-weight:800}
.gl .empty{color:var(--muted); font-size:.83rem; padding:6px 2px}
.dbl{border:1px solid var(--line); border-radius:12px; overflow:hidden; margin:6px 0 4px}
.dbl table{width:100%; border-collapse:collapse; font-size:.85rem}
.dbl thead th{background:var(--overlay); color:var(--muted); text-transform:uppercase;
  font-size:.66rem; letter-spacing:.09em; padding:8px 10px; text-align:left}
.dbl td{padding:7px 10px; border-top:1px solid rgba(29,58,82,.55)}
.dbl tr:hover td{background:rgba(34,211,238,.06)}
.dbl .f{color:var(--lime); font-weight:800; letter-spacing:.04em}
.dbl .need{color:var(--amber); font-weight:800; font-family:ui-monospace,Menlo,monospace}
.dbl .num{font-family:ui-monospace,Menlo,monospace; color:var(--text)}
.feedwrap{max-height:540px; overflow:auto; border:1px solid var(--line); border-radius:12px;
  background:rgba(11,30,48,.65)}
table.feed{width:100%; border-collapse:collapse; font-size:.86rem}
table.feed thead th{position:sticky; top:0; z-index:2; background:var(--overlay); color:var(--muted);
  text-transform:uppercase; font-size:.68rem; letter-spacing:.09em; padding:9px 10px; text-align:left}
table.feed td{padding:7px 10px; border-top:1px solid rgba(29,58,82,.55); vertical-align:top}
table.feed tbody tr:hover td{background:rgba(34,211,238,.07)}
tr.k-goal td{background:rgba(34,197,94,.10)}
tr.k-goal td:first-child{border-left:3px solid var(--green)}
tr.k-pen td{background:rgba(245,158,11,.09)}
tr.k-pen td:first-child{border-left:3px solid var(--amber)}
tr.k-period td{background:rgba(167,139,250,.12); color:#ddd6fe; font-weight:700}
tr.k-period td:first-child{border-left:3px solid var(--violet)}
tr.k-stat td{background:rgba(96,165,250,.10)}
tr.k-stat td:first-child{border-left:3px solid var(--blue)}
td.t{font-family:ui-monospace,SFMono-Regular,Menlo,monospace; color:var(--cyan); white-space:nowrap}
td.sc{font-weight:800; white-space:nowrap}
td.k{white-space:nowrap}
.vcard{border:1px solid var(--line); border-radius:12px; padding:10px 12px; margin-bottom:10px;
  background:linear-gradient(160deg,var(--overlay),var(--surface)); animation:rise .4s ease both}
.vlink{color:var(--blue); text-decoration:underline; font-weight:600}
.vlink:hover{color:var(--cyan)}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def read_csv(p, dates=None):
  return pd.read_csv(p, parse_dates=dates or []) if p.exists() else pd.DataFrame()


def num(s):
  return pd.to_numeric(s, errors="coerce")


def esc(x):
  return html_lib.escape(str(x if x is not None else ""))


def as_dict(r):
  if isinstance(r, dict):
    return r
  if hasattr(r, "_asdict"):
    return r._asdict()
  return r.to_dict()


def fmt_sec(x):
  if isinstance(x, (int, float)) and pd.notna(x):
    x = int(x)
    return f"{x // 60:02d}:{x % 60:02d}"
  return ""


def fmt_pct(x):
  return f"{x:.0%}" if isinstance(x, (int, float)) and pd.notna(x) else "—"


def fmt_pp(x):
  return f"{x:+.1f}" if isinstance(x, (int, float)) and pd.notna(x) else "—"


def cell_text(v):
  if v is None:
    return ""
  if isinstance(v, float) and pd.isna(v):
    return ""
  return str(v)


def parse_odds_text(v):
  s = cell_text(v).strip().replace(",", ".")
  if not s or s.lower().startswith("пропуск"):
    return None
  try:
    f = float(s)
  except ValueError:
    return None
  return f if f > 1 else None


def score_label(r):
  d = as_dict(r)
  if d.get("state") != "finished" or pd.isna(d.get("score_h")) or pd.isna(d.get("score_a")):
    return "—"
  suffix = " Б" if d.get("went_so") == 1 else (" ОТ" if d.get("went_ot") == 1 else "")
  return f"{int(d['score_h'])}:{int(d['score_a'])}{suffix}"


def logo_url(team):
  if not isinstance(team, dict):
    return ""
  for k in ("logo", "logo_url", "image", "icon", "img"):
    u = team.get(k)
    if isinstance(u, str) and u:
      return "https:" + u if u.startswith("//") else u
  return ""


def monogram(name):
  parts = [w for w in str(name or "?").split() if w]
  return "".join(w[0] for w in parts[:2]).upper() or "?"


def team_color(name):
  if name in TEAM_COLORS:
    return TEAM_COLORS[name]
  h = sum(ord(c) for c in str(name))
  return ["#22d3ee", "#e879f9", "#f59e0b", "#22c55e", "#60a5fa", "#a3e635"][h % 6]


def live_items(obj, key):
  """API отдаёт ленту то массивом, то объектом с items — приводим к списку словарей."""
  if not isinstance(obj, dict):
    return []
  items = obj.get(key)
  if isinstance(items, dict):
    items = (items.get("items") or items.get(key) or items.get("events")
             or items.get("data") or items.get("list") or [])
  if not isinstance(items, list):
    return []
  return [x for x in items if isinstance(x, dict)]


def parse_clock(ts):
  """MM:SS в секунды; служебные строки вроде «- мин» игнорируются."""
  if isinstance(ts, str):
    m = re.search(r"(?<!\d)(\d{1,3}):(\d{2})(?!\d)", ts.strip())
    if m:
      mm, ss = int(m.group(1)), int(m.group(2))
      return mm * 60 + ss if ss < 60 else None
  return None


def event_time_sec(e):
  """Абсолютное время события: строковые MM:SS, числовые секунды, минуты."""
  if not isinstance(e, dict):
    return None
  for k in ("time_s", "time_str", "time", "game_time", "period_time", "match_time",
            "clock", "timer", "game_clock", "current_time"):
    v = e.get(k)
    parsed = parse_clock(v)
    if parsed is not None:
      return parsed
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
      return int(v)
  for k in ("seconds", "sec", "second", "elapsed"):
    v = e.get(k)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
      return int(v)
  for k in ("minute", "min"):
    v = e.get(k)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
      return int(v) * 60
  return None


def clock_sec(obj):
  return event_time_sec(obj)


def current_game_sec(ev, lb=None):
  """Абсолютное игровое время: таймер API, затем самое свежее событие ленты, затем голы."""
  if not isinstance(ev, dict):
    return None
  sources = [ev] + ([lb] if isinstance(lb, dict) else [])
  for obj in sources:
    for key in ("game_time_seconds", "current_time_seconds", "elapsed_seconds",
                "match_seconds", "game_seconds", "elapsed_time_seconds"):
      value = obj.get(key)
      if isinstance(value, (int, float)) and value >= 0:
        return int(value)
  for key in ("timer", "clock", "game_clock", "current_time", "time"):
    nested = ev.get(key)
    if isinstance(nested, dict):
      for subkey in ("seconds", "elapsed", "value", "time_s", "time"):
        value = nested.get(subkey)
        parsed = parse_clock(value)
        if parsed is not None:
          return parsed
        if isinstance(value, (int, float)) and value >= 0:
          return int(value)
    else:
      parsed = parse_clock(nested)
      if parsed is not None:
        return parsed
  timed = []
  for event in live_items(ev, "text_events"):
    typ = str(event.get("type") or "").lower()
    if typ in ("state", "info"):
      continue
    sec = event_time_sec(event)
    if sec is not None:
      timed.append(sec)
  for goal in live_items(ev, "goals"):
    sec = event_time_sec(goal)
    if sec is not None:
      timed.append(sec)
  if timed:
    return max(timed)
  if isinstance(lb, dict):
    for key in ("game_time_seconds", "elapsed_seconds", "seconds", "game_seconds"):
      value = lb.get(key)
      if isinstance(value, (int, float)) and value >= 0:
        return int(value)
    for key in ("game_time", "game_clock", "clock", "time"):
      parsed = parse_clock(lb.get(key))
      if parsed is not None:
        return parsed
  return None


def ev_period(ev):
  """Период по свежему маркеру ленты, накопленному времени и полю API."""
  if not isinstance(ev, dict):
    return None
  states = [e for e in live_items(ev, "text_events")
            if str(e.get("type") or "").lower() == "state"]
  states.sort(key=lambda e: (event_time_sec(e) if event_time_sec(e) is not None else -1), reverse=True)
  for event in states:
    text = str(event.get("text") or "").lower()
    m = re.search(r"(?:начало|окончание)\s+(1|2|3|4|5)\s*[-–]?\s*(?:го)?\s*периода", text)
    if m:
      return int(m.group(1))
  raw_period = None
  try:
    p = int(ev.get("period"))
    if p in (1, 2, 3, 4, 5):
      raw_period = p
    elif p in (10, 20, 30, 40, 50):
      raw_period = p // 10
  except (TypeError, ValueError):
    pass
  sec = current_game_sec(ev)
  if sec is not None:
    if sec < 3600:
      inferred = min(3, sec // 1200 + 1)
    elif sec < 3900:
      inferred = 4
    else:
      inferred = 5
    if raw_period is None or inferred > raw_period:
      return inferred
  if raw_period is not None:
    return raw_period
  for event in states:
    try:
      ep = int(event.get("period"))
      if ep in (1, 2, 3, 4, 5):
        return ep
    except (TypeError, ValueError):
      pass
  return None


def latest_state_text(ev):
  states = [e for e in live_items(ev, "text_events")
            if str(e.get("type") or "").lower() == "state"]
  states.sort(key=lambda e: (event_time_sec(e) if event_time_sec(e) is not None else -1))
  return str(states[-1].get("text") or "").lower() if states else ""


def period_len(per):
  return 1200 if (per or 1) <= 3 else 300


def game_clock(ev, lb, gid):
  per = ev_period(ev) or ((lb or {}).get("period") if isinstance(lb, dict) else None)
  try:
    per = int(per)
  except (TypeError, ValueError):
    per = None
  if per not in (1, 2, 3, 4, 5):
    return None, None
  plen = 1200 if per <= 3 else 300
  base = (per - 1) * 1200 if per <= 3 else 3600 + (per - 4) * 300
  sec = current_game_sec(ev, lb)
  anchor = CLOCK_ANCHOR.get(gid)
  if anchor and sec is not None:
    sec = max(sec, int(anchor[0] + (time.time() - anchor[1])))
  elif anchor:
    sec = int(anchor[0] + (time.time() - anchor[1]))
  if sec is None or sec < base:
    return None, None
  within = int(min(plen, sec - base))
  minute = min(plen // 60, within // 60 + 1)
  return base + within, minute


def period_label(ev, lb=None, kr=None, gid=None):
  lb = lb or {}
  kr = kr or {}
  state = str(ev.get("game_state_key") or ev.get("state") or "").lower()
  if "finished" in state or "окончание игры" in latest_state_text(ev):
    return "матч завершён"
  state_text = latest_state_text(ev)
  if "окончание" in state_text and "период" in state_text:
    label = "перерыв"
  else:
    per = ev_period(ev) or lb.get("period")
    try:
      per = int(per)
    except (TypeError, ValueError):
      per = None
    if per in (1, 2, 3):
      label = f"{per}-й период"
    elif per == 4:
      label = "овертайм"
    elif per == 5:
      label = "буллиты"
    elif "начало игры" in state_text:
      label = "скоро начало"
    else:
      label = "—"
  if kr.get("intermission") or "перерыв" in str(lb.get("status") or "").lower():
    label = "перерыв"
  elif "овертайм" in str(lb.get("status") or "").lower():
    label = "овертайм"
  elif "буллит" in str(lb.get("status") or "").lower():
    label = "буллиты"
  if "период" in label or label in ("овертайм", "буллиты"):
    _, minute = game_clock(ev, lb, gid)
    if minute is not None:
      label += f", {minute}'"
  return label


def build_goals(ev, home, away):
  """Один гол = один накопленный счёт. goals[] — основной источник, лента уточняет время."""
  if not isinstance(ev, dict):
    return [], []
  if isinstance(ev.get("event"), dict):
    ev = ev["event"]
  merged = {}

  def norm_score(value):
    if isinstance(value, dict):
      value = value.get("value") or value.get("score")
    m = re.search(r"(?<!\d)(\d+)\s*:\s*(\d+)(?!\d)", str(value or ""))
    if not m:
      return None, None, None
    h, a = int(m.group(1)), int(m.group(2))
    return f"{h}:{a}", h, a

  def put(score, h, a, sec, period, name, hint, tid, prio):
    cur = merged.get(score)
    if cur is None:
      merged[score] = {"score": score, "h": h, "a": a, "sec": sec, "period": period,
                       "name": (name or "?").strip() or "?", "hint": hint or "",
                       "tid": tid, "prio": prio}
      return
    if prio < cur["prio"]:
      cur["prio"] = prio
      if sec is not None:
        cur["sec"] = sec
      if period is not None:
        cur["period"] = period
      if name and name != "?":
        cur["name"] = name
      if tid is not None:
        cur["tid"] = tid
      if hint:
        cur["hint"] = hint
    else:
      if cur["sec"] is None and sec is not None:
        cur["sec"] = sec
      if cur["period"] is None and period is not None:
        cur["period"] = period
      if cur["name"] == "?" and name and name != "?":
        cur["name"] = name
      if cur["tid"] is None and tid is not None:
        cur["tid"] = tid
      if not cur["hint"] and hint:
        cur["hint"] = hint

  for goal in live_items(ev, "goals"):
    score, h, a = norm_score(goal.get("score") or goal.get("current_score") or goal.get("sscore"))
    if not score:
      continue
    author = goal.get("author") or goal.get("player") or {}
    name = author.get("name") if isinstance(author, dict) else author
    name = name or goal.get("scorer") or goal.get("player_name")
    tid = (author.get("team_id") if isinstance(author, dict) else None) or goal.get("team_id")
    try:
      period = int(goal.get("period") or goal.get("period_number"))
    except (TypeError, ValueError):
      period = None
    put(score, h, a, event_time_sec(goal), period, name,
        goal.get("team_name") or "", tid, 0)

  for event in live_items(ev, "text_events"):
    txt = str(event.get("text") or event.get("description") or "")
    low = txt.lower()
    typ = str(event.get("type") or event.get("event_type") or "").lower()
    if typ not in ("goal", "гол", "score") and not any(
        x in low for x in ("изменение счета", "изменение счёта", "забрасывает", "забросил", "забивает", "гол.")):
      continue
    score, h, a = norm_score(event.get("score") or event.get("current_score"))
    if not score:
      score, h, a = norm_score(txt)
    if not score:
      continue
    author = event.get("author") or event.get("player") or {}
    if isinstance(author, dict):
      name, tid = author.get("name"), author.get("team_id")
    else:
      name, tid = (str(author) if author else None), event.get("team_id")
    if not name or name == "?":
      m = re.search(r"\d+\s*:\s*\d+\.\s*(?:№?\d+[.]\s*)?([^.(]+)", txt)
      if m:
        name = m.group(1).strip(" .")
    try:
      period = int(event.get("period") or event.get("period_number"))
    except (TypeError, ValueError):
      period = None
    put(score, h, a, event_time_sec(event), period, name, txt, tid, 1)

  ordered = sorted(merged.values(), key=lambda x: (x["h"] + x["a"], x["h"]))
  goals, period_scores, prev = [], {}, (0, 0)
  ta_id = (ev.get("team_a") or {}).get("id")
  tb_id = (ev.get("team_b") or {}).get("id")
  for item in ordered:
    h, a, sec, per = item["h"], item["a"], item["sec"], item["period"]
    if h > prev[0] and a == prev[1]:
      team = home
    elif a > prev[1] and h == prev[0]:
      team = away
    elif item["tid"] is not None and str(item["tid"]) == str(ta_id):
      team = home
    elif item["tid"] is not None and str(item["tid"]) == str(tb_id):
      team = away
    elif item["hint"] and home.lower() in item["hint"].lower():
      team = home
    elif item["hint"] and away.lower() in item["hint"].lower():
      team = away
    else:
      team = "?"
    if per not in (1, 2, 3, 4, 5) and sec is not None:
      per = min(5, sec // 1200 + 1) if sec < 3600 else min(5, 4 + (sec - 3600) // 300 + 1)
    minute = None
    if sec is not None:
      base = (per - 1) * 1200 if per in (1, 2, 3) else (3600 + (per - 4) * 300 if per in (4, 5) else 0)
      minute = max(1, (max(0, sec - base) - 1) // 60 + 1)
    goals.append({"min": minute, "period": per, "name": item["name"], "team": team, "score": item["score"]})
    if per in (1, 2, 3):
      row = period_scores.setdefault(per, [0, 0])
      row[0] += max(0, h - prev[0])
      row[1] += max(0, a - prev[1])
    prev = (h, a)
  current = ev_period(ev)
  if current not in (1, 2, 3):
    current = max(period_scores) if period_scores else max((g["period"] or 1 for g in goals), default=1)
  period_lines = [f"{period_scores.get(p, [0, 0])[0]}:{period_scores.get(p, [0, 0])[1]}"
                  for p in range(1, min(current, 3) + 1)]
  return goals, period_lines


def zone_sequence(poss_h):
  slots = 12
  nh = round(slots * poss_h / 100)
  na = round(slots * (100 - poss_h) / 100)
  nn = max(0, slots - nh - na)
  counts = {"home": nh, "away": na, "neutral": nn}
  order = sorted(counts, key=lambda k: -counts[k])
  seq = []
  while sum(counts.values()):
    for k in order:
      if counts[k]:
        seq.append(k)
        counts[k] -= 1
  return seq or ["home", "neutral", "away", "neutral"]


def tracker_payload(ev, home, away, ta, tb, lb, kr, gid):
  lb = lb or {}
  kr = kr or {}
  clock, minute = game_clock(ev, lb, gid)
  label = period_label(ev, lb, kr, gid)
  sc = str(ev.get("sscore") or ev.get("score") or "0:0")
  sh, sa = 0, 0
  if ":" in sc:
    try:
      sh, sa = (int(x) for x in sc.split(":")[:2])
    except ValueError:
      pass
  if lb.get("score_h") is not None:
    sh, sa = lb["score_h"], lb["score_a"]
  pens = []
  for v in live_items(ev, "violations"):
    start = event_time_sec(v)
    mins = v.get("minutes") or v.get("duration_minutes") or v.get("duration") or 2
    try:
      total = int(mins) * 60
    except (TypeError, ValueError):
      total = 120
    if start is None or clock is None or start > clock:
      continue
    remain = total - (clock - start)
    if remain <= 0:
      continue
    vt = v.get("team") or {}
    tname = vt.get("name") if isinstance(vt, dict) else None
    side = "home" if tname == home else ("away" if tname == away else None)
    if side is None:
      tid = v.get("team_id")
      side = "home" if tid == ta.get("id") else ("away" if tid == tb.get("id") else "home")
    pens.append({"side": side, "name": (v.get("violator") or {}).get("name") or "",
                 "remain": remain, "total": total})
  n_home_pen = sum(1 for p in pens if p["side"] == "home")
  n_away_pen = sum(1 for p in pens if p["side"] == "away")
  pp_home = n_away_pen > n_home_pen
  pp_away = n_home_pen > n_away_pen
  events, weight = [], {"home": 0, "away": 0}
  for e in live_items(ev, "text_events"):
    t = event_time_sec(e)
    if t is None:
      continue
    txt = str(e.get("text") or "")
    low = txt.lower()
    side = "home" if home in txt else ("away" if away in txt else None)
    if low.startswith("гол") or "забивает" in low:
      kind, zone = "goal", (side or "home")
      weight[zone] += 3
    elif "бросок" in low or "сейв" in low or "вратар" in low:
      kind, zone = "shot", (side or "neutral")
      if side:
        weight[side] += 2
    elif "вбрасывание" in low:
      kind, zone = "faceoff", "neutral"
    elif "атака" in low or "зона" in low or "синяя" in low:
      kind, zone = "attack", (side or "neutral")
      if side:
        weight[side] += 1
    else:
      continue
    events.append({"t": t, "zone": zone, "kind": kind, "side": side or "neutral"})
  events.sort(key=lambda x: x["t"])
  puck_h = pd.to_numeric(ta.get("total_puck_control_time"), errors="coerce")
  puck_a = pd.to_numeric(tb.get("total_puck_control_time"), errors="coerce")
  poss_h, poss_label = None, ""
  if pd.notna(puck_h) and pd.notna(puck_a) and (puck_h + puck_a) > 0:
    poss_h, poss_label = round(100 * float(puck_h) / float(puck_h + puck_a)), "контроль шайбы · API"
  else:
    attack_h = pd.to_numeric(kr.get("attack_h"), errors="coerce")
    attack_a = pd.to_numeric(kr.get("attack_a"), errors="coerce")
    if pd.notna(attack_h) and pd.notna(attack_a) and (attack_h + attack_a) > 0:
      poss_h, poss_label = round(100 * float(attack_h) / float(attack_h + attack_a)), "время в атаке · не владение"
  return {
      "home": home, "away": away,
      "home_color": team_color(home), "away_color": team_color(away),
      "score_h": sh, "score_a": sa,
      "pp_home": pp_home, "pp_away": pp_away,
      "clock_sec": clock, "clock_label": label,
      "penalties": pens, "events": events,
      "zone_seq": [],
      "poss_h": poss_h, "poss_a": (100 - poss_h) if poss_h is not None else None,
      "poss_label": poss_label,
      "attack_h_s": kr.get("attack_h_s") or "", "attack_a_s": kr.get("attack_a_s") or "",
  }


def tracker_html(p):
  period_scores = p.get("period_scores") or []
  periods_html = ""
  if period_scores:
    periods_html = ('<div class="periods">'
                    + " &nbsp; | &nbsp; ".join(esc(s) for s in period_scores)
                    + '</div>')
  pp_h = '<span class="pp">PP</span>' if p["pp_home"] else ""
  pp_a = '<span class="pp">PP</span>' if p["pp_away"] else ""
  attack = (f'<div class="attack">Время в атаке&nbsp; <b>{esc(p["attack_h_s"])}</b> : '
            f'<b>{esc(p["attack_a_s"])}</b></div>') if p.get("attack_h_s") else ""
  data = json.dumps(p, ensure_ascii=False)
  return f"""<!doctype html><html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0}}
body{{background:linear-gradient(180deg,#081827,#06121f);color:#e2e8f0;
  font:14px/1.4 system-ui,'Segoe UI',Roboto,sans-serif;padding:10px}}
.sb{{display:flex;align-items:center;justify-content:space-between;gap:10px;
  background:linear-gradient(160deg,#10293d,#0b1e30);border:1px solid #1d3a52;border-radius:12px;
  padding:10px 14px;margin-bottom:10px}}
.team{{display:flex;align-items:center;gap:8px;font-weight:800;font-size:15px}}
.dot{{width:14px;height:14px;border-radius:4px;box-shadow:0 0 12px currentColor;flex:none}}
.pp{{font-size:11px;font-weight:800;color:#06121f;background:#f59e0b;border-radius:6px;padding:2px 6px;
  animation:blink 1.2s ease-in-out infinite}}
@keyframes blink{{50%{{opacity:.55}}}}
.mid{{text-align:center}}
.score{{font-size:30px;font-weight:900;letter-spacing:.06em}}
.clock{{color:#22d3ee;font-weight:700;font-family:ui-monospace,Menlo,monospace;font-size:13px}}
.periods{{color:#8fa8bd;font-size:12px;font-family:ui-monospace,Menlo,monospace;font-weight:700;
  margin-top:3px;letter-spacing:.05em}}
.rinkwrap{{position:relative;border:1px solid #1d3a52;border-radius:14px;overflow:hidden;
  background:radial-gradient(600px 300px at 50% 40%,rgba(34,211,238,.10),transparent 70%),#0b1e30}}
svg{{display:block;width:100%;height:auto}}
.pens{{position:absolute;top:8px;right:8px;display:flex;flex-direction:column;gap:6px;align-items:flex-end}}
.pen{{background:linear-gradient(160deg,#ef4444,#b91c1c);color:#fff;border-radius:8px;padding:4px 9px;
  font:700 12px ui-monospace,Menlo,monospace;box-shadow:0 6px 16px rgba(239,68,68,.4);
  display:flex;gap:7px;align-items:center;animation:rise .3s ease both}}
@keyframes rise{{from{{opacity:0;transform:translateY(-6px)}}to{{opacity:1;transform:none}}}}
.pen .who{{font:600 10px system-ui;opacity:.9;max-width:90px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.zones{{position:absolute;left:8px;bottom:8px;display:flex;gap:6px}}
.zone{{font-size:11px;font-weight:700;color:#8fa8bd;border:1px solid #1d3a52;border-radius:999px;
  padding:3px 9px;background:rgba(6,18,31,.65);transition:all .25s}}
.zone.on{{color:#06121f;background:#22d3ee;border-color:#22d3ee;box-shadow:0 0 14px rgba(34,211,238,.5)}}
.poss{{margin-top:10px}}
.possbar{{display:flex;height:10px;border-radius:999px;overflow:hidden;border:1px solid #1d3a52}}
.possbar div{{transition:width .6s ease}}
.posslabel{{display:flex;justify-content:space-between;font-size:12px;margin-top:4px;font-weight:700}}
.posslabel .h{{color:{POSS_HOME}}} .posslabel .a{{color:{POSS_AWAY}}}
.posslabel .c{{color:#8fa8bd;font-weight:600}}
.attack{{text-align:center;color:#8fa8bd;font-size:11px;margin-top:3px}}
.attack b{{color:#e2e8f0;font-family:ui-monospace,Menlo,monospace}}
</style></head><body>
<div class="sb">
  <div class="team"><span class="dot" style="background:{p['home_color']};color:{p['home_color']}"></span>{esc(p['home'])} {pp_h}</div>
  <div class="mid">
    <div class="score">{p['score_h']} : {p['score_a']}</div>
    <div class="clock">{esc(p['clock_label'])}</div>
    {periods_html}
  </div>
  <div class="team">{pp_a} {esc(p['away'])}<span class="dot" style="background:{p['away_color']};color:{p['away_color']}"></span></div>
</div>
<div class="rinkwrap">
  <svg viewBox="0 0 600 300" aria-label="rink">
    <rect x="10" y="10" width="580" height="280" rx="70" fill="rgba(226,232,240,.03)" stroke="rgba(226,232,240,.20)" stroke-width="2"/>
    <line x1="300" y1="10" x2="300" y2="290" stroke="rgba(239,68,68,.40)" stroke-width="2"/>
    <line x1="200" y1="10" x2="200" y2="290" stroke="rgba(96,165,250,.40)" stroke-width="2"/>
    <line x1="400" y1="10" x2="400" y2="290" stroke="rgba(96,165,250,.40)" stroke-width="2"/>
    <line x1="45" y1="30" x2="45" y2="270" stroke="rgba(239,68,68,.30)" stroke-width="1.5"/>
    <line x1="555" y1="30" x2="555" y2="270" stroke="rgba(239,68,68,.30)" stroke-width="1.5"/>
    <circle cx="300" cy="150" r="40" fill="none" stroke="rgba(96,165,250,.30)" stroke-width="1.5"/>
    <circle cx="300" cy="150" r="3" fill="rgba(96,165,250,.5)"/>
    <circle cx="110" cy="80" r="34" fill="none" stroke="rgba(239,68,68,.28)" stroke-width="1.5"/>
    <circle cx="110" cy="220" r="34" fill="none" stroke="rgba(239,68,68,.28)" stroke-width="1.5"/>
    <circle cx="490" cy="80" r="34" fill="none" stroke="rgba(239,68,68,.28)" stroke-width="1.5"/>
    <circle cx="490" cy="220" r="34" fill="none" stroke="rgba(239,68,68,.28)" stroke-width="1.5"/>
    <circle cx="110" cy="80" r="3" fill="rgba(239,68,68,.5)"/><circle cx="110" cy="220" r="3" fill="rgba(239,68,68,.5)"/>
    <circle cx="490" cy="80" r="3" fill="rgba(239,68,68,.5)"/><circle cx="490" cy="220" r="3" fill="rgba(239,68,68,.5)"/>
    <path d="M45 130 q22 20 0 40" fill="rgba(96,165,250,.12)" stroke="rgba(96,165,250,.35)" stroke-width="1.5"/>
    <path d="M555 130 q-22 20 0 40" fill="rgba(96,165,250,.12)" stroke="rgba(96,165,250,.35)" stroke-width="1.5"/>
    <rect x="38" y="138" width="7" height="24" fill="none" stroke="rgba(239,68,68,.5)" stroke-width="1.5"/>
    <rect x="555" y="138" width="7" height="24" fill="none" stroke="rgba(239,68,68,.5)" stroke-width="1.5"/>
    <polyline id="trail" fill="none" stroke="rgba(34,211,238,.45)" stroke-width="2" stroke-linecap="round"/>
    <circle id="puck" r="6" fill="#0b1e30" stroke="#e2e8f0" stroke-width="2"/>
    <circle id="puckglow" r="11" fill="none" stroke="rgba(34,211,238,.35)" stroke-width="1.5"/>
  </svg>
  <div class="pens" id="pens"></div>
  <div class="zones">
    <span class="zone" id="z-home">Атака {esc(p['home'])}</span>
    <span class="zone" id="z-neutral">Нейтральная</span>
    <span class="zone" id="z-away">Атака {esc(p['away'])}</span>
  </div>
</div>
<div class="poss">
{f'<div class="possbar"><div style="background:{POSS_HOME};width:{p["poss_h"]}%"></div><div style="background:{POSS_AWAY};width:{p["poss_a"]}%"></div></div><div class="posslabel"><span class="h">{esc(p["home"])} {p["poss_h"]}%</span><span class="c">{esc(p.get("poss_label") or "")}</span><span class="a">{esc(p["away"])} {p["poss_a"]}%</span></div>' if p.get('poss_h') is not None else ''}
{attack}
</div>
<script>
const D = {data};
const ANCH = {{home:[490,150], away:[110,150], neutral:[300,150]}};
const puck = document.getElementById('puck'), glow = document.getElementById('puckglow'),
      trail = document.getElementById('trail'), pensEl = document.getElementById('pens');
const zEls = {{home:document.getElementById('z-home'), away:document.getElementById('z-away'), neutral:document.getElementById('z-neutral')}};
let pos = [300,150], trailPts = [], last = performance.now(), startWall = last;
let pens = D.penalties.map(p => ({{...p}}));
function fmt(s){{ if (s===null || s===undefined) return '--:--'; s=Math.max(0,Math.round(s)); return String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0'); }}
function renderPens(){{
  pensEl.innerHTML = pens.filter(p=>p.remain>0).map(p =>
    `<div class="pen"><span class="who">${{p.side==='home'?D.home:D.away}} ${{p.name?('· '+p.name):''}}</span><span>${{fmt(p.remain)}}</span></div>`).join('');
}}
function target(now){{
  const clock = (D.clock_sec===null || D.clock_sec===undefined) ? -1 : D.clock_sec + (now - startWall)/1000;
  let zone = null;
  for (let i = D.events.length - 1; i >= 0; i--){{
    const e = D.events[i];
    if (clock < 0 || e.t > clock) continue;
    if ((e.kind === 'goal' || e.kind === 'shot') && e.side !== 'neutral' && clock - e.t < 25){{ zone = e.side; }}
    break;
  }}
  if (!zone){{ zone = 'neutral'; }}
  return {{zone, clock}};
}}
function frame(now){{
  const dt = Math.min(0.1,(now-last)/1000); last = now;
  pens.forEach(p=>p.remain-=dt); renderPens();
  const {{zone}} = target(now);
  const a = ANCH[zone] || ANCH.neutral;
  const jx = Math.sin(now/300)*14, jy = Math.cos(now/420)*22;
  pos[0] += (a[0]+jx-pos[0])*0.05; pos[1] += (a[1]+jy-pos[1])*0.05;
  puck.setAttribute('cx',pos[0]); puck.setAttribute('cy',pos[1]);
  glow.setAttribute('cx',pos[0]); glow.setAttribute('cy',pos[1]);
  trailPts.push(pos.slice()); if (trailPts.length>26) trailPts.shift();
  trail.setAttribute('points', trailPts.map(p=>p.join(',')).join(' '));
  for (const k in zEls) zEls[k].classList.toggle('on', k===zone);
  requestAnimationFrame(frame);
}}
renderPens(); requestAnimationFrame(frame);
</script></body></html>"""


def goals_html(m):
  goals = m.get("goals") or []
  if not goals:
    return '<div class="gl"><div class="empty">Голов пока нет.</div></div>'
  rows = ""
  for g in goals:
    minute = f"{g['min']}'" if g.get("min") is not None else "—"
    rows += (f'<div class="r"><span class="gm">{esc(minute)}</span>'
             f'<span class="gn">{esc(g["name"])}</span>'
             f'<span class="gt">{esc(g["team"])}</span>'
             f'<span class="gs">{esc(g["score"])}</span></div>')
  return f'<div class="gl">{rows}</div>'


@st.cache_data(ttl=20, show_spinner=False)
def webcaster_event_rows(season):
  """События сезона из расписания Webcaster с обоими ID."""
  result, seen = [], set()
  for page in range(1, 41):
    try:
      response = requests.get(BASE_API + "/events_v2.json",
                              params={"season": season, "stage": "regular", "page": page, "locale": "ru"},
                              headers=UA, timeout=12)
      response.raise_for_status()
      payload = response.json()
    except Exception:
      break
    if isinstance(payload, dict):
      rows = payload.get("events") or payload.get("data") or payload.get("items") or []
    elif isinstance(payload, list):
      rows = payload
    else:
      rows = []
    if not rows:
      break
    for row in rows:
      event = row.get("event") if isinstance(row, dict) else None
      if not isinstance(event, dict) and isinstance(row, dict) and row.get("id"):
        event = row
      if not isinstance(event, dict):
        continue
      try:
        key = int(event.get("id"))
      except (TypeError, ValueError):
        continue
      if key not in seen:
        seen.add(key)
        result.append(event)
  return result


@st.cache_data(ttl=300, show_spinner=False)
def webcaster_event_index(season):
  index = {}
  for event in webcaster_event_rows(season):
    try:
      event_id = event.get("id")
      khl_id = event.get("khl_id") or event.get("match_id")
      if event_id is not None and khl_id is not None:
        index[int(khl_id)] = int(event_id)
    except (TypeError, ValueError):
      continue
  return index


def fetch_webcaster_event(event_id):
  try:
    response = requests.get(BASE_API + "/event_v2.json",
                            params={"id": int(event_id), "locale": "ru"},
                            headers=UA, timeout=15)
    response.raise_for_status()
    payload = response.json()
  except Exception:
    return None
  event = payload.get("event") if isinstance(payload, dict) else None
  if not isinstance(event, dict) and isinstance(payload, dict) and "khl_id" in payload:
    event = payload
  return event if isinstance(event, dict) else None


def event_is_live(ev):
  if not isinstance(ev, dict):
    return False
  state = " ".join(str(ev.get(k) or "") for k in
                   ("game_state_key", "state", "status", "game_status")).lower()
  if any(token in state for token in ("finished", " заверш", "окончен", "ended", "final")):
    return False
  if any(token in state for token in ("not_yet_started", "scheduled", "предстоящ", "не начался")):
    return False
  if any(token in state for token in
         ("in_progress", "inprogress", "live", "playing", "ongoing", "active", "идет", "идёт", "в игре")):
    return True
  try:
    return int(ev.get("period")) in (1, 2, 3, 4, 5)
  except (TypeError, ValueError):
    return False


def _event_start_seconds(ev):
  for key in ("start_at", "event_start_at", "start_at_day"):
    value = ev.get(key)
    try:
      value = float(value)
      if value > 10 ** 12:
        value /= 1000.0
      if value > 0:
        return value
    except (TypeError, ValueError):
      pass
  return None


def fetch_event(gid):
  try:
    gid = int(gid)
  except (TypeError, ValueError):
    return None
  event = fetch_webcaster_event(gid)
  if event:
    try:
      if int(event.get("id", -1)) == gid or int(event.get("khl_id", -1)) == gid:
        return event
    except (TypeError, ValueError):
      pass
  season = datetime.now().year if datetime.now().month >= 7 else datetime.now().year - 1
  event_id = webcaster_event_index(season).get(gid)
  return fetch_webcaster_event(event_id) if event_id is not None else None


def fresh_event(gid):
  key = f"fresh_{gid}"
  hit = st.session_state.get(key)
  if hit and time.time() - hit[0] < 300:
    return hit[1]
  ev = fetch_event(gid)
  if ev:
    st.session_state[key] = (time.time(), ev)
  return ev


@st.cache_data(ttl=60, show_spinner=False)
def recent_finish_updates():
  """Догон статусов из API за CATCHUP_HOURS часов; подтверждённые финиши кэшируются."""
  now = datetime.now(timezone.utc)
  g = read_csv(GAMES, ["start_at_utc"])
  if g.empty:
    return {}
  g["start_at_utc"] = pd.to_datetime(g["start_at_utc"], utc=True)
  cand = g[(g["state"] != "finished") & (g["start_at_utc"] <= now) &
           (g["start_at_utc"] >= now - timedelta(hours=CATCHUP_HOURS))]
  out = {}
  for r in cand.itertuples(index=False):
    gid = int(r.game_id)
    if gid in FINISHED_CACHE:
      out[gid] = FINISHED_CACHE[gid]
      continue
    ev = fetch_event(gid)
    if not ev:
      continue
    state = str(ev.get("game_state_key") or ev.get("state") or "").lower()
    if "finished" not in state:
      continue
    sc = str(ev.get("sscore") or ev.get("score") or "")
    h = a = None
    if ":" in sc:
      try:
        h, a = (int(x) for x in sc.split(":")[:2])
      except ValueError:
        h = a = None
    if h is None:
      ta, tb = ev.get("team_a") or {}, ev.get("team_b") or {}
      h, a = ta.get("score"), tb.get("score")
    try:
      per = int(ev.get("period") or 0)
    except (TypeError, ValueError):
      per = 0
    upd = {"state": "finished", "score_h": h, "score_a": a,
           "went_ot": 1 if per >= 4 else 0, "went_so": 1 if per >= 5 else 0}
    if h is not None and a is not None:
      upd["home_win"] = 1 if h > a else 0
    FINISHED_CACHE[gid] = upd
    out[gid] = upd
  return out


@st.cache_data(ttl=10, show_spinner=False)
def poll_live():
  """Live-матчи: актуальное API-расписание, затем локальный CSV. Подробности — всегда event_v2."""
  try:
    now = datetime.now(timezone.utc)
    season = now.year if now.month >= 7 else now.year - 1
    api_rows = webcaster_event_rows(season)
    candidates = {}
    now_ts = now.timestamp()
    for row in api_rows:
      if not isinstance(row, dict):
        continue
      try:
        event_id = int(row.get("id"))
      except (TypeError, ValueError):
        continue
      start_ts = _event_start_seconds(row)
      in_window = start_ts is not None and now_ts - 8 * 3600 <= start_ts <= now_ts + 2 * 3600
      if event_is_live(row) or in_window:
        candidates[event_id] = row
    if not candidates:
      g = read_csv(GAMES, ["start_at_utc"])
      if not g.empty:
        g["start_at_utc"] = pd.to_datetime(g["start_at_utc"], utc=True, errors="coerce")
        win = g[(g["start_at_utc"] >= now - timedelta(hours=8)) &
                (g["start_at_utc"] <= now + timedelta(hours=2))]
        for r in win.itertuples(index=False):
          ev = fetch_event(int(r.game_id))
          if ev:
            try:
              eid = int(ev.get("id"))
            except (TypeError, ValueError):
              eid = int(r.game_id)
            candidates[eid] = ev
    lb_rows = liveball_rows()
    matches, seen_games = [], set()
    for event_id, row in candidates.items():
      detail = fetch_webcaster_event(event_id)
      ev = {**row, **detail} if isinstance(detail, dict) and detail else row
      if not event_is_live(ev):
        continue
      try:
        gid = int(ev.get("khl_id") or ev.get("match_id") or row.get("khl_id") or event_id)
      except (TypeError, ValueError):
        gid = event_id
      if gid in seen_games:
        continue
      seen_games.add(gid)
      ta, tb = ev.get("team_a") or {}, ev.get("team_b") or {}
      home, away = ta.get("name", "?"), tb.get("name", "?")
      lb = row_for(home, away, lb_rows)
      kr = khlru_live(gid, ev)
      goals, ps = build_goals(ev, home, away)
      absolute_sec = current_game_sec(ev, lb)
      if absolute_sec is not None:
        previous_anchor = CLOCK_ANCHOR.get(gid)
        if previous_anchor is None or absolute_sec > previous_anchor[0]:
          CLOCK_ANCHOR[gid] = (absolute_sec, time.time())
      payload = tracker_payload(ev, home, away, ta, tb, lb, kr, gid)
      payload["period_scores"] = ps
      matches.append({"gid": gid, "home": home, "away": away,
                      "goals": goals, "period_scores": ps, "tracker": payload})
    return {"matches": matches}
  except Exception as exc:
    return {"matches": [], "error": str(exc)}


@st.cache_data(ttl=120, show_spinner=False)
def prob_sources():
  src = {}
  for gid, v in load_journal().items():
    if v.get("p_h") is not None:
      src[gid] = (float(v["p_h"]), float(v["p_a"] if v.get("p_a") is not None else 1 - v["p_h"]))
  pr = read_csv(PRED, ["date"])
  if not pr.empty and "prob_home_win" in pr.columns:
    for r in pr.itertuples(index=False):
      if pd.notna(r.prob_home_win):
        src[int(r.game_id)] = (float(r.prob_home_win), float(1 - r.prob_home_win))
  mp = MODELS / "home_win.joblib"
  feat = read_csv(FEAT, ["date"])
  if not feat.empty and mp.exists():
    art = joblib.load(mp)
    dn = feat[feat["target_home_win"].notna()]
    if len(dn):
      p = art["model"].predict_proba(dn[art["cols"]].fillna(0))[:, 1]
      for gid, ph in zip(dn["game_id"], p):
        src[int(gid)] = (float(ph), float(1 - ph))
  return src


@st.cache_data(ttl=120, show_spinner=False)
def pp_prob_sources():
  """Резервная вероятность PP: предматчевый PRED важнее свежей модели."""
  src = {}
  pr = read_csv(PRED, ["date"])
  if not pr.empty and "prob_pp_home_win" in pr.columns:
    for r in pr.itertuples(index=False):
      v = getattr(r, "prob_pp_home_win", None)
      if pd.notna(v):
        src[int(r.game_id)] = float(v)
  mp = MODELS / "pp_home_win.joblib"
  feat = read_csv(FEAT, ["date"])
  if not feat.empty and mp.exists():
    art = joblib.load(mp)
    dn = feat[feat["target_home_win"].notna()]
    if len(dn):
      p = art["model"].predict_proba(dn[art["cols"]].fillna(0))[:, 1]
      for gid, ph in zip(dn["game_id"], p):
        src.setdefault(int(gid), float(ph))
  return src


@st.cache_data(ttl=300, show_spinner=False)
def pp_goals_map():
  if not TGS.exists():
    return {}
  t = pd.read_csv(TGS)
  g = read_csv(GAMES)
  if g.empty or t.empty:
    return {}

  def pick(cols, cands):
    for c in cands:
      if c in cols:
        return c
    return None

  gid = pick(t.columns, ["game_id", "match_id", "id"])
  tname = pick(t.columns, ["team_name", "team", "name"])
  ppcol = pick(t.columns, ["goals_pp", "pp_goals", "pp_gf", "power_play_goals",
                           "pp_goals_for", "ppg", "pp_goals_scored"])
  if not (gid and tname and ppcol):
    return {}
  if gid != "game_id":
    t = t.rename(columns={gid: "game_id"})
  t = t.merge(g[["game_id", "home_team", "away_team"]], on="game_id", how="inner")
  t["is_home"] = t[tname] == t["home_team"]
  t["pp"] = pd.to_numeric(t[ppcol], errors="coerce").fillna(0)
  hp = t[t["is_home"]].groupby("game_id")["pp"].sum()
  ap = t[~t["is_home"]].groupby("game_id")["pp"].sum()
  return {int(k): (int(hp[k]), int(ap[k])) for k in hp.index.intersection(ap.index)}


@st.cache_data(ttl=300, show_spinner=False)
def pp_goals_live(gid):
  """Запасной источник счёта по большинству: карточка матча в API."""
  ev = fetch_event(gid)
  if not ev:
    return None

  def team_pp(team):
    if not isinstance(team, dict):
      return None
    for k in ("power_play_goals", "pp_goals", "goals_pp", "ppg", "pp_goals_for"):
      v = pd.to_numeric(team.get(k), errors="coerce")
      if pd.notna(v):
        return int(v)
    return None

  h = team_pp(ev.get("team_a"))
  a = team_pp(ev.get("team_b"))
  if h is None or a is None:
    return None
  return (h, a)


def pp_score_for(gid, scores):
  """Счёт голов в большинстве: CSV -> API -> 0:0, если данных нет (ничья = проигрыш)."""
  sc = scores.get(gid)
  if sc is not None:
    return sc
  sc = pp_goals_live(gid)
  if sc is not None:
    return sc
  return (0, 0)


def norm_player(s):
  s = re.sub(r"[^А-Яа-яЁёA-Za-z\-\s]", " ", str(s or ""))
  parts = [p for p in s.split() if len(p) > 1]
  return " ".join(sorted(p.lower().replace("ё", "е") for p in parts[:2]))


def _goal_score(value):
  m = re.search(r"(?<!\d)(\d{1,2})\s*:\s*(\d{1,2})(?!\d)", str(value or ""))
  return (int(m.group(1)), int(m.group(2))) if m else None


@st.cache_data(ttl=900, show_spinner=False)
def pbp_goals_by_game():
  """Голевые события ленты по матчам: счёт + автор + период, без потери строк."""
  out = {}
  if not PBP.exists():
    return out
  pbp = pd.read_csv(PBP)
  gcol = next((c for c in ("game_id", "match_id", "id") if c in pbp.columns), None)
  tcol = next((c for c in ("text", "description", "event_text") if c in pbp.columns), None)
  ycol = next((c for c in ("type", "event_type") if c in pbp.columns), None)
  acol = next((c for c in ("author", "player", "scorer", "player_name") if c in pbp.columns), None)
  scol = next((c for c in ("score", "current_score") if c in pbp.columns), None)
  pcol = next((c for c in ("period", "period_number") if c in pbp.columns), None)
  if not gcol:
    return out
  pat = re.compile(r"\d+\s*:\s*\d+\.?\s*(?:№?\s*\d+[.)]\s*)?([А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+)")
  for r in pbp.itertuples(index=False):
    d = r._asdict()
    txt = str(d.get(tcol) or "") if tcol else ""
    typ = str(d.get(ycol) or "").lower() if ycol else ""
    low = txt.lower()
    if not (typ in ("goal", "гол", "score") or low.startswith("гол")
            or "изменение счет" in low or "изменение счёта" in low
            or "забрасывает" in low or "забросил" in low or "забивает" in low):
      continue
    try:
      per = int(d.get(pcol)) if pcol else None
    except (TypeError, ValueError):
      per = None
    if per == 5:
      continue
    sc = _goal_score(d.get(scol)) if scol else None
    if sc is None:
      sc = _goal_score(txt)
    if sc is None:
      continue
    nm = d.get(acol) if acol else None
    if not nm:
      m = pat.search(txt)
      nm = m.group(1) if m else None
    out.setdefault(int(d[gcol]), []).append({"score": sc, "author": nm, "period": per})
  return out


@st.cache_data(ttl=900, show_spinner=False)
def raw_goals_by_game(gid):
  p = RAW / f"event_{int(gid)}.json"
  if not p.exists():
    return []
  try:
    ev = json.loads(p.read_text(encoding="utf-8"))
  except Exception:
    return []
  ev = ev.get("event", ev) if isinstance(ev, dict) else {}
  out = []
  for gg in live_items(ev, "goals"):
    try:
      per = int(gg.get("period"))
    except (TypeError, ValueError):
      per = None
    if per == 5:
      continue
    sc = _goal_score(gg.get("score") or gg.get("current_score") or gg.get("sscore"))
    if sc is None:
      continue
    a = gg.get("author") or gg.get("player") or {}
    nm = a.get("name") if isinstance(a, dict) else a
    nm = nm or gg.get("scorer") or gg.get("player_name")
    out.append({"score": sc, "author": nm, "period": per})
  return out


def double_facts(gid, score_h=None, score_a=None, went_so=None):
  """Объединяет RAW и ленту по накопленному счёту; буллиты не считаются.
  complete=True только если авторов найдено не меньше, чем голов в матче —
  иначе результат не выдумывается."""
  gid = int(gid)
  by_score = {}
  for rec in raw_goals_by_game(gid) + pbp_goals_by_game().get(gid, []):
    cur = by_score.get(rec["score"])
    if cur is None or (not cur.get("author") and rec.get("author")):
      by_score[rec["score"]] = rec
  names = [norm_player(r["author"]) for r in by_score.values() if r.get("author")]
  found = len(names)
  expected = None
  if score_h is not None and score_a is not None and pd.notna(score_h) and pd.notna(score_a):
    expected = int(score_h) + int(score_a) - (1 if went_so == 1 else 0)
  counts = Counter(names)
  return {"max_goals": max(counts.values()) if counts else None,
          "found": found, "expected": expected,
          "complete": expected is not None and found >= expected,
          "authors": dict(counts)}


def season_start_utc():
  now = datetime.now(timezone.utc)
  year = now.year if now.month >= 7 else now.year - 1
  return pd.Timestamp(f"{year}-07-01", tz="UTC")


@st.cache_data(ttl=300, show_spinner=False)
def team_rolling():
  """Средние забитые и тотал за последние DBL_N матчей команды (для будущих матчей)."""
  g = read_csv(GAMES, ["start_at_utc"])
  if g.empty:
    return pd.DataFrame(columns=["gf", "tot"])
  g["start_at_utc"] = pd.to_datetime(g["start_at_utc"], utc=True)
  fin = g[g["state"] == "finished"].dropna(subset=["score_h", "score_a"]).sort_values("start_at_utc")
  rows = []
  for r in fin.itertuples(index=False):
    rows.append((r.home_team, r.start_at_utc, int(r.game_id), int(r.score_h)))
    rows.append((r.away_team, r.start_at_utc, int(r.game_id), int(r.score_a)))
  if not rows:
    return pd.DataFrame(columns=["gf", "tot"])
  h = pd.DataFrame(rows, columns=["team", "ts", "gid", "gf"]).sort_values(["team", "ts"])
  h["tot"] = h.groupby("gid")["gf"].transform("sum")
  return h.groupby("team").tail(DBL_N).groupby("team")[["gf", "tot"]].mean()


def dbl_flags(home, away, tr):
  """E — слабые атаки, C — низкий ожидаемый тотал, I — C + ТМ-команда."""
  if tr.empty or home not in tr.index or away not in tr.index:
    return [], None, None
  et = (float(tr.loc[home, "tot"]) + float(tr.loc[away, "tot"])) / 2
  mg = max(float(tr.loc[home, "gf"]), float(tr.loc[away, "gf"]))
  low = home in DBL_LOW_TEAMS or away in DBL_LOW_TEAMS
  flags = []
  if mg <= DBL_MAX_GF:
    flags.append("E")
  if et <= DBL_MAX_TOTAL:
    flags.append("C")
  if et <= DBL_MAX_TOTAL and low:
    flags.append("I")
  return flags, et, mg


@st.cache_data(ttl=900, show_spinner=False)
def dbl_dataset():
  """История «Дубль — нет» за текущий сезон с предматчевыми признаками (shift)."""
  g = read_csv(GAMES, ["start_at_utc"])
  if g.empty:
    return pd.DataFrame()
  g["start_at_utc"] = pd.to_datetime(g["start_at_utc"], utc=True)
  fin = g[g["state"] == "finished"].dropna(subset=["score_h", "score_a"]).sort_values("start_at_utc")
  rows = []
  for r in fin.itertuples(index=False):
    rows.append((r.home_team, r.start_at_utc, int(r.game_id), int(r.score_h)))
    rows.append((r.away_team, r.start_at_utc, int(r.game_id), int(r.score_a)))
  if not rows:
    return pd.DataFrame()
  h = pd.DataFrame(rows, columns=["team", "ts", "gid", "gf"]).sort_values(["team", "ts"]).reset_index(drop=True)
  h["tot"] = h.groupby("gid")["gf"].transform("sum")
  grp = h.groupby("team", sort=False)
  for c in ("gf", "tot"):
    h[f"{c}_m"] = grp[c].transform(lambda s: s.shift(1).rolling(DBL_N, min_periods=3).mean())
  cur = fin[fin["start_at_utc"] >= season_start_utc()]
  sub = h[h.gid.isin(cur.game_id)]
  hh = sub.drop_duplicates("gid", keep="first").set_index("gid")
  ha = sub.drop_duplicates("gid", keep="last").set_index("gid")
  out = []
  for r in cur.itertuples(index=False):
    gid = int(r.game_id)
    facts = double_facts(gid, r.score_h, r.score_a, getattr(r, "went_so", None))
    if not facts["complete"]:
      continue
    mx = int(facts["max_goals"])
    et = (hh["tot_m"].get(gid, float("nan")) + ha["tot_m"].get(gid, float("nan"))) / 2
    mg = max(hh["gf_m"].get(gid, float("nan")), ha["gf_m"].get(gid, float("nan")))
    out.append({"gid": gid, "date": r.start_at_utc, "home": r.home_team, "away": r.away_team,
                "double": mx >= 2, "exp_total": et, "max_gf": mg,
                "low_team": r.home_team in DBL_LOW_TEAMS or r.away_team in DBL_LOW_TEAMS})
  return pd.DataFrame(out)


def dbl_filter_stats():
  """n / винрейт / безубыточный кэф по флагам — из фактических данных сезона."""
  d = dbl_dataset()
  if d.empty:
    return {k: {"n": v[0], "p": v[1], "be": v[2]} for k, v in DBL_FALLBACK.items()}
  masks = {"E": d.max_gf <= DBL_MAX_GF,
           "C": d.exp_total <= DBL_MAX_TOTAL,
           "I": (d.exp_total <= DBL_MAX_TOTAL) & d.low_team}
  out = {}
  for k, m in masks.items():
    x = d[m.fillna(False)]
    n = len(x)
    if n < 20:
      out[k] = {"n": DBL_FALLBACK[k][0], "p": DBL_FALLBACK[k][1], "be": DBL_FALLBACK[k][2]}
      continue
    p = float((~x.double).mean())
    out[k] = {"n": n, "p": p, "be": (1 / p) if p else float("inf")}
  return out


def dbl_min_odds(flags, stats):
  vals = [stats[f]["be"] for f in flags if f in stats]
  return max(vals) if vals else None


def odds_for(gid, journal, odds_df):
  j = journal.get(gid) or {}
  if j.get("oh") and j.get("oa"):
    return (j.get("oh"), j.get("od"), j.get("oa"))
  if odds_df is not None and not odds_df.empty:
    row = odds_df[odds_df["game_id"] == gid]
    if len(row):
      r = row.iloc[0]
      return (r.get("home_win_odds"), r.get("draw_odds"), r.get("away_win_odds"))
  return (None, None, None)


def settled_bets(games_eff, odds_df, thr_edge, prob_min):
  src = prob_sources()
  journal = load_journal()
  man = load_manual()
  out = []
  fin = games_eff[games_eff["state"] == "finished"]
  for r in fin.itertuples(index=False):
    gid = int(r.game_id)
    if pd.isna(r.score_h) or pd.isna(r.score_a):
      continue
    probs = src.get(gid)
    if not probs:
      continue
    p_h, p_a = probs
    v = row_value(p_h, p_a, None, odds_for(gid, journal, odds_df), man.get(gid, {}), K_OT, thr_edge / 100)
    if v["ml_source"] == "none":
      continue
    cands = []
    for side, e, p in (("home", v["edge_home"], p_h), ("away", v["edge_away"], p_a)):
      if e is None:
        continue
      e_pp = e * 100
      if e_pp > thr_edge and p * 100 >= prob_min:
        cands.append((side, e_pp, p))
    if not cands:
      continue
    side, edge, p = max(cands, key=lambda c: c[1])
    odds_val = v["ml_odds"][side]
    if not isinstance(odds_val, (int, float)) or odds_val <= 1:
      continue
    home_won = r.score_h > r.score_a
    win = (side == "home" and home_won) or (side == "away" and not home_won)
    # edge уже в процентных пунктах (пришёл из cands) — повторно не умножаем.
    out.append({"date": r.start_at_utc, "gid": gid,
                "match": f"{r.home_team} — {r.away_team}", "score": score_label(r),
                "side": side, "odds": odds_val, "edge": edge,
                "rec": f"{'П1' if side == 'home' else 'П2'} за {odds_val:.2f}",
                "win": bool(win), "profit": STAKE * (odds_val - 1) if win else -STAKE})
  return out


def settled_pp_bets(games_eff):
  """Голы в большинстве: ставка существует, если введён коэффициент.
  Сторона и вероятность — из фиксации при вводе; история не пересчитывается."""
  scores = pp_goals_map()
  man = load_manual()
  probs = pp_prob_sources()
  out = []
  fin = games_eff[games_eff["state"] == "finished"]
  for r in fin.itertuples(index=False):
    gid = int(r.game_id)
    m = man.get(gid, {})
    h_o, a_o = m.get("pp_home"), m.get("pp_away")
    h_ok = isinstance(h_o, (int, float)) and pd.notna(h_o) and h_o > 1
    a_ok = isinstance(a_o, (int, float)) and pd.notna(a_o) and a_o > 1
    side = m.get("pp_side")
    if side in ("home", "away"):
      odds_val = h_o if side == "home" else a_o
    elif h_ok and not a_ok:
      side, odds_val = "home", h_o
    elif a_ok and not h_ok:
      side, odds_val = "away", a_o
    elif h_ok and a_ok:
      side, odds_val = "home", h_o
    else:
      continue
    if not (isinstance(odds_val, (int, float)) and pd.notna(odds_val) and odds_val > 1):
      continue
    ps = m.get("pp_prob")
    if ps is None:
      p = probs.get(gid)
      ps = (float(p) if side == "home" else 1.0 - float(p)) if p is not None else None
    h, a = pp_score_for(gid, scores)
    win = (h > a) if side == "home" else (a > h)
    out.append({"date": r.start_at_utc, "gid": gid,
                "match": f"{r.home_team} — {r.away_team}", "score": f"{h}:{a}",
                "side": side, "odds": float(odds_val),
                "edge": (float(ps) - 1.0 / float(odds_val)) * 100 if ps is not None else None,
                "rec": f"{'П1' if side == 'home' else 'П2'} за {odds_val:.2f}",
                "win": bool(win), "profit": STAKE * (odds_val - 1) if win else -STAKE})
  return out


def settled_double_bets(games_eff):
  """«Дубль — нет»: считаем все сыгранные матчи с введённым кэфом.
  Выигрыш только если авторы известны для ВСЕХ голов матча; при нехватке
  данных показываем «нет данных», а не ложный выигрыш."""
  man = load_manual()
  out = []
  fin = games_eff[games_eff["state"] == "finished"]
  for r in fin.itertuples(index=False):
    gid = int(r.game_id)
    m = man.get(gid, {})
    o = m.get("dbl_odds")
    if not (isinstance(o, (int, float)) and pd.notna(o) and o > 1):
      continue
    facts = double_facts(gid, getattr(r, "score_h", None), getattr(r, "score_a", None),
                         getattr(r, "went_so", None))
    flags = m.get("dbl_flags") or "—"
    if not facts["complete"]:
      out.append({"date": r.start_at_utc, "gid": gid,
                  "match": f"{r.home_team} — {r.away_team}", "max_goals": None,
                  "odds": float(o), "flags": flags, "win": False, "profit": None})
      continue
    mx = int(facts["max_goals"])
    win = mx < 2
    out.append({"date": r.start_at_utc, "gid": gid,
                "match": f"{r.home_team} — {r.away_team}", "max_goals": mx,
                "odds": float(o), "flags": flags, "win": bool(win),
                "profit": STAKE * (float(o) - 1) if win else -STAKE})
  return out


def embed_video(obj):
  code = obj.get("iframe_code")
  url = obj.get("iframe_url")
  if code:
    components.html(code, height=420)
  elif url:
    u = "https:" + url if url.startswith("//") else url
    components.html(f'<iframe src="{esc(u)}" style="width:100%;height:100%;border:0;border-radius:10px" '
                    f'allow="autoplay; fullscreen; encrypted-media"></iframe>', height=400)
  else:
    st.markdown('<div class="note">Видео недоступно.</div>', unsafe_allow_html=True)


def video_url(obj):
  u = obj.get("iframe_url") or obj.get("feed_url") or ""
  return ("https:" + u if u.startswith("//") else u) if u else ""


def demo_seed():
  base = datetime.now(timezone.utc) + timedelta(days=1)
  pairs = [("Адмирал", "Амур", .361, 2.50, 4.30, 2.40), ("Сибирь", "СКА", .564, 2.70, 4.30, 2.25),
           ("Авангард", "Барыс", .733, 1.65, 4.40, 4.60), ("Торпедо", "Лада", .794, 1.40, 5.80, 6.00),
           ("Динамо Мн", "ХК Сочи", .720, 1.55, 4.60, 5.20), ("Лада", "ЦСКА", .242, 6.50, 4.80, 1.35),
           ("Ак Барс", "Динамо М", .563, 2.30, 4.20, 2.80), ("Драконы", "Адмирал", .668, 1.80, 4.50, 4.00)]
  rows = []
  for i, (h, a, p, oh, od, oa) in enumerate(pairs):
    rows.append({"game_id": 900000 + i, "date": (base + timedelta(days=i // 3)).date(),
                 "home_team_name": h, "away_team_name": a, "elo_diff": round((p - .5) * 600, 1),
                 "prob_home_win": p, "prob_pp_home_win": round(.5 + (p - .5) * .8, 3),
                 "home_win_odds": oh, "draw_odds": od, "away_win_odds": oa, "bookmaker_url": ""})
  return pd.DataFrame(rows)


pred = read_csv(PRED, ["date"])
demo = pred.empty
if demo:
  pred = demo_seed()
if "prob_away_win" not in pred.columns:
  pred["prob_away_win"] = 1 - num(pred["prob_home_win"])
if "prob_pp_home_win" not in pred.columns:
  pred["prob_pp_home_win"] = None

games = read_csv(GAMES, ["start_at_utc"])
if not games.empty:
  games["start_at_utc"] = pd.to_datetime(games["start_at_utc"], utc=True).dt.tz_convert("Europe/Moscow")
  for gid, u in recent_finish_updates().items():
    for k, val in u.items():
      if k in games.columns:
        games.loc[games["game_id"] == gid, k] = val
pbp = read_csv(PBP)
odds = read_csv(ODDS)
manual = load_manual()
K_OT = 0.5
if not games.empty and {"went_ot", "went_so", "home_win"} <= set(games.columns):
  ot = games[((games["went_ot"] == 1) | (games["went_so"] == 1)) & games["home_win"].notna()]
  if len(ot):
    K_OT = float(ot["home_win"].mean())

st.session_state.setdefault("min_edge", 4.0)

st.title("KHL Predictor")
st.markdown('<span class="note">value-доска: наши калиброванные вероятности против линии Fonbet. '
            'Зелёным — сторона, где модель видит перевес над линией. '
            'Ячейки ML П1 / ML П2, «Коэффициент» (голы в большинстве) и «Дубль — нет» заполняются вручную.</span>'
            + (' <span class="badge warn">демо-данные: запусти scripts/refresh.py</span>' if demo else ''),
            unsafe_allow_html=True)

tab_board, tab_stats, tab_live, tab_match = st.tabs(
    ["📊 Value-доска", "🧾 Статистика", "🔴 Live", "🎬 Матч: лента и видео"])

with tab_board:
  st.slider("Мин. край, п.п. (только для побед)", 0.0, 15.0, step=0.5, key="min_edge")
  thr = float(st.session_state.min_edge)

  board = pred.copy()
  if not games.empty:
    board = board.merge(games[["game_id", "state", "score_h", "score_a", "went_ot", "went_so", "start_at_utc"]],
                        on="game_id", how="left")
  else:
    board["state"] = "scheduled"
  if not odds.empty and "home_win_odds" not in board.columns:
    board = board.merge(odds[["game_id", "home_win_odds", "draw_odds", "away_win_odds", "bookmaker_url"]],
                        on="game_id", how="left")
  for col in ("home_win_odds", "draw_odds", "away_win_odds", "bookmaker_url", "state"):
    if col not in board.columns:
      board[col] = None

  start_src = board["start_at_utc"] if "start_at_utc" in board.columns else pd.to_datetime(board["date"])
  starts = pd.to_datetime(start_src, utc=True)
  view = board[(board["state"] != "finished") & (starts > pd.Timestamp.now(tz="UTC"))]
  view = view.sort_values("date").reset_index(drop=True)

  tr = team_rolling()
  dstats = dbl_filter_stats()

  disp_rows, gids, snapshots, pp_sides, pp_probs = [], [], [], [], []
  dbl_flag_list, dbl_watch = [], []
  date_src = view["start_at_utc"] if "start_at_utc" in view.columns else pd.to_datetime(view["date"])
  dates = pd.to_datetime(date_src).dt.strftime("%d.%m %H:%M").tolist()
  for i, r in enumerate(view.itertuples(index=False)):
    gid = int(r.game_id)
    oh_raw = getattr(r, "home_win_odds", None)
    od_raw = getattr(r, "draw_odds", None)
    oa_raw = getattr(r, "away_win_odds", None)
    man = manual.get(gid, {})
    v = row_value(r.prob_home_win, r.prob_away_win, getattr(r, "prob_pp_home_win", None),
                  (oh_raw, od_raw, oa_raw), man, K_OT, thr / 100)
    eh, ea = v["edge_home"], v["edge_away"]
    eh_pp = eh * 100 if eh is not None else None
    ea_pp = ea * 100 if ea is not None else None
    oh, oa = v["ml_odds"]["home"], v["ml_odds"]["away"]
    has_line = v["ml_source"] != "none"
    side = None
    if has_line:
      cands = []
      if eh_pp is not None and eh_pp >= thr:
        cands.append(("home", eh_pp))
      if ea_pp is not None and ea_pp >= thr:
        cands.append(("away", ea_pp))
      if cands:
        side = max(cands, key=lambda c: c[1])[0]
      snapshots.append({"game_id": gid, "p_h": float(r.prob_home_win), "p_a": float(r.prob_away_win),
                        "oh": oh_raw, "od": od_raw, "oa": oa_raw,
                        "mh": man.get("ml_home"), "ma": man.get("ml_away")})
    if not has_line:
      rec_text = "—"
    elif side is None:
      rec_text = "❌ Пропуск"
    else:
      rec_text = f"✅ {'П1' if side == 'home' else 'П2'} за {(oh if side == 'home' else oa):.2f}"
    best = max([x for x in (eh_pp, ea_pp) if x is not None], default=None)

    p_pp = getattr(r, "prob_pp_home_win", None)
    if isinstance(p_pp, (int, float)) and pd.notna(p_pp):
      pp_side = "home" if p_pp >= 0.5 else "away"
      pp_prob = float(p_pp) if pp_side == "home" else 1.0 - float(p_pp)
      pp_text = f"{'П1' if pp_side == 'home' else 'П2'} - {pp_prob:.0%}"
      if pp_prob < PP_PROB_MIN:
        pp_text += " · пропуск"
      pp_odds = man.get("pp_home") if pp_side == "home" else man.get("pp_away")
    else:
      pp_side, pp_prob, pp_text, pp_odds = None, None, "—", None

    flags, et, mg = dbl_flags(r.home_team_name, r.away_team_name, tr)
    dbl_flag_list.append(flags)
    saved_dbl = man.get("dbl_odds")
    if flags:
      dbl_cell = f"{float(saved_dbl):.2f}" if isinstance(saved_dbl, (int, float)) and pd.notna(saved_dbl) else ""
      need = dbl_min_odds(flags, dstats)
      dbl_watch.append({"Матч": f"{r.home_team_name} — {r.away_team_name}", "Старт": dates[i],
                        "ожид. тотал": et, "макс. атака": mg, "flags": flags, "need": need,
                        "odds": saved_dbl})
    else:
      dbl_cell = "пропуск"

    gids.append(gid)
    pp_sides.append(pp_side)
    pp_probs.append(pp_prob)
    disp_rows.append({
        "Дата": dates[i],
        "Хозяева": ("🟢 " + r.home_team_name) if side == "home" else r.home_team_name,
        "Гости": ("🟢 " + r.away_team_name) if side == "away" else r.away_team_name,
        "П1 %": fmt_pct(r.prob_home_win),
        "П2 %": fmt_pct(r.prob_away_win),
        "ML П1": float(oh) if isinstance(oh, (int, float)) and pd.notna(oh) else None,
        "ML П2": float(oa) if isinstance(oa, (int, float)) and pd.notna(oa) else None,
        "Край п.п.": fmt_pp(best),
        "Рекомендация": rec_text,
        "Голы в большинстве": pp_text,
        "Коэффициент": float(pp_odds) if isinstance(pp_odds, (int, float)) and pd.notna(pp_odds) else None,
        DBL_COL: dbl_cell,
    })

  if snapshots:
    save_journal(snapshots)

  disp = pd.DataFrame(disp_rows, columns=COLS)
  edited = st.data_editor(
      disp, num_rows="fixed", hide_index=True, use_container_width=True, height=560,
      key=f"board_{thr:.1f}_{len(view)}",
      disabled=[c for c in COLS if c not in EDITABLE],
      column_config={
          "ML П1": st.column_config.NumberColumn("ML П1", format="%.2f", step=0.05,
                                                 min_value=1.0, max_value=99.0),
          "ML П2": st.column_config.NumberColumn("ML П2", format="%.2f", step=0.05,
                                                 min_value=1.0, max_value=99.0),
          "Голы в большинстве": st.column_config.TextColumn(
              "Голы в большинстве",
              help=f"Фаворит модели и его вероятность. Ставим только при уверенности ≥ {PP_PROB_MIN:.0%}"),
          "Коэффициент": st.column_config.NumberColumn(
              "Коэффициент", format="%.2f", step=0.05, min_value=1.0, max_value=99.0,
              help="Коэффициент БК на сторону из колонки «Голы в большинстве»"),
          DBL_COL: st.column_config.TextColumn(
              DBL_COL, width="small",
              help="«пропуск» — матч не проходит фильтры. Пусто — впиши кэф БК на «Дубль — нет»; "
                   "фильтр зафиксируется в момент ввода, результат посчитается автоматически."),
      })

  changed = False
  for i in range(len(view)):
    upd = {}
    for col, field in (("ML П1", "ml_home"), ("ML П2", "ml_away")):
      old, new = disp[col].iloc[i], edited[col].iloc[i]
      old_v = None if pd.isna(old) else float(old)
      new_v = None if pd.isna(new) else float(new)
      if old_v != new_v:
        upd[field] = new_v if (new_v is not None and new_v > 1) else None
    old, new = disp["Коэффициент"].iloc[i], edited["Коэффициент"].iloc[i]
    old_v = None if pd.isna(old) else float(old)
    new_v = None if pd.isna(new) else float(new)
    if old_v != new_v and pp_sides[i]:
      field = "pp_home" if pp_sides[i] == "home" else "pp_away"
      if new_v is not None and new_v > 1:
        upd[field] = new_v
        upd["pp_side"] = pp_sides[i]
        upd["pp_prob"] = pp_probs[i]
      else:
        upd[field] = None
        upd["pp_side"] = None
        upd["pp_prob"] = None
    old_t, new_t = cell_text(disp[DBL_COL].iloc[i]), cell_text(edited[DBL_COL].iloc[i])
    if old_t.strip() != new_t.strip():
      if dbl_flag_list[i]:
        val = parse_odds_text(new_t)
        upd["dbl_odds"] = val
        upd["dbl_flags"] = ",".join(dbl_flag_list[i]) if val else None
      changed = True
    if upd:
      save_manual(gids[i], {**manual.get(gids[i], {}), **upd})
      changed = True
  if changed:
    st.toast("Сохранено — коэффициенты и фильтры зафиксированы")
    st.rerun()

  st.markdown('<div class="note">Край п.п. и фильтр относятся только к победам. '
              f'«Голы в большинстве» — фаворит модели; ставить стоит при уверенности ≥ {PP_PROB_MIN:.0%}. '
              f'«{DBL_COL}»: <b>пропуск</b> — фильтры не выполнены, пусто — впиши кэф БК. '
              'Введённые значения навсегда привязываются к стороне/фильтру на момент ввода: '
              'обновления модели и refresh не меняют и не удаляют такие ставки.</div>',
              unsafe_allow_html=True)

  with st.expander(f"🎯 {DBL_COL}: матчи, прошедшие фильтры ({len(dbl_watch)})", expanded=bool(dbl_watch)):
    if not dbl_watch:
      st.markdown('<div class="note">Среди ближайших матчей ни один не проходит фильтры '
                  f'(обе атаки ≤ {DBL_MAX_GF} или ожидаемый тотал ≤ {DBL_MAX_TOTAL}).</div>',
                  unsafe_allow_html=True)
    else:
      body = ""
      for w in dbl_watch:
        need = w["need"]
        odds = w["odds"]
        if isinstance(odds, (int, float)) and pd.notna(odds) and need:
          mark = "✅" if odds > need else "⚠️"
          got = f"{mark} {odds:.2f}"
        elif isinstance(odds, (int, float)) and pd.notna(odds):
          got = f"{odds:.2f}"
        else:
          got = "—"
        body += (f'<tr><td>{esc(w["Матч"])}</td><td class="num">{esc(w["Старт"])}</td>'
                 f'<td class="num">{w["ожид. тотал"]:.2f}</td>'
                 f'<td class="num">{w["макс. атака"]:.2f}</td>'
                 f'<td class="f">{esc(",".join(w["flags"]))}</td>'
                 f'<td class="need">{need:.2f}</td><td class="num">{got}</td></tr>')
      st.markdown('<div class="dbl"><table><thead><tr>'
                  '<th>Матч</th><th>Старт</th><th>ожид. тотал</th><th>макс. атака</th>'
                  '<th>фильтры</th><th>кэф не ниже</th><th>твой кэф</th>'
                  f'</tr></thead><tbody>{body}</tbody></table></div>', unsafe_allow_html=True)
      st.markdown('<div class="note">E — обе атаки ≤ 2.5 гола за 10 матчей · C — ожидаемый тотал ≤ 5.0 · '
                  'I — C и в матче есть ТМ-команда. «кэф не ниже» — безубыточный коэффициент '
                  'по фактическим данным сезона; ✅ если твой кэф выше него.</div>',
                  unsafe_allow_html=True)
      fstats = " · ".join(f"{k}: {dstats[k]['p']:.1%} при {dstats[k]['n']} матчах → кэф {dstats[k]['be']:.2f}"
                          for k in ("E", "C", "I") if k in dstats)
      st.markdown(f'<div class="note">{esc(fstats)}</div>', unsafe_allow_html=True)

with tab_stats:
  market = st.radio("Рынок", ["Победы", "Голы в большинстве", "Дубли"],
                    horizontal=True, key="stats_market")

  if market == "Победы":
    st.markdown(
        f'<div class="note">Фиксированные правила: ставка {STAKE:.0f} ₽, край &gt; {EDGE_MIN:.1f} п.п., '
        f'вероятность стороны ≥ {PROB_MIN:.0f}%. Учитываются сыгранные матчи с доматчевой линией '
        f'(из журнала прогнозов или сохранённой линии). Метки архива сюда не попадают.</div>',
        unsafe_allow_html=True)
    bets = settled_bets(games, odds, EDGE_MIN, PROB_MIN) if not games.empty else []
    cols, score_head, export_name = BET_COLS, "Счёт", "khl_bets.csv"
  elif market == "Голы в большинстве":
    st.markdown(
        f'<div class="note">Голы в большинстве: ставка {STAKE:.0f} ₽. Показываются все завершённые '
        f'матчи с введённым коэффициентом; сторона и вероятность берутся из фиксации при вводе '
        f'и не пересчитываются. Порог {PP_PROB_MIN:.0%} — рекомендация на доске, а не фильтр истории. '
        f'Счёт по большинству: статистика команд → карточка API → 0:0. '
        f'<b>Ничья по голам в большинстве = проигрыш.</b></div>',
        unsafe_allow_html=True)
    st.markdown(
        f'<div class="note">Безубыточный коэффициент по исследованию сезона: '
        f'<b>{PP_BE_LOSS:.2f}</b> при «ничья = проигрыш» и <b>{PP_BE_REFUND:.2f}</b> при «ничья = возврат».</div>',
        unsafe_allow_html=True)
    bets = settled_pp_bets(games) if not games.empty else []
    cols, score_head, export_name = PP_COLS, "Счёт (PP)", "khl_bets_pp.csv"
  else:
    ds = dbl_filter_stats()
    base_d = dbl_dataset()
    base_p = float((~base_d.double).mean()) if not base_d.empty else 0.668
    st.markdown(
        f'<div class="note">Дубли: ставка {STAKE:.0f} ₽ на <b>«Дубль — нет»</b> — ни один игрок '
        f'не забивает 2+ шайбы (буллиты не считаются). Показываются все завершённые матчи '
        f'с введённым кэфом; фильтр фиксируется в момент ввода и не пересчитывается. '
        f'Результат считается автоматически по авторам голов и только когда известны все голы матча.</div>',
        unsafe_allow_html=True)
    st.markdown(
        f'<div class="note">База сезона: без дубля {base_p:.1%} → безубыточный кэф {1 / base_p:.2f}. '
        + " · ".join(f"{k} ({DBL_LABEL[k]}): {ds[k]['p']:.1%}, n={ds[k]['n']}, кэф {ds[k]['be']:.2f}"
                     for k in ("E", "C", "I") if k in ds)
        + '</div>', unsafe_allow_html=True)
    bets = settled_double_bets(games) if not games.empty else []
    cols, score_head, export_name = DBL_COLS, "Макс. голов игроком", "khl_bets_doubles.csv"

  bets.sort(key=lambda b: b["date"], reverse=True)
  money = [b for b in bets if b.get("profit") is not None]
  n, nm = len(bets), len(money)
  profit = sum(b["profit"] for b in money)
  roi = profit / (STAKE * nm) if nm else 0.0
  wr = sum(b["win"] for b in bets) / n if n else 0.0
  avg_odds = sum(b["odds"] for b in money) / nm if nm else 0.0
  k1, k2, k3, k4 = st.columns(4)
  k1.markdown(f'<div class="kpi {"green" if profit >= 0 else "red"}"><div class="v">{profit:+.2f} ₽</div>'
              f'<div class="l">прибыль</div></div>', unsafe_allow_html=True)
  k2.markdown(f'<div class="kpi {"green" if roi >= 0 else "red"}"><div class="v">{roi:+.1%}</div>'
              f'<div class="l">ROI</div></div>', unsafe_allow_html=True)
  k3.markdown(f'<div class="kpi cyan"><div class="v">{wr:.1%}</div>'
              f'<div class="l">винрейт</div></div>', unsafe_allow_html=True)
  k4.markdown(f'<div class="kpi amber"><div class="v">{avg_odds:.2f}</div>'
              f'<div class="l">средний коэффициент</div></div>', unsafe_allow_html=True)
  st.markdown(f'<div class="note">Ставок в расчёте: {n}'
              + (f' · без данных об авторах: {n - nm}' if n - nm else '') + '</div>',
              unsafe_allow_html=True)

  if n:
    if money:
      cum, running = [], 0.0
      for b in sorted(money, key=lambda x: x["date"]):
        running += b["profit"]
        cum.append({"Дата": b["date"], "Накопленная прибыль": running})
      st.line_chart(pd.DataFrame(cum).set_index("Дата"), height=220,
                    color=["#22c55e" if profit >= 0 else "#ef4444"])
    if market == "Дубли":
      records = [{
          "Дата": b["date"].strftime("%d.%m.%Y"),
          "Матч": b["match"],
          score_head: b["max_goals"] if b["max_goals"] is not None else float("nan"),
          "Кэф": b["odds"], "Фильтр": b["flags"],
          "Результат ставки": b["profit"] if b["profit"] is not None else float("nan"),
          "Итог": ("— нет данных" if b["profit"] is None
                   else ("✅ без дубля" if b["win"] else "❌ дубль")),
      } for b in bets]
    else:
      records = [{
          "Дата": b["date"].strftime("%d.%m.%Y"),
          "Матч": b["match"], score_head: b["score"], "Рекомендация": b["rec"],
          "Край п.п.": fmt_pp(b["edge"]),
          "Результат ставки": b["profit"] if b["profit"] is not None else float("nan"),
          "Итог": "✅ выигрыш" if b["win"] else "❌ проигрыш",
      } for b in bets]
    bdf = pd.DataFrame(records, columns=cols)


    def bet_style(row):
      out = []
      for col in cols:
        if col == "Результат ставки":
          val = row[col]
          if pd.isna(val):
            out.append("color:#8fa8bd")
          else:
            out.append("color:#bbf7d0; font-weight:700" if val >= 0
                       else "color:#fecaca; font-weight:700")
        elif col == "Итог":
          if "выигрыш" in row[col] or "без дубля" in row[col]:
            out.append("color:#bbf7d0; font-weight:700")
          elif "нет данных" in row[col]:
            out.append("color:#8fa8bd")
          else:
            out.append("color:#fecaca; font-weight:700")
        elif col == "Макс. голов игроком":
          val = row[col]
          out.append("color:#fecaca; font-weight:800" if pd.notna(val) and val >= 2
                     else ("color:#bbf7d0; font-weight:700" if pd.notna(val) else "color:#8fa8bd"))
        elif col == "Фильтр":
          out.append("color:#a3e635; font-weight:700")
        else:
          out.append("")
      return out


    fmt_map = {"Результат ставки": lambda x: "—" if pd.isna(x) else f"{x:+.2f}"}
    if market == "Дубли":
      fmt_map["Макс. голов игроком"] = lambda x: "—" if pd.isna(x) else f"{int(x)}"
      fmt_map["Кэф"] = lambda x: f"{x:.2f}"
    sty = bdf.style.format(fmt_map).apply(bet_style, axis=1)
    st.dataframe(sty, use_container_width=True, hide_index=True, height=420)
    st.download_button("⬇ Экспорт ставок CSV", bdf.to_csv(index=False).encode("utf-8-sig"),
                       export_name, "text/csv")
  else:
    if market == "Победы":
      st.info("Пока нет рассчитанных ставок. Результаты появятся после финиша матчей, по которым "
              "заранее зафиксированы прогноз и линия (край > 4.5 п.п., вероятность ≥ 45%).")
    elif market == "Голы в большинстве":
      st.info("Пока нет завершённых матчей с введённым коэффициентом по голам в большинстве. "
              "Впиши кэф в колонку «Коэффициент» на value-доске до старта — сторона и вероятность "
              "зафиксируются, и после финиша матч появится здесь.")
    else:
      st.info(f"Пока нет завершённых матчей с введённым кэфом «{DBL_COL}». "
              "На value-доске в этой колонке пусто у матчей, прошедших фильтры — "
              "впиши туда коэффициент БК до старта. После финиша результат "
              "посчитается сам по авторам голов.")

with tab_live:
  st.caption("Интерактивный 2D-трекер: табло с PP и счётом по периодам, площадка, таймеры удалений "
             "и контроль шайбы по статистике API. Хозяева — зелёный, гости — красный. Обновление ~10 с.")


  def live_body():
    live_result = poll_live()
    ms = live_result.get("matches", [])
    if not ms:
      err = live_result.get("error")
      if err:
        st.warning(f"Не удалось получить список live-матчей из API: {err}")
      else:
        st.info("Сейчас API не вернул матчи со статусом live. Проверьте обновление расписания и попробуйте обновить страницу.")
      return
    cols = st.columns(2)
    for i, m in enumerate(ms):
      with cols[i % 2]:
        components.html(tracker_html(m["tracker"]), height=490)
        st.markdown(goals_html(m), unsafe_allow_html=True)


  (st.fragment(run_every=10)(live_body) if hasattr(st, "fragment") else live_body)()

with tab_match:
  if games.empty:
    st.info("Нет данных о матчах. Запусти scripts/refresh.py")
  else:
    finished = games[games["state"] == "finished"].copy()
    finished["d"] = finished["start_at_utc"].dt.date
    teams = sorted(set(finished["home_team"]) | set(finished["away_team"]))
    dates = sorted(finished["d"].unique(), reverse=True)
    auto_marks = {}
    for b in settled_bets(games, odds, ARCHIVE_EDGE, 0.0):
      auto_marks[b["gid"]] = "✅" if b["win"] else "❌"

    ctl = st.columns([1.8, 1.6, 1.4, 1.4])
    m_team = ctl[0].selectbox("Команда", ["Все команды"] + teams, key="m_team")
    m_date = ctl[1].selectbox("Дата", ["Все даты"] + [d.strftime("%d.%m.%Y") for d in dates], key="m_date")
    m_order = ctl[2].selectbox("Порядок", ["Сначала новые", "Сначала старые"], key="m_order")
    m_limit = ctl[3].slider("Матчей в списке", 10, 200, 40, 10, key="m_limit")

    filt = finished
    if m_team != "Все команды":
      filt = filt[(filt["home_team"] == m_team) | (filt["away_team"] == m_team)]
    if m_date != "Все даты":
      filt = filt[filt["d"] == datetime.strptime(m_date, "%d.%m.%Y").date()]
    filt = filt.sort_values("start_at_utc", ascending=m_order == "Сначала старые")
    st.caption(f"Найдено матчей: {len(filt)} · показываем первые {min(m_limit, len(filt))} · "
               f"клик по строке открывает матч")
    preview = filt.head(m_limit).reset_index(drop=True)
    if preview.empty:
      st.info("Под фильтры ничего не попало.")
    else:
      list_df = pd.DataFrame({
          "Дата": preview["start_at_utc"].dt.strftime("%d.%m.%Y %H:%M"),
          "Хозяева": preview["home_team"], "Гости": preview["away_team"],
          "Счёт": preview.apply(score_label, axis=1),
          "": [auto_marks.get(int(g), "") for g in preview["game_id"]],
      })
      msel = st.dataframe(list_df, use_container_width=True, hide_index=True, height=300,
                          on_select="rerun", selection_mode="single-row", key="m_table")
      st.markdown('<div class="note">Колонка без подписи: ✅ — матч закончился победой по рекомендации '
                  'при крае 0.0, ❌ — иначе; пусто — прогноза/линии не было. '
                  'В статистику ставок эти метки не попадают.</div>', unsafe_allow_html=True)

      mrows = getattr(getattr(msel, "selection", None), "rows", []) or []
      if not mrows or mrows[0] >= len(preview):
        st.markdown('<div class="note">Нажмите на строку матча в таблице выше — '
                      'ниже откроются обзор, хайлайты и текстовая трансляция.</div>',
                      unsafe_allow_html=True)
      else:
        row = preview.iloc[mrows[0]]
        gid = int(row["game_id"])
        ev = {}
        rp = RAW / f"event_{gid}.json"
        if rp.exists():
          ev = json.loads(rp.read_text(encoding="utf-8"))
          ev = ev.get("event", ev)
        src = fresh_event(gid) or ev

        h1, h2, h3, h4 = st.columns([2, 1, 1, 1])
        h1.subheader(f"{row['home_team']} — {row['away_team']}")
        h2.metric("Счёт", score_label(row))
        h3.metric("Дата", row["start_at_utc"].strftime("%d.%m.%Y"))
        facts = double_facts(gid, row["score_h"], row["score_a"], row.get("went_so"))
        mx = facts["max_goals"]
        h4.metric("Дубль", "есть" if mx is not None and mx >= 2 else ("нет" if mx is not None else "—"))
        if not facts["complete"]:
          st.markdown(f'<div class="note">Авторы голов распознаны не полностью: '
                      f'{facts["found"]} из {facts["expected"]} — результат по дублю не рассчитывается.</div>',
                      unsafe_allow_html=True)

        st.markdown("#### 🎬 Видео матча")
        vcols = st.columns(2)
        for i, (title, key) in enumerate((("Обзор матча", "condensed_game"), ("Хайлайты", "highlight"))):
          obj = src.get(key) or ev.get(key) or {}
          url = video_url(obj)
          with vcols[i]:
            st.markdown(f'<div class="vcard"><b>{title}</b><div class="note">{esc(obj.get("name") or "")}</div></div>',
                        unsafe_allow_html=True)
            vkey = f"vid_{gid}_{key}"
            on = st.session_state.setdefault(vkey, False)
            if st.button("✕ Скрыть плеер" if on else "▶ Смотреть здесь", key=f"vbtn_{gid}_{key}"):
              st.session_state[vkey] = not on
              st.rerun()
            if st.session_state[vkey]:
              embed_video(obj)
            if url:
              st.markdown(f'<a class="vlink" href="{esc(url)}" target="_blank">↗ Оригинал видео</a>',
                          unsafe_allow_html=True)
            else:
              st.markdown('<div class="note">Видео недоступно.</div>', unsafe_allow_html=True)

        st.markdown("#### 📜 Текстовая трансляция")
        feed = pbp[pbp["game_id"] == gid].sort_values("index") if not pbp.empty else pd.DataFrame()
        if feed.empty and live_items(ev, "text_events"):
          feed = pd.DataFrame(live_items(ev, "text_events"))
          feed["index"] = range(1, len(feed) + 1)
        if feed.empty:
          st.info("Лента пуста для этого матча.")
        else:
          goal_clips = [((g.get("quote") or {}), f"Гол {g.get('score', '')} · {(g.get('author') or {}).get('name', '')}")
                        for g in (live_items(src, "goals") or live_items(ev, "goals"))]
          pen_clips = [((p.get("quote") or {}), f"Удаление · {(p.get('violator') or {}).get('name', '')}")
                       for p in (live_items(src, "violations") or live_items(ev, "violations"))]
          gi = pi = 0
          clips = []
          rows_feed = []
          for _, e in feed.iterrows():
            t = str(e.get("type") or "").lower()
            txt = str(e.get("text") or "").lower()
            if t in ("goal", "гол") or txt.startswith("гол") or "забивает" in txt:
              k = "goal"
            elif t in ("stat", "stats", "statistics") or txt.startswith("статистик"):
              k = "stat"
            elif t in ("penalty", "violation") or "удален" in txt or "штраф" in txt:
              k = "pen"
            elif t == "period" or ("период" in txt and any(w in txt for w in ("начал", "оконч", "заверш"))):
              k = "period"
            else:
              k = "other"
            clip_url, clip_obj, clip_label = "", None, ""
            if k == "goal" and gi < len(goal_clips):
              clip_obj, clip_label = goal_clips[gi]
              gi += 1
            elif k == "pen" and pi < len(pen_clips):
              clip_obj, clip_label = pen_clips[pi]
              pi += 1
            if clip_obj is not None:
              clip_url = video_url(clip_obj)
              if clip_url:
                clips.append((clip_label, clip_obj, clip_url))
            tl = e.get("time_s")
            tl = str(tl) if isinstance(tl, str) and tl else fmt_sec(e.get("seconds"))
            if k == "stat":
              tl = "—"
            rows_feed.append({"kind": k, "time": tl or "—", "score": e.get("score") or "",
                              "text": e.get("text") or "", "clip": clip_url})
          icon = {"goal": "🥅", "pen": "🟥", "period": "⏱", "stat": "📊", "other": "•"}
          body = ""
          for r in rows_feed:
            clip_cell = (f'<a class="vlink" href="{esc(r["clip"])}" target="_blank">▶ клип</a>'
                         if r["clip"] else "—")
            body += (f'<tr class="k-{r["kind"]}"><td class="t">{esc(r["time"])}</td>'
                     f'<td class="k">{icon[r["kind"]]}</td><td class="sc">{esc(r["score"])}</td>'
                     f'<td>{esc(r["text"])}</td><td>{clip_cell}</td></tr>')
          st.markdown(
              '<div class="feedwrap"><table class="feed"><thead><tr>'
              '<th>Время</th><th>Событие</th><th>Счёт</th><th>Описание</th><th>Видео</th>'
              f'</tr></thead><tbody>{body}</tbody></table></div>', unsafe_allow_html=True)
          st.caption(f"Событий: {len(rows_feed)} · 🥅 голы · 🟥 удаления · 📊 статистика · ⏱ границы периодов. "
                     f"Клипы голов и удалений — в колонке «Видео».")
          if clips:
            with st.expander("▶ Плеер клипа (гол / удаление)"):
              labels = [c[0] for c in clips]
              cp = st.selectbox("Клип", labels, index=None, placeholder="Выберите клип…", key=f"clip_{gid}")
              if cp:
                obj, url = next((c[1], c[2]) for c in clips if c[0] == cp)
                embed_video(obj)
                st.markdown(f'<a class="vlink" href="{esc(url)}" target="_blank">↗ Оригинал клипа</a>',
                            unsafe_allow_html=True)