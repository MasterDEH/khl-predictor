# app.py — витрина KHL Predictor: value-доска, статистика ставок, live, архив матчей
# запуск локально: streamlit run app.py ; деплой: Streamlit Community Cloud (см. README.md)
import html as html_lib
import json
import re
import sys
import time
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
from store import load_manual, save_manual, load_marks, save_mark  # noqa: E402

PRED = ROOT / "data" / "features" / "next_predictions.csv"
FEAT = ROOT / "data" / "features" / "matches.csv"
GAMES = ROOT / "data" / "processed" / "games.csv"
PBP = ROOT / "data" / "processed" / "play_by_play.csv"
ODDS = ROOT / "data" / "processed" / "prematch_odds.csv"
RAW = ROOT / "data" / "raw"
LIVE = ROOT / "data" / "live.json"
MODELS = ROOT / "models"
BASE_API = "https://khl.api.webcaster.pro/api/khl_mobile"
UA = {"User-Agent": "KHL/4.11.2 (iPhone; iOS 16.3; Scale/2.00)", "Accept": "application/json"}

COLS = ["Дата", "Хозяева", "Гости", "П1 %", "П2 %", "ML П1", "ML П2", "Край п.п.", "Рекомендация"]
EDITABLE = ("ML П1", "ML П2")
BET_COLS = ["Дата", "Матч", "Счёт", "Рекомендация", "Край п.п.", "Результат ставки", "Итог"]

STAKE = 10.0
EDGE_MIN = 4.5
PROB_MIN = 45.0
ARCHIVE_EDGE = 0.0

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
.badge.go{background:rgba(34,197,94,.16); color:#bbf7d0; border:1px solid rgba(34,197,94,.55)}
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
.sb{background:linear-gradient(180deg,#ffffff,#eaf1fa); border:1px solid #c9d8ea; border-radius:12px;
  padding:10px 12px 8px; margin-bottom:10px; box-shadow:0 12px 28px rgba(0,0,0,.40);
  animation:rise .4s ease both; position:relative; overflow:hidden}
.sb::before,.sb::after{content:""; position:absolute; top:34px; bottom:34px; width:6px; background:#0b57d0}
.sb::before{left:0} .sb::after{right:0}
.sb .per{text-align:center; color:#0b1e30; font-weight:800; font-size:.82rem; letter-spacing:.08em;
  text-transform:uppercase; padding-bottom:6px; border-bottom:3px solid #d7e3f0; margin-bottom:8px}
.sb .row{display:flex; align-items:center; justify-content:space-between; gap:8px}
.sb .team{flex:1; display:flex; flex-direction:column; align-items:center; gap:4px; min-width:0}
.sb .logo{width:56px; height:56px; border-radius:10px; background:#fff; border:3px solid #0b57d0;
  display:flex; align-items:center; justify-content:center; overflow:hidden; position:relative; flex:none}
.sb .logo img{width:100%; height:100%; object-fit:contain; position:relative; z-index:1; background:#fff}
.sb .mono{position:absolute; inset:0; display:flex; align-items:center; justify-content:center;
  font-weight:900; color:#0b57d0; font-size:1.05rem; letter-spacing:.02em}
.sb .tname{font-size:.72rem; color:#33506b; font-weight:700; text-align:center; line-height:1.15}
.sb .score{font-size:2.1rem; font-weight:900; color:#0b1e30; letter-spacing:.06em; white-space:nowrap}
.sb .ps{text-align:center; color:#7d94ab; font-size:.78rem; margin-top:6px; border-top:3px solid #d7e3f0;
  padding-top:5px; letter-spacing:.16em; font-weight:700}
.gl{border:1px solid var(--line); border-radius:12px; background:rgba(11,30,48,.65);
  padding:6px 10px; margin-bottom:16px}
.gl .r{display:flex; align-items:baseline; gap:8px; padding:5px 2px; font-size:.85rem;
  border-top:1px solid rgba(29,58,82,.5)}
.gl .r:first-child{border-top:0}
.gl .gm{color:var(--cyan); font-family:ui-monospace,SFMono-Regular,Menlo,monospace; min-width:34px; font-weight:700}
.gl .gn{color:var(--text); font-weight:600}
.gl .gt{color:var(--muted); font-size:.78rem}
.gl .gs{margin-left:auto; color:var(--text); font-weight:800}
.gl .empty{color:var(--muted); font-size:.83rem; padding:6px 2px}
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


def fmt_odds(x):
  return f"{x:.2f}" if isinstance(x, (int, float)) and pd.notna(x) and x > 1 else "—"


def fmt_pp(x):
  return f"{x:+.1f}" if isinstance(x, (int, float)) and pd.notna(x) else "—"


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


def parse_clock(ts):
  if isinstance(ts, str) and ":" in ts:
    mm, ss = ts.split(":")[:2]
    try:
      return int(mm) * 60 + int(ss)
    except ValueError:
      return None
  return None


def clock_sec(obj):
  for k in ("time_s", "time", "game_time", "clock"):
    s = parse_clock(obj.get(k))
    if s is not None:
      return s
  for k in ("seconds", "sec", "second"):
    v = obj.get(k)
    if isinstance(v, (int, float)):
      return int(v)
  for k in ("minute", "min"):
    v = obj.get(k)
    if isinstance(v, (int, float)):
      return int(v) * 60
  return None


def goal_seconds(g):
  return clock_sec(g)


def period_label(ev):
  label = None
  p = ev.get("period")
  if isinstance(p, (int, float)):
    p = int(p)
    if p in (1, 2, 3):
      label = f"{p}-й период"
    elif p == 4:
      label = "овертайм"
    elif p == 5:
      label = "буллиты"
    elif p in (10, 20, 30):
      label = "перерыв"
  if label is None:
    for e in (ev.get("text_events") or []):
      t = str(e.get("text") or "").lower()
      if "окончание игры" in t or "конец игры" in t or "матч заверш" in t:
        label = "матч завершён"
      elif "начало" in t and ("овертайм" in t or "доп. время" in t):
        label = "овертайм"
      elif "начало" in t and "буллит" in t:
        label = "буллиты"
      elif "начало" in t and "период" in t:
        digits = "".join(ch for ch in t if ch.isdigit())
        label = f"{digits}-й период" if digits else "период"
      elif "окончание" in t and "период" in t:
        label = "перерыв"
      elif "начало игры" in t and label is None:
        label = "скоро начало"
  label = label or "—"
  if "период" in label or label in ("овертайм", "буллиты"):
    sec = clock_sec(ev)
    if sec is not None:
      label += f", {sec // 60 + 1}'"
  return label


def build_goals(ev, home, away):
  tmap = {}
  for e in (ev.get("text_events") or []):
    txt = str(e.get("text") or "")
    is_goal = (str(e.get("type") or "").lower() in ("goal", "гол")
               or txt.lower().startswith("гол") or "забивает" in txt.lower())
    if not is_goal:
      continue
    sc = str(e.get("score") or "")
    if not sc:
      m = re.search(r"(\d+:\d+)", txt)
      sc = m.group(1) if m else ""
    if sc:
      tmap.setdefault(sc, e.get("time_s") or e.get("seconds"))
  parsed = []
  for g in (ev.get("goals") or []):
    sc = str(g.get("score") or "")
    if ":" not in sc:
      continue
    try:
      h, a = (int(x) for x in sc.split(":")[:2])
    except ValueError:
      continue
    parsed.append((h + a, h, a, g, sc))
  parsed.sort(key=lambda t: (t[0], t[1]))
  goals, per, prev = [], {}, (0, 0)
  for total, h, a, g, sc in parsed:
    team = home if h > prev[0] else (away if a > prev[1] else "?")
    sec = goal_seconds(g)
    if sec is None:
      tv = tmap.get(sc)
      sec = parse_clock(tv) if isinstance(tv, str) else (int(tv) if isinstance(tv, (int, float)) else None)
    minute = sec // 60 + (1 if sec % 60 > 0 else 0) if sec is not None else None
    goals.append({"min": minute, "name": (g.get("author") or {}).get("name") or "?",
                  "team": team, "score": sc})
    if sec is not None and sec < 3600:
      p = sec // 1200 + 1
      d = per.setdefault(p, [0, 0])
      d[0] += h - prev[0]
      d[1] += a - prev[1]
    prev = (h, a)
  cur = ev.get("period")
  cur = int(cur) if isinstance(cur, (int, float)) and 1 <= int(cur) <= 3 else (max(per) if per else 1)
  ps = [f"{per.get(p, [0, 0])[0]}:{per.get(p, [0, 0])[1]}" for p in range(1, cur + 1)]
  return goals, ps


def scoreboard_html(m):
  ps = m.get("period_scores") or []
  ps_html = f'<div class="ps">{" &nbsp; ".join(esc(x) for x in ps)}</div>' if ps else ""

  def side(name, logo):
    img = f'<img src="{esc(logo)}" onerror="this.style.display=\'none\'" alt="">' if logo else ""
    return (f'<div class="team"><div class="logo"><span class="mono">{esc(monogram(name))}</span>{img}</div>'
            f'<div class="tname">{esc(name)}</div></div>')

  score = str(m.get("score") or "—").replace(":", " — ")
  return (f'<div class="sb"><div class="per">{esc(m.get("period_label") or "—")}</div>'
          f'<div class="row">{side(m["home"], m.get("home_logo"))}'
          f'<div class="score">{esc(score)}</div>'
          f'{side(m["away"], m.get("away_logo"))}</div>{ps_html}</div>')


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


def fetch_event(gid):
  try:
    d = requests.get(BASE_API + "/event_v2.json", params={"id": gid, "locale": "ru"},
                     headers=UA, timeout=15).json()
  except Exception:
    return None
  ev = d.get("event") if isinstance(d, dict) else None
  if not isinstance(ev, dict) and isinstance(d, dict) and "khl_id" in d:
    ev = d
  return ev if isinstance(ev, dict) else None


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
  # Догоняем завершённые матчи прямо из API, не дожидаясь ночного бота:
  # архив, статистика и доска обновляются в течение минуты после финальной сирены.
  now = datetime.now(timezone.utc)
  g = read_csv(GAMES, ["start_at_utc"])
  if g.empty:
    return {}
  g["start_at_utc"] = pd.to_datetime(g["start_at_utc"], utc=True)
  cand = g[(g["state"] != "finished") & (g["start_at_utc"] <= now) &
           (g["start_at_utc"] >= now - timedelta(hours=10))]
  out = {}
  for r in cand.itertuples(index=False):
    ev = fetch_event(int(r.game_id))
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
    per = ev.get("period") or 0
    out[int(r.game_id)] = {"state": "finished", "score_h": h, "score_a": a,
                           "went_ot": 1 if per >= 4 else 0, "went_so": 1 if per >= 5 else 0}
  return out


@st.cache_data(ttl=10, show_spinner=False)
def poll_live():
  now = datetime.now(timezone.utc)
  try:
    g = read_csv(GAMES, ["start_at_utc"])
    if g.empty:
      return {"matches": []}
    g["start_at_utc"] = pd.to_datetime(g["start_at_utc"], utc=True)
    win = g[(g["start_at_utc"] >= now - timedelta(hours=4)) &
            (g["start_at_utc"] <= now + timedelta(minutes=30))]
    matches = []
    for r in win.itertuples(index=False):
      ev = fetch_event(int(r.game_id))
      if not ev:
        continue
      state = str(ev.get("game_state_key") or ev.get("state") or "").lower()
      finished = "finished" in state
      live = ("in_progress" in state) or ("live" in state) or (ev.get("period") and not finished)
      if not live or finished:
        continue
      ta, tb = ev.get("team_a") or {}, ev.get("team_b") or {}
      home, away = ta.get("name", "?"), tb.get("name", "?")
      goals, ps = build_goals(ev, home, away)
      if not ps:
        raw_ps = ev.get("period_scores") or ev.get("scores_by_period") or []
        ps = [f"{x.get('home', x.get('a', 0))}:{x.get('away', x.get('b', 0))}"
              if isinstance(x, dict) else str(x) for x in raw_ps]
      matches.append({
          "home": home, "away": away,
          "home_logo": logo_url(ta), "away_logo": logo_url(tb),
          "score": ev.get("sscore") or ev.get("score") or "—",
          "period_label": period_label(ev),
          "period_scores": ps,
          "goals": goals,
      })
    return {"matches": matches}
  except Exception:
    return {"matches": []}


def _bet_from_row(gid, date, match, score, p_h, p_a, odds3, man, thr_edge, prob_min):
  v = row_value(p_h, p_a, None, odds3, man, K_OT, thr_edge / 100)
  if v["ml_source"] == "none":
    return None
  cands = []
  for side, e, p in (("home", v["edge_home"], p_h), ("away", v["edge_away"], p_a)):
    if e is None:
      continue
    e_pp = e * 100
    if e_pp > thr_edge and p * 100 >= prob_min:
      cands.append((side, e_pp, p))
  if not cands:
    return None
  side, edge, p = max(cands, key=lambda c: c[1])
  odds_val = v["ml_odds"][side]
  if not isinstance(odds_val, (int, float)) or odds_val <= 1:
    return None
  return v, side, edge, odds_val


@st.cache_data(ttl=300, show_spinner=False)
def archive_marks():
  marks = {}
  mp = MODELS / "home_win.joblib"
  feat = read_csv(FEAT, ["date"])
  gm = read_csv(GAMES)
  od = read_csv(ODDS)
  man = load_manual()
  if not gm.empty:
    upd = recent_finish_updates()
    for gid, u in upd.items():
      for k, val in u.items():
        if k in gm.columns:
          gm.loc[gm["game_id"] == gid, k] = val
  if not feat.empty and mp.exists() and not gm.empty:
    art = joblib.load(mp)
    dn = feat[feat["target_home_win"].notna()].copy()
    dn["p_h"] = art["model"].predict_proba(dn[art["cols"]].fillna(0))[:, 1]
    dn = dn.merge(gm[["game_id", "score_h", "score_a"]], on="game_id", how="left")
    if not od.empty:
      dn = dn.merge(od[["game_id", "home_win_odds", "draw_odds", "away_win_odds"]],
                    on="game_id", how="left")
    for c in ("home_win_odds", "draw_odds", "away_win_odds"):
      if c not in dn.columns:
        dn[c] = None
    for r in dn.itertuples(index=False):
      if pd.isna(r.score_h) or pd.isna(r.score_a):
        continue
      v = row_value(r.p_h, 1 - r.p_h, None,
                    (getattr(r, "home_win_odds", None), getattr(r, "draw_odds", None),
                     getattr(r, "away_win_odds", None)),
                    man.get(int(r.game_id), {}), K_OT, ARCHIVE_EDGE)
      rec = v["rec"]
      if not rec or v["ml_source"] == "none":
        continue
      home_won = r.score_h > r.score_a
      win = (rec == "home" and home_won) or (rec == "away" and not home_won)
      marks[int(r.game_id)] = "✅" if win else "❌"
  # свежие завершённые матчи, которых ещё нет в matches.csv: берём прогноз из next_predictions
  pr = read_csv(PRED, ["date"])
  if not pr.empty and not gm.empty and "prob_home_win" in pr.columns:
    pdn = pr.merge(gm[["game_id", "state", "score_h", "score_a"]], on="game_id", how="left")
    pdn = pdn[pdn["state"] == "finished"]
    if not od.empty:
      pdn = pdn.merge(od[["game_id", "home_win_odds", "draw_odds", "away_win_odds"]],
                      on="game_id", how="left")
    for c in ("home_win_odds", "draw_odds", "away_win_odds"):
      if c not in pdn.columns:
        pdn[c] = None
    for r in pdn.itertuples(index=False):
      gid = int(r.game_id)
      if gid in marks or pd.isna(r.score_h) or pd.isna(r.score_a):
        continue
      p_h = float(r.prob_home_win)
      v = row_value(p_h, 1 - p_h, None,
                    (getattr(r, "home_win_odds", None), getattr(r, "draw_odds", None),
                     getattr(r, "away_win_odds", None)),
                    man.get(gid, {}), K_OT, ARCHIVE_EDGE)
      rec = v["rec"]
      if not rec or v["ml_source"] == "none":
        continue
      home_won = r.score_h > r.score_a
      win = (rec == "home" and home_won) or (rec == "away" and not home_won)
      marks[gid] = "✅" if win else "❌"
  return marks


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
            'Ячейки ML П1 / ML П2 можно ввести вручную вместо прочерков.</span>'
            + (' <span class="badge warn">демо-данные: запусти scripts/refresh.py</span>' if demo else ''),
            unsafe_allow_html=True)

tab_board, tab_stats, tab_live, tab_match = st.tabs(
    ["📊 Value-доска", "🧾 Статистика", "🔴 Live", "🎬 Матч: лента и видео"])

with tab_board:
  st.slider("Мин. край, п.п.", 0.0, 15.0, step=0.5, key="min_edge")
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

  # стартовавшие матчи уходят с доски сразу по времени, не дожидаясь обновления статусов
  start_src = board["start_at_utc"] if "start_at_utc" in board.columns else pd.to_datetime(board["date"])
  starts = pd.to_datetime(start_src, utc=True)
  view = board[(board["state"] != "finished") & (starts > pd.Timestamp.now(tz="UTC"))]
  view = view.sort_values("date").reset_index(drop=True)

  disp_rows, gids = [], []
  date_src = view["start_at_utc"] if "start_at_utc" in view.columns else pd.to_datetime(view["date"])
  dates = pd.to_datetime(date_src).dt.strftime("%d.%m %H:%M").tolist()
  for i, r in enumerate(view.itertuples(index=False)):
    v = row_value(r.prob_home_win, r.prob_away_win, getattr(r, "prob_pp_home_win", None),
                  (getattr(r, "home_win_odds", None), getattr(r, "draw_odds", None),
                   getattr(r, "away_win_odds", None)),
                  manual.get(int(r.game_id), {}), K_OT, thr / 100)
    eh = v["edge_home"]
    ea = v["edge_away"]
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
    if not has_line:
      rec_text = "—"
    elif side is None:
      rec_text = "❌ Пропуск"
    else:
      rec_text = f"✅ {'П1' if side == 'home' else 'П2'} за {(oh if side == 'home' else oa):.2f}"
    best = max([x for x in (eh_pp, ea_pp) if x is not None], default=None)
    gids.append(int(r.game_id))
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
    })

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
      })

  changed = False
  for i in range(len(view)):
    upd = {}
    for col, field in (("ML П1", "ml_home"), ("ML П2", "ml_away")):
      old = disp[col].iloc[i]
      new = edited[col].iloc[i]
      old_v = None if pd.isna(old) else float(old)
      new_v = None if pd.isna(new) else float(new)
      if old_v != new_v:
        upd[field] = new_v if (new_v is not None and new_v > 1) else None
    if upd:
      save_manual(gids[i], {**manual.get(gids[i], {}), **upd})
      changed = True
  if changed:
    st.toast("Коэффициенты сохранены — край и рекомендация пересчитаны")
    st.rerun()

  st.markdown('<div class="note">Край п.п. — перевес нашей вероятности над линией по выгодной стороне. '
              'Ручные коэффициенты общие для всех пользователей (хранятся в репозитории) и имеют '
              'приоритет над линией с khl.ru; очисти ячейку, чтобы вернуться к загруженной линии. '
              'Матч пропадает с доски в момент старта.</div>', unsafe_allow_html=True)

with tab_stats:
  st.markdown(
      f'<div class="note">Фиксированные правила: ставка {STAKE:.0f} ₽, край &gt; {EDGE_MIN:.1f} п.п., '
      f'вероятность стороны ≥ {PROB_MIN:.0f}%. Учитываются только сыгранные матчи с сохранённой '
      f'доматчевой линией (или введённой вручную). Без демо и без фильтров. '
      f'Метки ✅/❌ из архива сюда не попадают.</div>',
      unsafe_allow_html=True)

  feat = read_csv(FEAT, ["date"])
  bets = []
  model_path = MODELS / "home_win.joblib"
  if not feat.empty and model_path.exists() and not games.empty:
    art = joblib.load(model_path)
    done = feat[feat["target_home_win"].notna()].copy()
    done["prob_home_win"] = art["model"].predict_proba(done[art["cols"]].fillna(0))[:, 1]
    done["prob_away_win"] = 1 - done["prob_home_win"]
    done = done.merge(games[["game_id", "state", "score_h", "score_a", "went_ot", "went_so", "start_at_utc"]],
                      on="game_id", how="left")
    done = done[done["state"] == "finished"]
    if not odds.empty:
      done = done.merge(odds[["game_id", "home_win_odds", "draw_odds", "away_win_odds"]],
                        on="game_id", how="left")
    for col in ("home_win_odds", "draw_odds", "away_win_odds"):
      if col not in done.columns:
        done[col] = None

    for r in done.itertuples(index=False):
      got = _bet_from_row(int(r.game_id), r.start_at_utc,
                          f"{r.home_team_name} — {r.away_team_name}", score_label(r),
                          r.prob_home_win, r.prob_away_win,
                          (getattr(r, "home_win_odds", None), getattr(r, "draw_odds", None),
                           getattr(r, "away_win_odds", None)),
                          manual.get(int(r.game_id), {}), EDGE_MIN, PROB_MIN)
      if not got:
        continue
      v, side, edge, odds_val = got
      win = (r.target_home_win == 1) if side == "home" else (r.target_home_win == 0)
      profit = STAKE * (odds_val - 1) if win else -STAKE
      bets.append({"date": r.start_at_utc, "gid": int(r.game_id),
                   "match": f"{r.home_team_name} — {r.away_team_name}",
                   "score": score_label(r), "side": side, "odds": odds_val, "edge": edge,
                   "rec": f"{'П1' if side == 'home' else 'П2'} за {odds_val:.2f}",
                   "win": bool(win), "profit": profit})

  # свежие завершённые матчи, ещё не попавшие в matches.csv: прогноз берём из next_predictions
  if not games.empty and "prob_home_win" in pred.columns:
    have = {b["gid"] for b in bets}
    pdn = pred.merge(games[["game_id", "state", "score_h", "score_a", "went_ot", "went_so", "start_at_utc"]],
                     on="game_id", how="left")
    pdn = pdn[pdn["state"] == "finished"]
    if not odds.empty:
      pdn = pdn.merge(odds[["game_id", "home_win_odds", "draw_odds", "away_win_odds"]],
                      on="game_id", how="left")
    for col in ("home_win_odds", "draw_odds", "away_win_odds"):
      if col not in pdn.columns:
        pdn[col] = None
    for r in pdn.itertuples(index=False):
      gid = int(r.game_id)
      if gid in have or pd.isna(r.score_h) or pd.isna(r.score_a):
        continue
      p_h = float(r.prob_home_win)
      got = _bet_from_row(gid, r.start_at_utc, f"{r.home_team_name} — {r.away_team_name}",
                          score_label(r), p_h, 1 - p_h,
                          (getattr(r, "home_win_odds", None), getattr(r, "draw_odds", None),
                           getattr(r, "away_win_odds", None)),
                          manual.get(gid, {}), EDGE_MIN, PROB_MIN)
      if not got:
        continue
      v, side, edge, odds_val = got
      home_won = r.score_h > r.score_a
      win = (side == "home" and home_won) or (side == "away" and not home_won)
      profit = STAKE * (odds_val - 1) if win else -STAKE
      bets.append({"date": r.start_at_utc, "gid": gid,
                   "match": f"{r.home_team_name} — {r.away_team_name}",
                   "score": score_label(r), "side": side, "odds": odds_val, "edge": edge,
                   "rec": f"{'П1' if side == 'home' else 'П2'} за {odds_val:.2f}",
                   "win": bool(win), "profit": profit})

  bets.sort(key=lambda b: b["date"], reverse=True)
  n = len(bets)
  profit = sum(b["profit"] for b in bets)
  roi = profit / (STAKE * n) if n else 0.0
  wr = sum(b["win"] for b in bets) / n if n else 0.0
  avg_odds = sum(b["odds"] for b in bets) / n if n else 0.0
  k1, k2, k3, k4 = st.columns(4)
  k1.markdown(f'<div class="kpi {"green" if profit >= 0 else "red"}"><div class="v">{profit:+.2f} ₽</div>'
              f'<div class="l">прибыль</div></div>', unsafe_allow_html=True)
  k2.markdown(f'<div class="kpi {"green" if roi >= 0 else "red"}"><div class="v">{roi:+.1%}</div>'
              f'<div class="l">ROI</div></div>', unsafe_allow_html=True)
  k3.markdown(f'<div class="kpi cyan"><div class="v">{wr:.1%}</div>'
              f'<div class="l">винрейт</div></div>', unsafe_allow_html=True)
  k4.markdown(f'<div class="kpi amber"><div class="v">{avg_odds:.2f}</div>'
              f'<div class="l">средний коэффициент</div></div>', unsafe_allow_html=True)
  st.markdown(f'<div class="note">Рассчитанных ставок: {n}</div>', unsafe_allow_html=True)

  if n:
    cum, running = [], 0.0
    for b in sorted(bets, key=lambda x: x["date"]):
      running += b["profit"]
      cum.append({"Дата": b["date"], "Накопленная прибыль": running})
    st.line_chart(pd.DataFrame(cum).set_index("Дата"), height=220,
                  color=["#22c55e" if profit >= 0 else "#ef4444"])
    bdf = pd.DataFrame([{
        "Дата": b["date"].strftime("%d.%m.%Y"),
        "Матч": b["match"], "Счёт": b["score"], "Рекомендация": b["rec"],
        "Край п.п.": fmt_pp(b["edge"]), "Результат ставки": b["profit"],
        "Итог": "✅ выигрыш" if b["win"] else "❌ проигрыш",
    } for b in bets], columns=BET_COLS)

    def bet_style(row):
      out = []
      for col in BET_COLS:
        if col == "Результат ставки":
          val = row[col]
          out.append("color:#bbf7d0; font-weight:700" if val >= 0 else "color:#fecaca; font-weight:700")
        elif col == "Итог":
          out.append("color:#bbf7d0" if "выигрыш" in row[col] else "color:#fecaca")
        else:
          out.append("")
      return out

    sty = (bdf.style.format({"Результат ставки": lambda x: f"{x:+.2f}"}).apply(bet_style, axis=1))
    st.dataframe(sty, use_container_width=True, hide_index=True, height=420)
    st.download_button("⬇ Экспорт ставок CSV", bdf.to_csv(index=False).encode("utf-8-sig"),
                       "khl_bets.csv", "text/csv")
  else:
    st.info("Пока нет рассчитанных ставок. Результаты появятся после финиша матчей, по которым "
            "заранее сохранена доматчевая линия и рекомендация прошла правила "
            "(край > 4.5 п.п., вероятность ≥ 45%).")

with tab_live:
  st.caption("Идущие матчи: табло, период с текущей минутой и авторы голов. Обновление каждые ~10 с.")

  def live_body():
    ms = poll_live().get("matches", [])
    if not ms:
      st.info("Сейчас нет идущих матчей.")
      return
    cols = st.columns(2)
    for i, m in enumerate(ms):
      with cols[i % 2]:
        st.markdown(scoreboard_html(m), unsafe_allow_html=True)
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
    marks = {**archive_marks(), **{g: v for g, v in load_marks().items() if v}}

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
          "": [marks.get(int(g), "") for g in preview["game_id"]],
      })
      msel = st.dataframe(list_df, use_container_width=True, hide_index=True, height=300,
                          on_select="rerun", selection_mode="single-row", key="m_table")
      st.markdown('<div class="note">Колонка без подписи: ✅ — матч закончился победой по рекомендации '
                  'при крае 0.0, ❌ — иначе; пусто — доматчевой линии не было (можно проставить вручную '
                  'ниже). В статистику ставок эти метки не попадают.</div>', unsafe_allow_html=True)

      with st.expander("✍️ Проставить метку вручную"):
        labels = [f"{preview.iloc[i]['start_at_utc']:%d.%m %H:%M} · "
                  f"{preview.iloc[i]['home_team']} — {preview.iloc[i]['away_team']}"
                  for i in range(len(preview))]
        pick = st.selectbox("Матч", labels, index=None, placeholder="Выберите матч…", key="mark_pick")
        choice = st.radio("Метка", ["Авто", "✅", "❌"], horizontal=True, key="mark_choice")
        if st.button("Сохранить метку", key="mark_save") and pick:
          gid = int(preview.iloc[labels.index(pick)]["game_id"])
          save_mark(gid, None if choice == "Авто" else choice)
          st.toast("Метка сохранена")
          st.rerun()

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
        h4.metric("Сезон", row["season"])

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
        if feed.empty and ev.get("text_events"):
          feed = pd.DataFrame(ev["text_events"])
          feed["index"] = range(1, len(feed) + 1)
        if feed.empty:
          st.info("Лента пуста для этого матча.")
        else:
          goal_clips = [((g.get("quote") or {}), f"Гол {g.get('score', '')} · {(g.get('author') or {}).get('name', '')}")
                        for g in (src.get("goals") or ev.get("goals") or [])]
          pen_clips = [((p.get("quote") or {}), f"Удаление · {(p.get('violator') or {}).get('name', '')}")
                       for p in (src.get("violations") or ev.get("violations") or [])]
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