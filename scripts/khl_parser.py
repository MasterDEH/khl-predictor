"""
KHL Predictor data collector — версия на документированном mobile API КХЛ.
База: https://khl.api.webcaster.pro/api/khl_mobile (без ключей и токенов).
Документация эндпоинтов и типов: https://github.com/shayypy/khl-api
Собирает:
календарь и результаты (games.csv)
голы с хозяевами/гостями и ситуацией EV/PP/SH/EN/SO (goals.csv)
удаления (penalties.csv)
командную статистику матча, в т.ч. голы в большинстве/меньшинстве (team_game_stats.csv)
индивидуальную статистику каждого игрока в матче (player_game_stats.csv)
суммы по игрокам за сезон/стадию (player_season_totals.csv)
текстовую трансляцию (play_by_play.csv)
Годы сезонов — год ОКОНЧАНИЯ: 2026 -> 2025/26, 2027 -> 2026/27.
Сырые JSON сохраняются в data/raw/, поэтому парсер можно адаптировать без потери данных.
API недокументирован официально и может меняться.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
BASE = "https://khl.api.webcaster.pro/api/khl_mobile"
REQUEST_DELAY = 1.15          # пауза между запросами, чтобы не нагружать сервер
SEASONS = [2026, 2027]        # годы окончания сезонов
STAGE_TYPES = ["regular", "playoff"]
GAME_TYPE_IDS = (2, 18, 24)   # 18 = трансляция матча в текущем API (проверено пробой)
MAX_PAGES = 200               # предохранитель для пагинации календаря

# Поля командной статистики из event.team_a / event.team_b
TEAM_STAT_FIELDS = (
  "shots", "gf", "ppg", "shg", "ppc", "vbr", "pim",
  "total_puck_control_time", "total_distance_travelled",
  "offensive_blue_line_crossings_count",
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("khl-parser")


def json_default(value: Any) -> Any:
  try:
    return str(value)
  except Exception:
    return repr(value)


def write_json(path: Path, data: Any) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")


def save_records(name: str, rows: list[dict]) -> None:
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  if not rows:
    log.warning("%s: нет строк, CSV не создан.", name)
    return
  path = OUT_DIR / f"{name}.csv"
  pd.json_normalize(rows, sep=".").to_csv(path, index=False, encoding="utf-8-sig")
  log.info("Сохранено %s строк: %s", len(rows), path)


def fmt_time(seconds: Any) -> str | None:
  # секунды от начала периода -> мм:сс
  if not isinstance(seconds, (int, float)):
    return None
  seconds = int(seconds)
  return f"{seconds // 60:02d}:{seconds % 60:02d}"


def iso_ms(ms: Any) -> str | None:
  if not isinstance(ms, (int, float)):
    return None
  return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


def parse_score(score: Any) -> tuple[int | None, int | None]:
  match = re.search(r"(\d+)\s*:\s*(\d+)", str(score or ""))
  if not match:
    return None, None
  return int(match.group(1)), int(match.group(2))


def side_of(team_id: Any, event: dict) -> str | None:
  if team_id is None:
    return None
  if team_id == (event.get("team_a") or {}).get("id"):
    return "home"
  if team_id == (event.get("team_b") or {}).get("id"):
    return "away"
  return None


def situation(goal: dict) -> str:
  # Ситуация гола. Точные значения status_abbr не документированы,
  # поэтому сначала проверяем аббревиатуру, потом русские ключевые слова.
  # Сырые status/status_abbr сохраняются в goals.csv для проверки.
  abbr = str(goal.get("status_abbr") or "").strip().lower()
  status = str(goal.get("status") or "").strip().lower()
  period = goal.get("period") or 0
  if period >= 5 or abbr in ("б", "so", "бул", "шб") or "буллит" in status:
    return "SO"
  if abbr in ("pp", "бол", "больш") or "большинств" in status:
    return "PP"
  if abbr in ("sh", "мен", "меньш") or "меньшинств" in status:
    return "SH"
  if abbr in ("en", "пв") or "пуст" in status:
    return "EN"
  if abbr == "ps" or "штрафной бросок" in status:
    return "PS"
  return "EV"


def player_key(team_id: Any, shirt_number: Any, name: Any) -> tuple:
  # В протоколе голов нет player_id — сопоставляем по команде и номеру свитера
  return (team_id, shirt_number if shirt_number is not None else name)


class KHLClient:
  def __init__(self):
    self.session = requests.Session()
    self.session.headers.update({
      "User-Agent": "KHL/4.11.2 (iPhone; iOS 16.3; Scale/2.00)",
      "Accept": "application/json",
      "Accept-Language": "ru",
    })
    self.last_request = 0.0

  def get(self, endpoint: str, params: dict | None = None, retries: int = 3) -> Any:
    params = dict(params or {})
    params.setdefault("locale", "ru")
    for attempt in range(1, retries + 1):
      elapsed = time.monotonic() - self.last_request
      if elapsed < REQUEST_DELAY:
        time.sleep(REQUEST_DELAY - elapsed)
      try:
        response = self.session.get(BASE + endpoint, params=params, timeout=45)
      finally:
        self.last_request = time.monotonic()
      if response.status_code in (429, 500, 502, 503, 504) and attempt < retries:
        pause = 5 * attempt
        log.warning("HTTP %s; пауза %s с, повтор (%d/%d)", response.status_code, pause, attempt, retries)
        time.sleep(pause)
        continue
      response.raise_for_status()
      try:
        result = response.json()
      except ValueError as exc:
        raise RuntimeError(f"Ответ не JSON для {endpoint}: {response.text[:300]}") from exc
      if isinstance(result, dict) and isinstance(result.get("error"), dict):
        raise RuntimeError(f"Ошибка API {endpoint}: {result['error']}")
      return result
    raise RuntimeError(f"Не удалось получить {endpoint} после {retries} попыток")


def find_stages(client: KHLClient, seasons: list[int], stage_types: list[str]) -> list[dict]:
  data = client.get("/data.json")
  write_json(RAW_DIR / "common_data.json", data)
  wanted = {f"{year - 1}/{year}" for year in seasons}
  stages = [
    stage for stage in data.get("stages_v2", [])
    if stage.get("season") in wanted and stage.get("type") in stage_types
  ]
  if not stages:
    available = sorted({str(s.get("season")) for s in data.get("stages_v2", [])})
    raise RuntimeError(f"Не найдены стадии для сезонов {sorted(wanted)}. Доступны: {available}")
  for stage in stages:
    log.info("Стадия: id=%s %s %s (%s)", stage["id"], stage["season"], stage["type"], stage.get("title"))
  return stages


def stage_team_ids(client: KHLClient, stage_id: int) -> set:
  # Клубы стадии: отсекаем All-Star и прочие не-клубные события
  payload = client.get("/teams_v2.json", {"stage_id": stage_id})
  write_json(RAW_DIR / f"teams_{stage_id}.json", payload)
  if isinstance(payload, dict):
    payload = payload.get("teams") or []
  ids = set()
  for item in payload if isinstance(payload, list) else []:
    if not isinstance(item, dict):
      continue
    team = item.get("team") or item
    if team.get("id") is not None:
      ids.add(team["id"])
  return ids


def load_schedule(client: KHLClient, stage: dict) -> list[dict]:
  club_ids = stage_team_ids(client, stage["id"])
  events: list[dict] = []
  seen: set = set()
  for page in range(1, MAX_PAGES + 1):
    payload = client.get("/events_v2.json", {
      "stage_id": stage["id"], "page": page, "order_direction": "asc",
    })
    if isinstance(payload, dict):
      payload = payload.get("events") or []
    if not isinstance(payload, list) or not payload:
      break
    new_count = 0
    for item in payload:
      if not isinstance(item, dict):
        continue
      event = item.get("event") or item  # обёртка {"event": ...} или плоский event
      if event.get("type_id") not in GAME_TYPE_IDS:
        continue
      if club_ids and (
        (event.get("team_a") or {}).get("id") not in club_ids
        or (event.get("team_b") or {}).get("id") not in club_ids
      ):
        continue  # All-Star и матчи вне клубов стадии
      event_id = event.get("id")
      if event_id is None or event_id in seen:
        continue
      seen.add(event_id)
      events.append(event)
      new_count += 1
    if new_count == 0:
      break
  write_json(RAW_DIR / f"schedule_{stage['id']}.json", events)
  return events


def game_row(event: dict, stage: dict, season: int) -> dict:
  scores = event.get("scores") or {}
  score_h, score_a = parse_score(event.get("score"))
  reg_h = reg_a = 0
  for key in ("first_period", "second_period", "third_period"):
    h, a = parse_score(scores.get(key))
    reg_h += h or 0
    reg_a += a or 0
  finished = event.get("game_state_key") == "finished"
  home_win = None
  if finished and score_h is not None and score_a is not None:
    home_win = int(score_h > score_a)
  return {
    "game_id": event.get("id"),
    "khl_id": event.get("khl_id"),
    "season": stage["season"],
    "season_end_year": season,
    "stage_id": stage["id"],
    "stage_type": stage["type"],
    "stage_name": stage.get("title"),
    "start_at_utc": iso_ms(event.get("start_at")),
    "state": event.get("game_state_key"),
    "home_team_id": (event.get("team_a") or {}).get("id"),
    "home_team": (event.get("team_a") or {}).get("name"),
    "away_team_id": (event.get("team_b") or {}).get("id"),
    "away_team": (event.get("team_b") or {}).get("name"),
    "score": event.get("score"),
    "score_h": score_h,
    "score_a": score_a,
    "reg_score_h": reg_h,
    "reg_score_a": reg_a,
    "period_1": scores.get("first_period"),
    "period_2": scores.get("second_period"),
    "period_3": scores.get("third_period"),
    "overtime": scores.get("overtime"),
    "shootout": scores.get("bullitt"),
    "went_ot": int(bool(scores.get("overtime"))),
    "went_so": int(bool(scores.get("bullitt"))),
    "home_win": home_win,
  }


def load_event(client: KHLClient, game_id: int, finished: bool, force: bool) -> dict:
  path = RAW_DIR / f"event_{game_id}.json"
  # Кэш: завершённые матчи не меняются — повторно не качаем
  if path.exists() and finished and not force:
    return json.loads(path.read_text(encoding="utf-8"))
  payload = client.get("/event_v2.json", {"id": game_id})
  event = payload.get("event") if isinstance(payload, dict) else None
  if not isinstance(event, dict) and isinstance(payload, dict) and "khl_id" in payload:
    event = payload  # API отдаёт event и без обёртки
  if not isinstance(event, dict):
    raise RuntimeError(f"event_v2.json?id={game_id}: нет поля event")
  write_json(path, event)
  return event


def extract_goals(event: dict, meta: dict) -> list[dict]:
  rows = []
  for index, goal in enumerate(event.get("goals") or [], start=1):
    author = goal.get("author") or {}
    assists = goal.get("assistants") or []
    sit = situation(goal)
    status_raw = str(goal.get("status") or "").lower()
    abbr_raw = str(goal.get("status_abbr") or "").lower()
    # EN — отдельный признак: гол в меньшинстве в пустые ворота = SH + EN
    is_en = int(sit == "EN" or "пуст" in status_raw or "пв" in abbr_raw.split())
    rows.append({
      **meta,
      "goal_index": index,
      "period": goal.get("period"),
      "time_seconds": goal.get("time"),
      "time_mmss": fmt_time(goal.get("time")),
      "score_after": goal.get("score"),
      "team_id": author.get("team_id"),
      "side": side_of(author.get("team_id"), event),
      "scorer": author.get("name"),
      "shirt_number": author.get("shirt_number"),
      "gps": author.get("gps"),
      "assist_1": assists[0].get("name") if len(assists) > 0 else None,
      "assist_2": assists[1].get("name") if len(assists) > 1 else None,
      "assists_count": len(assists),
      "status": goal.get("status"),
      "status_abbr": goal.get("status_abbr"),
      "situation": sit,
      "is_pp": int(sit == "PP"),
      "is_sh": int(sit == "SH"),
      "is_empty_net": is_en,
      "is_shootout": int(sit == "SO"),
    })
  return rows

def extract_odds(event: dict, meta: dict) -> list[dict]:
  # Коэффициенты Fonbet из поля bets (3-way: победа хозяев / ничья в осн. время / победа гостей)
  bets = event.get("bets") or {}
  if not isinstance(bets, dict) or not bets:
    return []
  row = {
    **meta,
    "home_win_odds": bets.get("team_a_win"),
    "draw_odds": bets.get("draw"),
    "away_win_odds": bets.get("team_b_win"),
    "bookmaker_url": bets.get("url"),
  }
  # подразумеваемые вероятности и маржа букмекера (для сравнения с моделью)
  probs = []
  for k in ("home_win_odds", "draw_odds", "away_win_odds"):
    o = row[k]
    probs.append(1.0 / o if isinstance(o, (int, float)) and o > 0 else None)
  row["impl_home"] = probs[0]
  row["impl_draw"] = probs[1]
  row["impl_away"] = probs[2]
  valid = [p for p in probs if p is not None]
  row["overround"] = round(sum(valid), 4) if len(valid) == 3 else None
  return [row]

def extract_penalties(event: dict, meta: dict) -> list[dict]:
  rows = []
  for index, violation in enumerate(event.get("violations") or [], start=1):
    violator = (violation.get("violator") or violation.get("player")
                or violation.get("author") or {})
    team_id = violator.get("team_id") or (violator.get("team") or {}).get("id")
    minutes = (violation.get("penalty_time") or violation.get("minutes")
               or violation.get("penalty_minutes"))
    rows.append({
      **meta,
      "penalty_index": index,
      "period": violation.get("period"),
      "time_seconds": violation.get("time"),
      "time_mmss": fmt_time(violation.get("time")),
      "minutes": minutes,
      "reason": violation.get("penalty_reason") or violation.get("reason"),
      "player": violator.get("name"),
      "shirt_number": violator.get("shirt_number"),
      "team_id": team_id,
      "side": side_of(team_id, event),
    })
  return rows


def extract_team_stats(event: dict, meta: dict, goals: list[dict], penalties: list[dict]) -> list[dict]:
  rows = []
  for side_key, side in (("team_a", "home"), ("team_b", "away")):
    team = event.get(side_key) or {}
    team_id = team.get("id")
    row = {**meta, "side": side, "team_id": team_id, "team_name": team.get("name")}
    for field in TEAM_STAT_FIELDS:
      row[field] = team.get(field)
    team_goals = [g for g in goals if g["team_id"] == team_id]
    row["goals_total"] = len(team_goals)
    row["goals_no_so"] = sum(1 for g in team_goals if not g["is_shootout"])
    row["goals_ev"] = sum(1 for g in team_goals if g["situation"] == "EV")
    row["goals_pp"] = sum(1 for g in team_goals if g["is_pp"])
    row["goals_sh"] = sum(1 for g in team_goals if g["is_sh"])
    row["goals_en"] = sum(1 for g in team_goals if g["is_empty_net"])
    row["goals_so"] = sum(1 for g in team_goals if g["is_shootout"])
    team_penalties = [p for p in penalties if p["team_id"] == team_id]
    row["penalties_count"] = len(team_penalties)
    row["penalty_minutes_sum"] = sum(p["minutes"] or 0 for p in team_penalties)
    rows.append(row)
  return rows


def extract_players(event: dict, meta: dict) -> list[dict]:
  # Голы/передачи считаем по протоколу голов (в match_stats нет ассистов).
  # Буллиты (SO) в индивидуальную статистику не включаются — стандартная практика.
  counters: dict[tuple, dict] = {}

  def bump(key: tuple, field: str) -> None:
    counters.setdefault(key, {"g": 0, "a": 0, "pp_g": 0, "sh_g": 0, "pp_a": 0, "sh_a": 0})
    counters[key][field] += 1

  for goal in event.get("goals") or []:
    sit = situation(goal)
    if sit == "SO":
      continue
    author = goal.get("author") or {}
    team_id = author.get("team_id")
    bump(player_key(team_id, author.get("shirt_number"), author.get("name")), "g")
    if sit == "PP":
      bump(player_key(team_id, author.get("shirt_number"), author.get("name")), "pp_g")
    if sit == "SH":
      bump(player_key(team_id, author.get("shirt_number"), author.get("name")), "sh_g")
    for assist in goal.get("assistants") or []:
      key = player_key(team_id, assist.get("shirt_number"), assist.get("name"))
      bump(key, "a")
      if sit == "PP":
        bump(key, "pp_a")
      if sit == "SH":
        bump(key, "sh_a")

  rows = []
  for side_key, side in (("team_a", "home"), ("team_b", "away")):
    team = event.get(side_key) or {}
    team_id = team.get("id")
    for player in team.get("players") or []:
      stats = counters.get(player_key(team_id, player.get("shirt_number"), player.get("name")), {})
      row = {
        **meta,
        "side": side,
        "team_id": team_id,
        "team_name": team.get("name"),
        "player_id": player.get("id"),
        "khl_id": player.get("khl_id"),
        "name": player.get("name"),
        "shirt_number": player.get("shirt_number"),
        "role": player.get("role_key"),
        "g": stats.get("g", 0),
        "a": stats.get("a", 0),
        "pts": stats.get("g", 0) + stats.get("a", 0),
        "pp_g": stats.get("pp_g", 0),
        "sh_g": stats.get("sh_g", 0),
        "pp_a": stats.get("pp_a", 0),
        "sh_a": stats.get("sh_a", 0),
      }
      # Индивидуальная статистика из API: shots, goals, fo, fow, toi, si,
      # pim, hits, bls, topSpeed, distanceTravelled, allPasses, successfulPasses
      for stat in player.get("match_stats") or []:
        stat_id = stat.get("id")
        if stat_id:
          row[stat_id] = stat.get("val")
      rows.append(row)
  return rows


def extract_pbp(event: dict, meta: dict) -> list[dict]:
  rows = []
  for index, entry in enumerate(event.get("text_events") or [], start=1):
    rows.append({
      **meta,
      "index": index,
      "seconds": entry.get("seconds"),
      "period": entry.get("period"),
      "type": entry.get("type"),
      "time_s": entry.get("time_s"),
      "score": entry.get("score"),
      "text": entry.get("text"),
    })
  return rows


def season_totals(player_rows: list[dict]) -> list[dict]:
  if not player_rows:
    return []
  df = pd.DataFrame(player_rows)
  keys = ["season_end_year", "season", "stage_type", "player_id", "name", "team_id"]
  num_cols = [c for c in ("g", "a", "pts", "pp_g", "sh_g", "pp_a", "sh_a",
                          "pim", "shots", "toi", "si", "hits", "bls", "fo", "fow")
              if c in df.columns]
  for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
  if "toi" in df.columns:
    df["gp"] = (df["toi"] > 0).astype(int)
  else:
    df["gp"] = 1
  grouped = df.groupby(keys, dropna=False)[num_cols + ["gp"]].sum().reset_index()
  return grouped.to_dict("records")


def collect(seasons: list[int], stage_types: list[str], force: bool, max_games: int) -> None:
  RAW_DIR.mkdir(parents=True, exist_ok=True)
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  client = KHLClient()
  stages = find_stages(client, seasons, stage_types)
  games_by_id: dict[str, dict] = {}
  goals: list[dict] = []
  penalties: list[dict] = []
  team_stats: list[dict] = []
  player_stats: list[dict] = []
  pbp: list[dict] = []
  odds: list[dict] = []
  details_collected = 0
  for stage in stages:
    season = int(str(stage["season"]).split("/")[1])
    events = load_schedule(client, stage)
    log.info("%s %s: матчей в календаре: %d", stage["season"], stage["type"], len(events))
    for event in events:
      row = game_row(event, stage, season)
      games_by_id[str(row["game_id"])] = row
    # Детали есть только у сыгранных и идущих матчей
    detail_events = [e for e in events if e.get("game_state_key") in ("finished", "in_progress")]
    if max_games > 0:
      detail_events = detail_events[:max_games]
    for index, schedule_event in enumerate(detail_events, start=1):
      game_id = schedule_event["id"]
      meta = {
        "game_id": game_id,
        "season": stage["season"],
        "season_end_year": season,
        "stage_id": stage["id"],
        "stage_type": stage["type"],
      }
      log.info("Матч %d/%d: id=%s", index, len(detail_events), game_id)
      try:
        event = load_event(client, game_id, schedule_event.get("game_state_key") == "finished", force)
      except Exception as exc:
        log.warning("Матч %s: не получен (%s)", game_id, exc)
        continue
      game_goals = extract_goals(event, meta)
      game_penalties = extract_penalties(event, meta)
      goals.extend(game_goals)
      penalties.extend(game_penalties)
      team_stats.extend(extract_team_stats(event, meta, game_goals, game_penalties))
      player_stats.extend(extract_players(event, meta))
      pbp.extend(extract_pbp(event, meta))
      odds.extend(extract_odds(event, meta))
      details_collected += 1
      game = games_by_id.get(str(game_id))
      if game is not None:
        arena = event.get("arena") or {}
        game["arena"] = arena.get("name")
        game["city"] = arena.get("city")
        game["referee_1"] = event.get("mref1")  # только у сыгранных (из event_v2)
        game["referee_2"] = event.get("mref2")
        game["outer_url"] = event.get("outer_url")
        cg = event.get("condensed_game") or {}
        hl = event.get("highlight") or {}
        game["condensed_url"] = cg.get("iframe_url")
        game["highlight_url"] = hl.get("iframe_url")
        score_h, score_a = parse_score(event.get("score"))
        if score_h is not None:
          game["score_h"], game["score_a"] = score_h, score_a
          if game.get("state") == "finished":
            game["home_win"] = int(score_h > score_a)
  games = list(games_by_id.values())
  save_records("games", games)
  save_records("goals", goals)
  save_records("penalties", penalties)
  save_records("team_game_stats", team_stats)
  save_records("player_game_stats", player_stats)
  save_records("player_season_totals", season_totals(player_stats))
  save_records("play_by_play", pbp)
  save_records("odds", odds)
  finished = sum(1 for g in games if g.get("state") == "finished")
  report = {
    "seasons_requested": seasons,
    "stage_types_requested": stage_types,
    "stages_found": [{"id": s["id"], "season": s["season"], "type": s["type"]} for s in stages],
    "games_total": len(games),
    "games_finished": finished,
    "games_with_details": details_collected,
    "rows": {
      "goals": len(goals), "penalties": len(penalties),
      "team_game_stats": len(team_stats), "player_game_stats": len(player_stats),
      "play_by_play": len(pbp),
    },
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "notes": [
      "Ситуация гола (EV/PP/SH/EN/SO) определяется эвристикой по status/status_abbr; сырые значения сохранены в goals.csv.",
      "Буллиты (SO) не включены в индивидуальную статистику игроков и в goals_no_so команд.",
      "Поля shg и ppc в API имеют неоднозначное значение; надёжные голы в большинстве/меньшинстве — goals_pp/goals_sh из протокола.",
      "EN — ортогональный признак: гол в меньшинстве в пустые ворота учитывается и в goals_sh, и в goals_en.",
      "All-Star и матчи вне клубов стадии исключены из календаря по списку teams_v2.json.",
      "API неофициальный: при изменении формата сырые JSON в data/raw/ позволят адаптировать парсер.",
    ],
    "odds": len(odds),
  }
  write_json(OUT_DIR / "collection_report.json", report)
  log.info("Сбор завершён. Отчёт: %s", OUT_DIR / "collection_report.json")


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Сбор данных КХЛ через документированный mobile API")
  parser.add_argument("--seasons", type=int, nargs="+", default=SEASONS,
                      help="Годы окончания сезонов, например: 2026 2027")
  parser.add_argument("--stages", nargs="+", default=STAGE_TYPES, choices=["regular", "playoff"])
  parser.add_argument("--force", action="store_true", help="Игнорировать кэш сырых JSON")
  parser.add_argument("--max-games", type=int, default=0,
                      help="Ограничить число матчей с деталями на стадию (смоук-тест), 0 = все")
  return parser.parse_args()


if __name__ == "__main__":
  args = parse_args()
  collect(args.seasons, args.stages, args.force, args.max_games)