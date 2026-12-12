# scripts/value_engine.py
"""Расчёт ценности ставки: наши вероятности против линии БК.
ML-линии (П1/П2 с ОТ и Б) в API КХЛ нет — оцениваем её из 3-way линии
(ничья распределяется пропорционально силам, доля хозяев в ОТ — эмпирическая),
либо берём вручную введённые коэффициенты БК (приоритет над оценкой).
PP-рынок («П1 по голам в большинстве») линии в API не имеет вовсе:
ценность считается только если пользователь ввёл коэффициенты вручную."""
from __future__ import annotations


def implied_probs(odds_h, odds_d, odds_a):
  vals = []
  for o in (odds_h, odds_d, odds_a):
    vals.append(1.0 / o if isinstance(o, (int, float)) and o > 1 else None)
  if any(v is None for v in vals):
    return None
  s = sum(vals)
  return {"home": vals[0] / s, "draw": vals[1] / s, "away": vals[2] / s, "overround": s}


def ml_from_three_way(imp, k_home_ot=0.5):
  if not imp:
    return None
  tot = imp["home"] + imp["away"]
  share = imp["home"] / tot if tot > 0 else 0.5
  k = k_home_ot if k_home_ot is not None else share
  h = imp["home"] + imp["draw"] * k
  a = imp["away"] + imp["draw"] * (1 - k)
  s = h + a
  return {"home": h / s, "away": a / s}


def fair_odds(p):
  return round(1.0 / p, 2) if isinstance(p, (int, float)) and p > 0 else None


def edge(prob, implied):
  if prob is None or implied is None:
    return None
  return prob - implied


def ev_per_unit(prob, odds):
  if prob is None or not isinstance(odds, (int, float)) or odds <= 1:
    return None
  return prob * odds - 1.0


def recommend(edges: dict, evs: dict, min_edge: float):
  best = None
  for side in ("home", "away"):
    e = edges.get(side)
    if e is None or e < min_edge:
      continue
    ev = evs.get(side)
    if ev is not None and ev <= 0:
      continue
    if best is None or e > edges[best]:
      best = side
  return best


def row_value(prob_h, prob_a, prob_pp, odds3, manual: dict, k=0.5, min_edge=0.04):
  """Полный расчёт по одной строке матча. manual — словарь ручных коэффициентов."""
  imp = implied_probs(*odds3)
  mh, ma = manual.get("ml_home"), manual.get("ml_away")
  if isinstance(mh, (int, float)) and isinstance(ma, (int, float)) and mh > 1 and ma > 1:
    s = 1 / mh + 1 / ma
    ml_imp = {"home": (1 / mh) / s, "away": (1 / ma) / s}
    ml_odds = {"home": mh, "away": ma}
    src = "manual"
  else:
    ml_imp = ml_from_three_way(imp, k)
    ml_odds = ({"home": fair_odds(ml_imp["home"]), "away": fair_odds(ml_imp["away"])}
               if ml_imp else {"home": None, "away": None})
    src = "derived" if ml_imp else "none"
  eh = edge(prob_h, ml_imp["home"]) if ml_imp else None
  ea = edge(prob_a, ml_imp["away"]) if ml_imp else None
  evh = ev_per_unit(prob_h, ml_odds["home"]) if src == "manual" else None
  eva = ev_per_unit(prob_a, ml_odds["away"]) if src == "manual" else None
  rec = recommend({"home": eh, "away": ea}, {"home": evh, "away": eva}, min_edge)
  ph, pa = manual.get("pp_home"), manual.get("pp_away")
  pp_imp = None
  if isinstance(ph, (int, float)) and isinstance(pa, (int, float)) and ph > 1 and pa > 1:
    s = 1 / ph + 1 / pa
    pp_imp = {"home": (1 / ph) / s, "away": (1 / pa) / s}
  return {
    "imp": imp, "ml_imp": ml_imp, "ml_odds": ml_odds, "ml_source": src,
    "edge_home": eh, "edge_away": ea, "ev_home": evh, "ev_away": eva, "rec": rec,
    "pp_imp": pp_imp, "pp_odds": {"home": ph, "away": pa},
    "edge_pp": edge(prob_pp, pp_imp["home"]) if pp_imp else None,
    "ev_pp": ev_per_unit(prob_pp, ph) if pp_imp else None,
  }