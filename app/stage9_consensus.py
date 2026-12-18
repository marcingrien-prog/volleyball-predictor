"""
Stage 9 Original Volleyball Consensus Engine (v7.7 — 0,00 PLN, Zero ML/sklearn).

Runs two verified first-principles volleyball models strictly causally over all played
PlusLiga matches (`VortexRallyEquilibrium` + `BioLogisticHysteresis`), applies strictly
causal 1D thermodynamic inverse-temperature self-calibration (`beta_t`), and produces
for every upcoming 2026-27 match:
  - VortexRallyEquilibrium_Tcal probability + Sideout% diagnostics
  - BioLogisticHysteresis_Tcal probability + arena resonance + away travel km/h + fatigue
  - Anchored Stage-9 Hybrid Consensus probability (exact Python <-> JS log-opinion pool)

Zero writes to `data_clean/` or `outputs/stage2/`. Safe fallback if optional files are absent.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.stage9_logistics import PlusLigaTravelLogistics
from app.stage9_models.biologistic_hysteresis import (
    DEFAULT_DETAILS_26_PATH,
    BioLogisticHysteresis,
)
from app.stage9_models.vortex_rally_engine import VortexRallyEquilibrium

logger = logging.getLogger("volleyball_app.stage9_consensus")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Exact weights mirrored in app/static/static_engine.js (`stage9HybridProbs`)
STAGE9_WEIGHT_1C = 0.55
STAGE9_WEIGHT_VORTEX = 0.27
STAGE9_WEIGHT_BIO = 0.18

_STAGE9_MEMO_CACHE: Dict[str, Dict[str, Dict[str, Any]]] = {}

# Verified walk-forward accuracy benchmark summary (2026-27 N=79 & OOS N=1850)
STAGE9_BENCHMARK_META: Dict[str, Any] = {
    "version": "stage9_v1",
    "live_2026_27_n": 79,
    "live_2026_27_vortex_acc": 0.7215,
    "live_2026_27_bio_acc": 0.7089,
    "live_2026_27_hybrid_acc": 0.6835,
    "live_2026_27_base_1c_acc": 0.6709,
    "hist_oos_n": 1850,
    "hist_oos_hybrid_acc": 0.7314,
    "hist_oos_base_1c_acc": 0.7281,
}

_POST_MATCH_FORBIDDEN = {
    "home_sets",
    "away_sets",
    "winner",
    "winner_club_id",
    "home_points_est",
    "away_points_est",
    "home_point_share",
    "home_stats",
    "away_stats",
    "set_scores",
    "attendance",
    "sets_source",
    "points_source",
    "set_scores_invalid_reason",
    "boxscore_repaired",
    "has_player_stats",
}


def _clip_prob(p: float, eps: float = 1e-5) -> float:
    return min(max(float(p), eps), 1.0 - eps)


def _logit(p: float) -> float:
    pc = _clip_prob(p, 1e-6)
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(z, 35.0)))
    ez = math.exp(max(z, -35.0))
    return ez / (1.0 + ez)


def stage9_hybrid_probs(
    p_1c_home: float,
    p_vortex_home: float,
    p_bio_home: float,
    w_1c: float = STAGE9_WEIGHT_1C,
    w_vortex: float = STAGE9_WEIGHT_VORTEX,
    w_bio: float = STAGE9_WEIGHT_BIO,
) -> Tuple[float, float]:
    """
    Exact log-opinion pool coupling Production 1C + Vortex + BioLogistic.
    Mirrored identically in `app/static/static_engine.js` (`stage9HybridProbs`).
    """
    w_sum = max(w_1c + w_vortex + w_bio, 1e-9)
    z = (
        (w_1c / w_sum) * _logit(p_1c_home)
        + (w_vortex / w_sum) * _logit(p_vortex_home)
        + (w_bio / w_sum) * _logit(p_bio_home)
    )
    ph = _clip_prob(_sigmoid(z), 1e-5)
    return ph, 1.0 - ph


def _strip_post_match(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in rec.items() if k not in _POST_MATCH_FORBIDDEN}


def _attach_boxscores_and_details(played_df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly post-match boxscores, set_scores, and attendance for model.update()."""
    df = played_df.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True).copy()
    pq_path = PROJECT_ROOT / "data_clean" / "matches_clean.parquet"
    hs_map: Dict[str, Any] = {}
    as_map: Dict[str, Any] = {}
    ss_map: Dict[str, Any] = {}
    att_map: Dict[str, Any] = {}

    if pq_path.exists():
        try:
            extra = pd.read_parquet(
                pq_path,
                columns=["match_id", "home_stats", "away_stats", "set_scores", "attendance"],
                filters=[("country", "==", "PL"), ("gender", "==", "M")],
            ).drop_duplicates(subset=["match_id"], keep="last")
            hs_map = dict(zip(extra["match_id"].astype(str), extra["home_stats"]))
            as_map = dict(zip(extra["match_id"].astype(str), extra["away_stats"]))
            ss_map = dict(zip(extra["match_id"].astype(str), extra["set_scores"]))
            att_map = dict(zip(extra["match_id"].astype(str), extra["attendance"]))
        except Exception as exc:
            logger.warning("Could not attach parquet boxscores for Stage-9 consensus: %s", exc)

    if DEFAULT_DETAILS_26_PATH.exists():
        try:
            for ln in DEFAULT_DETAILS_26_PATH.read_text(encoding="utf-8").splitlines():
                s = ln.strip()
                if not s:
                    continue
                rec = json.loads(s)
                mid = str(rec.get("match_id") or "")
                if not mid:
                    continue
                att_v = rec.get("attendance")
                if att_v is not None and att_v > 0:
                    cur = att_map.get(mid)
                    if cur is None or pd.isna(cur) or float(cur) <= 0:
                        att_map[mid] = int(att_v)
                ss_v = rec.get("set_scores")
                if isinstance(ss_v, list) and len(ss_v) >= 3:
                    cur_ss = ss_map.get(mid)
                    if cur_ss is None or (isinstance(cur_ss, float) and math.isnan(cur_ss)):
                        ss_map[mid] = ss_v
        except Exception as exc:
            logger.warning("Could not overlay 2026-27 details for Stage-9 consensus: %s", exc)

    mids = df["match_id"].astype(str).tolist()
    df["home_stats"] = [hs_map.get(m) for m in mids]
    df["away_stats"] = [as_map.get(m) for m in mids]
    df["set_scores"] = [ss_map.get(m) for m in mids]
    df["attendance"] = [att_map.get(m) for m in mids]
    return df


def _fit_online_with_causal_beta(
    model: Any,
    records: List[Dict[str, Any]],
    prior_strength: float = 12.0,
    lr_damp: float = 0.35,
) -> float:
    """
    Train an original volleyball model strictly chronologically (day-batched Pass 1 -> Pass 2)
    while jointly tracking its causal 1D thermodynamic inverse-temperature `beta_t`.
    Returns the final causal `beta` ready for upcoming match predictions.
    """
    beta = 1.0
    cum_hess = float(prior_strength)
    n = len(records)
    idx = 0
    while idx < n:
        d = str(records[idx].get("date") or "")[:10]
        j = idx
        while j < n and str(records[j].get("date") or "")[:10] == d:
            j += 1

        # Pass 1: predict all matches on day d strictly from prior state
        grad_sum = 0.0
        hess_sum = 0.0
        for k in range(idx, j):
            rec = records[k]
            pred = model.predict(_strip_post_match(rec))
            p_raw = _clip_prob(float(pred["p_home"]), 1e-4)
            z = _logit(p_raw)
            p_cal = _clip_prob(_sigmoid(beta * z), 1e-5)
            hs = rec.get("home_sets")
            as_ = rec.get("away_sets")
            if hs is not None and as_ is not None and not pd.isna(hs) and not pd.isna(as_):
                y = 1.0 if float(hs) > float(as_) else 0.0
                grad_sum += (y - p_cal) * z
                hess_sum += p_cal * (1.0 - p_cal) * z * z

        # Pass 2: update model state AND causal beta after day d
        for k in range(idx, j):
            model.update(records[k])

        cum_hess = 0.996 * cum_hess + hess_sum
        step = lr_damp * grad_sum / max(cum_hess, 1.0)
        beta = float(np.clip(beta + step, 0.5, 3.5))
        idx = j

    return beta


def _build_style_note(p_so_h: float, p_so_a: float) -> str:
    diff_pp = (p_so_h - p_so_a) * 100.0
    if diff_pp >= 3.5:
        return f"Wyraźna przewaga fazy zagrywka–przyjęcie gospodarza (SO +{diff_pp:.1f} pp)"
    if diff_pp <= -3.5:
        return f"Wyraźna przewaga fazy zagrywka–przyjęcie gościa (SO {diff_pp:.1f} pp)"
    if abs(diff_pp) >= 1.5:
        side = "gospodarza" if diff_pp > 0 else "gościa"
        return f"Lekka przewaga fazy sideout po stronie {side} ({diff_pp:+.1f} pp)"
    return "Wyrównany bilans fazy zagrywka–przyjęcie obu drużyn"


def _build_logistics_note(
    travel_km: Optional[float],
    travel_h: Optional[float],
    fat_h: float,
    fat_a: float,
) -> str:
    parts: List[str] = []
    if travel_km is not None and travel_km >= 350:
        parts.append(f"długa trasa gościa ~{int(round(travel_km))} km ({travel_h:.1f} h)")
    elif travel_km is not None and travel_km >= 180:
        parts.append(f"wyjazd gościa ~{int(round(travel_km))} km")
    elif travel_km is not None:
        parts.append(f"krótki wyjazd ~{int(round(travel_km))} km")

    f_diff = fat_a - fat_h
    if f_diff >= 0.25:
        parts.append("wyższe zmęczenie gościa")
    elif f_diff <= -0.25:
        parts.append("wyższe zmęczenie gospodarza")
    else:
        parts.append("zbliżone obciążenie fizyczne")
    return " · ".join(parts).capitalize()


def compute_stage9_consensus_for_upcoming(
    played_df: pd.DataFrame,
    upcoming_df: pd.DataFrame,
) -> Dict[str, Dict[str, Any]]:
    """
    Fit VortexRallyEquilibrium + BioLogisticHysteresis strictly causally on `played_df`
    and compute Stage-9 consensus objects for every match in `upcoming_df`.
    """
    if played_df is None or len(played_df) == 0 or upcoming_df is None or len(upcoming_df) == 0:
        return {}

    last_played = str(played_df["match_id"].iloc[-1])
    first_up = str(upcoming_df["match_id"].iloc[0])
    p_sig = round(float(pd.to_numeric(upcoming_df["p_home"], errors="coerce").fillna(0.5).sum()), 4)
    cache_key = f"{len(played_df)}|{last_played}|{len(upcoming_df)}|{first_up}|{p_sig}"
    cached = _STAGE9_MEMO_CACHE.get(cache_key)
    if cached is not None:
        return {k: dict(v) for k, v in cached.items()}

    enriched = _attach_boxscores_and_details(played_df)
    records = enriched.to_dict(orient="records")

    vortex = VortexRallyEquilibrium()
    bio = BioLogisticHysteresis()

    beta_vortex = _fit_online_with_causal_beta(vortex, records)
    beta_bio = _fit_online_with_causal_beta(bio, records)

    logistics: Optional[PlusLigaTravelLogistics] = None
    try:
        logistics = PlusLigaTravelLogistics()
    except Exception:
        logistics = None

    out: Dict[str, Dict[str, Any]] = {}
    up_records = upcoming_df.to_dict(orient="records")
    for row in up_records:
        mid = str(row["match_id"])
        hc = str(row["home_club_id"])
        ac = str(row["away_club_id"])
        season = str(row.get("season") or "2026-27")
        p_1c = _clip_prob(float(row["p_home"]), 1e-5)

        clean_req = _strip_post_match(row)
        clean_req["season"] = season
        vp = vortex.predict(clean_req)
        bp = bio.predict(clean_req)

        p_v_raw = _clip_prob(float(vp["p_home"]), 1e-4)
        p_b_raw = _clip_prob(float(bp["p_home"]), 1e-4)
        p_v_cal = _clip_prob(_sigmoid(beta_vortex * _logit(p_v_raw)), 1e-5)
        p_b_cal = _clip_prob(_sigmoid(beta_bio * _logit(p_b_raw)), 1e-5)

        p_hyb_h, p_hyb_a = stage9_hybrid_probs(p_1c, p_v_cal, p_b_cal)
        delta_pp = round((p_hyb_h - p_1c) * 100.0, 2)

        votes_home = int(p_1c >= 0.5) + int(p_v_cal >= 0.5) + int(p_b_cal >= 0.5)
        if votes_home in (0, 3):
            agreement = "strong_agree" if abs(p_v_cal - p_1c) <= 0.08 and abs(p_b_cal - p_1c) <= 0.08 else "agree"
        else:
            agreement = "divergence"

        v_diag = vp.get("diagnostics") or {}
        b_diag = bp.get("diagnostics") or {}
        p_so_h = float(v_diag.get("p_so_home", 0.65))
        p_so_a = float(v_diag.get("p_so_away", 0.65))
        fat_h = float(b_diag.get("fatigue_home", 0.0))
        fat_a = float(b_diag.get("fatigue_away_with_travel", b_diag.get("fatigue_away", 0.0)))
        hca_logit = float(b_diag.get("fortress_logit", b_diag.get("fortress_hca_logit", 0.0)))

        travel_km: Optional[float] = None
        travel_h: Optional[float] = None
        if logistics is not None:
            try:
                trip = logistics.domestic_travel(ac, hc, season=season)
                if trip:
                    km_v = float(trip.get("est_road_km", float("nan")))
                    hr_v = float(trip.get("est_travel_hours", float("nan")))
                    if math.isfinite(km_v):
                        travel_km = round(km_v, 0)
                    if math.isfinite(hr_v):
                        travel_h = round(hr_v, 1)
            except Exception as exc:
                logger.warning("Stage-9 domestic_travel lookup failed (%s -> %s): %s", ac, hc, exc)

        out[mid] = {
            "p_hybrid_home": round(p_hyb_h, 4),
            "p_hybrid_away": round(p_hyb_a, 4),
            "delta_vs_1c_pp": delta_pp,
            "agreement": agreement,
            "votes_home": votes_home,
            "vortex": {
                "p_home": round(p_v_cal, 4),
                "p_so_home": round(p_so_h, 4),
                "p_so_away": round(p_so_a, 4),
                "beta": round(beta_vortex, 3),
                "style_note": _build_style_note(p_so_h, p_so_a),
            },
            "biologistic": {
                "p_home": round(p_b_cal, 4),
                "hca_logit": round(hca_logit, 3),
                "travel_km_away": int(travel_km) if travel_km is not None else None,
                "travel_hours_away": travel_h,
                "fatigue_home": round(fat_h, 3),
                "fatigue_away": round(fat_a, 3),
                "beta": round(beta_bio, 3),
                "logistics_note": _build_logistics_note(travel_km, travel_h, fat_h, fat_a),
            },
            "benchmark": STAGE9_BENCHMARK_META,
        }

    if len(_STAGE9_MEMO_CACHE) > 8:
        _STAGE9_MEMO_CACHE.clear()
    _STAGE9_MEMO_CACHE[cache_key] = {k: dict(v) for k, v in out.items()}
    return out
