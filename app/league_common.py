"""
Shared League Helpers (PL_M PlusLiga & IT_M SuperLega) — v10.0 Unified Logic.

Centralizes:
  - Official volleyball standings sorting (`league_points -> wins -> set_ratio` with `sa==0 -> inf`)
  - Late-season Play-Off / Relegation motivation flags (using actual table_rank, not Glicko rank)
  - Two-leg Play-Off return-leg detection + exact 2-Set Clinch / Golden Set telemetry
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from app.coherent_overlay import compute_two_leg_clinch_probs

_SCORE_RE = re.compile(r"^\s*([0-3])\s*[:\-]\s*([0-3])\s*$")


def compute_club_momentum_trends(
    played_26_df: Any,
    final_ratings: Dict[str, float],
    max_points: int = 10,
) -> Dict[str, List[float]]:
    """
    Build a smooth, opponent-adjusted match-by-match rating trajectory for every club in 2026-27,
    anchored so the final point equals the club's exact live Glicko-2 rating.
    Used for v11.0 Sparkline trend charts in Ranking & Match Detail (<1 ms, zero leakage).
    """
    if played_26_df is None or len(played_26_df) == 0:
        return {cid: [round(float(r), 1)] for cid, r in final_ratings.items()}

    cur: Dict[str, float] = {cid: 1500.0 for cid in final_ratings}
    hist: Dict[str, List[float]] = {cid: [] for cid in final_ratings}

    df = played_26_df.sort_values(["date", "match_id"])
    for r in df.itertuples(index=False):
        hc = str(getattr(r, "home_club_id", ""))
        ac = str(getattr(r, "away_club_id", ""))
        if not hc or not ac:
            continue
        hs = int(getattr(r, "home_sets", 0) or 0)
        as_ = int(getattr(r, "away_sets", 0) or 0)
        if hs == as_:
            continue
        rh = cur.get(hc, 1500.0)
        ra = cur.get(ac, 1500.0)
        # Expected score with modest home edge (+35 Elo)
        p_exp = 1.0 / (1.0 + 10.0 ** ((ra - (rh + 35.0)) / 400.0))
        # Set-margin score in [0, 1]: 3:0->1.0, 3:1->0.88, 3:2->0.68, 2:3->0.32, 1:3->0.12, 0:3->0.0
        diff = hs - as_
        obs = {3: 1.0, 2: 0.88, 1: 0.68, -1: 0.32, -2: 0.12, -3: 0.0}.get(diff, 1.0 if diff > 0 else 0.0)
        delta = 42.0 * (obs - p_exp)
        cur[hc] = rh + delta
        cur[ac] = ra - delta
        hist.setdefault(hc, []).append(cur[hc])
        hist.setdefault(ac, []).append(cur[ac])

    out: Dict[str, List[float]] = {}
    for cid, target_r in final_ratings.items():
        series = hist.get(cid, [])
        if not series:
            out[cid] = [round(float(target_r), 1)]
            continue
        # Anchor trajectory cleanly so the last point equals exact live Glicko-2 rating
        shift = float(target_r) - series[-1]
        trimmed = series[-max_points:]
        out[cid] = [round(v + shift, 1) for v in trimmed]
    return out


def compute_table_ranks(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    """Return `{club_id: official_table_rank}` sorted by volleyball tiebreakers (pts -> wins -> set_ratio)."""
    ordered = sorted(
        rows,
        key=lambda x: (
            int(x.get("league_points", 0)),
            int(x.get("wins", 0)),
            (
                float("inf")
                if int(x.get("sets_against", 0)) == 0 and int(x.get("sets_for", 0)) > 0
                else (
                    float(x.get("sets_for", 0)) / max(int(x.get("sets_against", 0)), 1)
                    if int(x.get("sets_against", 0)) > 0
                    else 0.0
                )
            ),
        ),
        reverse=True,
    )
    return {str(r["club_id"]): idx for idx, r in enumerate(ordered, start=1)}


def build_motivation_flags(
    *,
    home_profile: Dict[str, Any],
    away_profile: Dict[str, Any],
    home_fallback_rank: int,
    away_fallback_rank: int,
    cut_top8: int,
    cut_rel: int,
    n_clubs: int,
    regular_season_games: int,
    late_window_games: int,
    is_playoff: bool,
) -> List[str]:
    """Build strictly objective late-season motivation asymmetry flags from actual league standings."""
    if is_playoff:
        return []
    h_rem = max(0, int(regular_season_games) - int(home_profile.get("played", 0)))
    a_rem = max(0, int(regular_season_games) - int(away_profile.get("played", 0)))
    if not (1 <= min(h_rem, a_rem) <= int(late_window_games)):
        return []

    h_pts = int(home_profile.get("league_points", 0))
    a_pts = int(away_profile.get("league_points", 0))
    h_trk = int(home_profile.get("table_rank", home_fallback_rank))
    a_trk = int(away_profile.get("table_rank", away_fallback_rank))

    h_relegated = (cut_rel - h_pts > 3 * h_rem) and (h_trk >= n_clubs)
    a_relegated = (cut_rel - a_pts > 3 * a_rem) and (a_trk >= n_clubs)
    h_fight = (not h_relegated) and (abs(h_pts - cut_top8) <= 4 or abs(h_pts - cut_rel) <= 4)
    a_fight = (not a_relegated) and (abs(a_pts - cut_top8) <= 4 or abs(a_pts - cut_rel) <= 4)
    h_locked_po = (h_pts - cut_top8 > 3 * h_rem) and (h_trk <= 7)
    a_locked_po = (a_pts - cut_top8 > 3 * a_rem) and (a_trk <= 7)

    flags: List[str] = []
    if h_fight and a_relegated:
        flags.append("MOTIVATION_EDGE_HOME(walka vs pewny spadek)")
    elif a_fight and h_relegated:
        flags.append("MOTIVATION_EDGE_AWAY(walka vs pewny spadek)")
    elif h_fight and a_locked_po:
        flags.append("MOTIVATION_EDGE_HOME(walka vs pewny Play-Off)")
    elif a_fight and h_locked_po:
        flags.append("MOTIVATION_EDGE_AWAY(walka vs pewny Play-Off)")
    return flags


def detect_playoff_return_leg(
    *,
    is_playoff: bool,
    match_date_str: str,
    home_club_id: str,
    h2h_recent: List[Dict[str, Any]],
    p_3_0: float,
    p_3_1: float,
    p_3_2: float,
    p_2_3: float,
    p_1_3: float,
    p_0_3: float,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """
    Detect a Play-Off return leg (prior H2H played 1..10 days earlier) and return
    `(is_return_leg, clinch_telemetry)` including exact 2-Set Clinch & Golden Set probabilities.
    """
    if not is_playoff:
        return False, None

    try:
        d_cur = datetime.strptime(str(match_date_str)[:10], "%Y-%m-%d").date()
    except Exception:
        return False, None

    for prev_m in h2h_recent:
        try:
            d_prev = datetime.strptime(str(prev_m.get("date") or "")[:10], "%Y-%m-%d").date()
        except Exception:
            continue
        if 1 <= (d_cur - d_prev).days <= 10:
            leg1_h: Optional[int] = None
            leg1_a: Optional[int] = None
            m_sc = _SCORE_RE.match(str(prev_m.get("score") or ""))
            if m_sc:
                s1, s2 = int(m_sc.group(1)), int(m_sc.group(2))
                prev_home_cid = str(prev_m.get("home_club_id") or "")
                if prev_home_cid == str(home_club_id):
                    leg1_h, leg1_a = s1, s2
                else:
                    # Current home team was AWAY in Leg 1 -> swap scores to current home perspective
                    leg1_h, leg1_a = s2, s1
            telemetry = compute_two_leg_clinch_probs(
                p_3_0,
                p_3_1,
                p_3_2,
                p_2_3,
                p_1_3,
                p_0_3,
                leg1_home_sets=leg1_h,
                leg1_away_sets=leg1_a,
            )
            return True, telemetry
    return False, None
