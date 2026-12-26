"""
Canonical 1C Coherent Overlay Engine (AI + Manual Shock Deduplication + RD-Aware Bo5 & TP Projection).

Wraps frozen Stage 3 models (`CoherentBo5SetModel`, `ThreeModalTotalPointsModel`, `PreMatchShockAdjuster`)
WITHOUT touching any code in `src/stage2/`. Guarantees 100% 1C coherence and `< 1e-4` parity with
`app/static/static_engine.js`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.ai_guardrails import verify_1c_coherence
from app.runtime_paths import ensure_portable_project_root

ensure_portable_project_root()
from src.stage2.coldstart_shock import PreMatchShockAdjuster
from src.stage2.set_model import CoherentBo5SetModel
from src.stage2.total_points_model import (
    ThreeModalTotalPointsModel,
    gaussian_mixture_cdf,
    gaussian_mixture_quantile,
)

EXACT_COLS: Tuple[Tuple[str, str], ...] = (
    ("3:0", "p_3_0"),
    ("3:1", "p_3_1"),
    ("3:2", "p_3_2"),
    ("2:3", "p_2_3"),
    ("1:3", "p_1_3"),
    ("0:3", "p_0_3"),
)


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-_clip(x, -30.0, 30.0)))


def _logit(p: float) -> float:
    pc = _clip(p, 1e-6, 1.0 - 1e-6)
    return math.log(pc / (1.0 - pc))


def _strip_player_tokens(tag: str) -> set[str]:
    tl = tag.lower().strip()
    if tl.startswith("player:"):
        tl = tl[7:]
    return {t for t in tl.replace("-", " ").split() if len(t) >= 2}


def merge_and_deduplicate_tags(
    ai_tags: List[str],
    manual_tags: List[str],
    allow_top1_opposite_stack: bool = False,
) -> Tuple[List[str], List[str]]:
    """
    Combine AI absence tags with manual user Shock tags without double-counting.
    Manual tags always take precedence; duplicate player or overlapping role tags are removed.
    """
    warnings: List[str] = []
    man_clean = [t.strip() for t in (manual_tags or []) if str(t).strip()]
    ai_clean = [t.strip() for t in (ai_tags or []) if str(t).strip()]
    if not ai_clean:
        return man_clean, warnings
    if not man_clean:
        return ai_clean, warnings

    man_lower = {t.lower() for t in man_clean}
    man_token_sets = [_strip_player_tokens(t) for t in man_clean]
    man_has_top1 = any(t in man_lower for t in ("top1", "top1_dominant", "top1_balanced"))
    man_has_opp = "opposite" in man_lower
    man_has_named = any(t.startswith("player:") or " " in t for t in man_lower)

    merged = list(man_clean)
    for tag in ai_clean:
        tl = tag.lower()
        ai_toks = _strip_player_tokens(tag)
        if tl in man_lower:
            warnings.append(f"Deduplikacja AI+Shock: pominięto duplikat '{tag}' (już wybrany ręcznie).")
            continue
        if tl.startswith("player:") and any(
            (mt and (mt.issubset(ai_toks) or ai_toks.issubset(mt) or len(mt & ai_toks) >= 2))
            for mt in man_token_sets
        ):
            warnings.append(f"Deduplikacja AI+Shock: pominięto '{tag}' (dopasowano do ręcznego wpisu).")
            continue
        if not allow_top1_opposite_stack:
            if tl in ("top1", "top1_dominant", "top1_balanced") and (man_has_opp or man_has_named):
                warnings.append(f"Guard AI+Shock: pominięto preset '{tag}' (nakłada się z ręcznym Shockiem).")
                continue
            if tl == "opposite" and man_has_top1:
                warnings.append("Guard AI+Shock: pominięto preset 'opposite' (wybrano już ręczne 'top1*').")
                continue
        merged.append(tag)
    return merged, warnings


def project_1c_from_delta(
    row: pd.Series,
    set_model: CoherentBo5SetModel,
    tp_model: Optional[ThreeModalTotalPointsModel],
    *,
    delta_logit: float,
    delta_hca_logit: float = 0.0,
    delta_rd: float = 0.0,
) -> Dict[str, Any]:
    """Deterministically project a logit/HCA/RD shift through the frozen 1C Bo5 & Total Points models."""
    base_p = _clip(float(row["p_home"]), 1e-6, 1.0 - 1e-6)
    base_hca = float(row.get("core_hca_logit", 0.0) or 0.0)
    base_rd = float(row.get("uncertainty_rd_sum", 110.0) or 110.0)
    avg_pps = float(row.get("avg_pts_per_set_ewma", 45.2) or 45.2)

    adj_z = _clip(_logit(base_p) + float(delta_logit), -10.0, 10.0)
    p_target = _sigmoid(adj_z)
    hca_eff = max(0.0, base_hca + float(delta_hca_logit)) if base_hca >= 0.0 else base_hca + float(delta_hca_logit)
    rd_eff = max(60.0, base_rd + max(0.0, float(delta_rd)))

    res = set_model.predict_from_match_prob(
        np.array([p_target], dtype=np.float64),
        hca_match_logit=np.array([hca_eff], dtype=np.float64),
        rd_rss=np.array([rd_eff], dtype=np.float64),
    )

    p_h = float(res["p_home"][0])
    p_a = 1.0 - p_h
    p_ex = res["p_exact"][0]
    w3 = float(res["p_3sets"][0])
    w4 = float(res["p_4sets"][0])
    w5 = float(res["p_5sets"][0])

    snap: Dict[str, Any] = row.to_dict()
    snap["p_home"] = p_h
    snap["p_away"] = p_a
    snap["fair_odds_home"] = round(1.0 / max(p_h, 1e-6), 3)
    snap["fair_odds_away"] = round(1.0 / max(p_a, 1e-6), 3)
    snap["p_home_m15"] = float(res["p_home_m15"][0])
    snap["fair_odds_home_m15"] = round(1.0 / max(float(res["p_home_m15"][0]), 1e-4), 3)
    snap["p_away_m15"] = float(res["p_away_m15"][0])
    snap["fair_odds_away_m15"] = round(1.0 / max(float(res["p_away_m15"][0]), 1e-4), 3)
    snap["p_3_0"] = float(p_ex[0])
    snap["p_3_1"] = float(p_ex[1])
    snap["p_3_2"] = float(p_ex[2])
    snap["p_2_3"] = float(p_ex[3])
    snap["p_1_3"] = float(p_ex[4])
    snap["p_0_3"] = float(p_ex[5])
    snap["p_3sets"] = w3
    snap["p_4sets"] = w4
    snap["p_5sets"] = w5
    snap["tp_w3"] = w3
    snap["tp_w4"] = w4
    snap["tp_w5"] = w5
    snap["uncertainty_rd_sum_eff"] = rd_eff

    if tp_model is not None:
        row_df = pd.DataFrame([row.to_dict()])
        mid_str = str(row.get("match_id") or "")
        if "gender" not in row_df.columns or pd.isna(row_df["gender"].iloc[0]):
            row_df["gender"] = "W" if "_W_" in mid_str else "M"
        if "country" not in row_df.columns or pd.isna(row_df["country"].iloc[0]):
            row_df["country"] = "IT" if mid_str.startswith(("IT_M_", "IT_W_")) else "PL"
        if "division_tier" not in row_df.columns:
            row_df["division_tier"] = 1
        if "is_post_covid" not in row_df.columns:
            row_df["is_post_covid"] = 1
        mu, sd = tp_model.predict_mu_sd(
            row_df,
            np.array([p_h], dtype=np.float64),
            avg_pps=np.array([avg_pps], dtype=np.float64),
        )
        mu3, mu4, mu5 = float(mu[0, 0]), float(mu[0, 1]), float(mu[0, 2])
        sd3, sd4, sd5 = float(sd[0, 0]), float(sd[0, 1]), float(sd[0, 2])
        w_vec = np.array([[w3, w4, w5]], dtype=np.float64)
        mu_vec = np.array([[mu3, mu4, mu5]], dtype=np.float64)
        sd_vec = np.array([[sd3, sd4, sd5]], dtype=np.float64)
        snap["tp_mu3"] = mu3
        snap["tp_mu4"] = mu4
        snap["tp_mu5"] = mu5
        snap["tp_sd3"] = sd3
        snap["tp_sd4"] = sd4
        snap["tp_sd5"] = sd5
        snap["tp_mean"] = float(w3 * mu3 + w4 * mu4 + w5 * mu5)
        snap["tp_median"] = float(gaussian_mixture_quantile(0.50, w_vec, mu_vec, sd_vec)[0])
        snap["tp_iqr_low"] = float(gaussian_mixture_quantile(0.25, w_vec, mu_vec, sd_vec)[0])
        snap["tp_iqr_high"] = float(gaussian_mixture_quantile(0.75, w_vec, mu_vec, sd_vec)[0])
        snap["p_over_175_5"] = float(1.0 - gaussian_mixture_cdf(np.array([175.5]), w_vec, mu_vec, sd_vec)[0])
        snap["p_over_180_5"] = float(1.0 - gaussian_mixture_cdf(np.array([180.5]), w_vec, mu_vec, sd_vec)[0])
        snap["p_over_185_5"] = float(1.0 - gaussian_mixture_cdf(np.array([185.5]), w_vec, mu_vec, sd_vec)[0])

    ok, err = verify_1c_coherence(snap)
    if not ok:
        # Hard safety rollback to Raw 1C if numerical coherence ever failed
        base_snap = row.to_dict()
        base_snap["uncertainty_rd_sum_eff"] = base_rd
        base_snap["coherence_rollback_reason"] = err
        return base_snap
    return snap


def project_1c_to_target_prob(
    row: pd.Series,
    set_model: CoherentBo5SetModel,
    tp_model: Optional[ThreeModalTotalPointsModel],
    *,
    target_p_home: float,
) -> Dict[str, Any]:
    """
    Coherently project a target match-win probability (e.g. v9.0 Champion consensus `p_hybrid_home`)
    into full 1C set-score, handicap, and 3-modal total-points markets (`max_ml_err == 0.0`).
    """
    base_p = _clip(float(row["p_home"]), 1e-6, 1.0 - 1e-6)
    tgt_p = _clip(float(target_p_home), 1e-5, 1.0 - 1e-5)
    delta_z = _logit(tgt_p) - _logit(base_p)
    return project_1c_from_delta(
        row,
        set_model,
        tp_model,
        delta_logit=delta_z,
        delta_hca_logit=0.0,
        delta_rd=0.0,
    )


def compute_two_leg_clinch_probs(
    p_3_0: float,
    p_3_1: float,
    p_3_2: float,
    p_2_3: float,
    p_1_3: float,
    p_0_3: float,
    *,
    leg1_home_sets: Optional[int] = None,
    leg1_away_sets: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Exact Two-Leg Play-Off / CEV 2-Set Clinch & Golden Set probability telemetry.
    In CEV / PlusLiga 2-leg ties (3-2-1-0 points):
      - Winning 2 sets clinches direct advancement if team won Leg 1 3:0 or 3:1 (3 pts).
      - Losing 0:3 or 1:3 after winning Leg 1 3:0/3:1 ties points (3-3) -> Golden Set (15 pts).
    """
    p_h_2sets = max(0.0, min(1.0, float(p_3_0 + p_3_1 + p_3_2 + p_2_3)))
    p_a_2sets = max(0.0, min(1.0, float(p_0_3 + p_1_3 + p_2_3 + p_3_2)))
    out: Dict[str, Any] = {
        "p_home_win_2sets": round(p_h_2sets, 4),
        "p_away_win_2sets": round(p_a_2sets, 4),
        "p_golden_set": None,
        "clinch_note_pl": (
            f"Szansa na ugranie min. 2 setów: Gosp {p_h_2sets * 100:.0f}% · Gość {p_a_2sets * 100:.0f}%"
        ),
    }
    if leg1_home_sets is not None and leg1_away_sets is not None:
        # Leg 1 points from perspective of CURRENT match's home team
        if leg1_home_sets == 3 and leg1_away_sets <= 1:
            # Home holds 3-0 leg1 lead: >=2 sets advances directly, 0:3/1:3 -> Golden Set
            p_gs = max(0.0, min(1.0, float(p_0_3 + p_1_3)))
            out["p_home_advance_direct"] = round(p_h_2sets, 4)
            out["p_golden_set"] = round(p_gs, 4)
            out["clinch_note_pl"] = (
                f"Rewanż (po {leg1_home_sets}:{leg1_away_sets} w 1. meczu): "
                f"awans w 2 setach {p_h_2sets * 100:.0f}% · Złoty Set {p_gs * 100:.0f}%"
            )
        elif leg1_away_sets == 3 and leg1_home_sets <= 1:
            p_gs = max(0.0, min(1.0, float(p_3_0 + p_3_1)))
            out["p_away_advance_direct"] = round(p_a_2sets, 4)
            out["p_golden_set"] = round(p_gs, 4)
            out["clinch_note_pl"] = (
                f"Rewanż (po {leg1_home_sets}:{leg1_away_sets} w 1. meczu): "
                f"awans Gości w 2 setach {p_a_2sets * 100:.0f}% · Złoty Set {p_gs * 100:.0f}%"
            )
        elif leg1_home_sets == 3 and leg1_away_sets == 2:
            # Home holds 2-1 lead: any home win advances, 2:3 -> Golden Set, 0:3/1:3 -> away advances
            p_adv = max(0.0, min(1.0, float(p_3_0 + p_3_1 + p_3_2)))
            p_gs = max(0.0, min(1.0, float(p_2_3)))
            out["p_home_advance_direct"] = round(p_adv, 4)
            out["p_golden_set"] = round(p_gs, 4)
            out["clinch_note_pl"] = (
                f"Rewanż (po 3:2 w 1. meczu): awans Gosp {p_adv * 100:.0f}% · Złoty Set (przy 2:3) {p_gs * 100:.0f}%"
            )
        elif leg1_away_sets == 3 and leg1_home_sets == 2:
            p_adv = max(0.0, min(1.0, float(p_0_3 + p_1_3 + p_2_3)))
            p_gs = max(0.0, min(1.0, float(p_3_2)))
            out["p_away_advance_direct"] = round(p_adv, 4)
            out["p_golden_set"] = round(p_gs, 4)
            out["clinch_note_pl"] = (
                f"Rewanż (po 2:3 w 1. meczu): awans Gości {p_adv * 100:.0f}% · Złoty Set (przy 3:2) {p_gs * 100:.0f}%"
            )
    return out


def serialize_compact_1c_snapshot(snap: Dict[str, Any], base_p_home: Optional[float] = None) -> Dict[str, Any]:
    """Serialize a 1C snapshot into the compact frontend/API shape."""
    p_h = float(snap["p_home"])
    p_a = float(snap["p_away"])
    exact_scores = [
        {"score": lbl, "prob": round(float(snap[col]), 4), "side": "home" if idx < 3 else "away"}
        for idx, (lbl, col) in enumerate(EXACT_COLS)
    ]
    top_exact = max(exact_scores, key=lambda x: x["prob"])
    out: Dict[str, Any] = {
        "p_home": round(p_h, 4),
        "p_away": round(p_a, 4),
        "fair_odds_home": round(1.0 / max(p_h, 1e-6), 2),
        "fair_odds_away": round(1.0 / max(p_a, 1e-6), 2),
        "p_home_m15": round(float(snap["p_home_m15"]), 4),
        "fair_odds_home_m15": round(1.0 / max(float(snap["p_home_m15"]), 1e-4), 2),
        "p_away_m15": round(float(snap["p_away_m15"]), 4),
        "fair_odds_away_m15": round(1.0 / max(float(snap["p_away_m15"]), 1e-4), 2),
        "p_home_p15": round(1.0 - float(snap["p_away_m15"]), 4),
        "p_away_p15": round(1.0 - float(snap["p_home_m15"]), 4),
        "exact_scores": exact_scores,
        "top_exact_score": top_exact["score"],
        "top_exact_prob": top_exact["prob"],
        "p_3sets": round(float(snap["tp_w3"]), 4),
        "p_4sets": round(float(snap["tp_w4"]), 4),
        "p_5sets": round(float(snap["tp_w5"]), 4),
        "tp": {
            "mean": round(float(snap["tp_mean"]), 1),
            "median": round(float(snap["tp_median"]), 1),
            "iqr_low": round(float(snap["tp_iqr_low"]), 1),
            "iqr_high": round(float(snap["tp_iqr_high"]), 1),
            "w3": round(float(snap["tp_w3"]), 5),
            "w4": round(float(snap["tp_w4"]), 5),
            "w5": round(float(snap["tp_w5"]), 5),
            "mu3": round(float(snap["tp_mu3"]), 3),
            "mu4": round(float(snap["tp_mu4"]), 3),
            "mu5": round(float(snap["tp_mu5"]), 3),
            "sd3": round(float(snap["tp_sd3"]), 3),
            "sd4": round(float(snap["tp_sd4"]), 3),
            "sd5": round(float(snap["tp_sd5"]), 3),
            "p_over_175_5": round(float(snap["p_over_175_5"]), 4),
            "p_over_180_5": round(float(snap["p_over_180_5"]), 4),
            "p_over_185_5": round(float(snap["p_over_185_5"]), 4),
        },
        "rd_sum_eff": round(float(snap.get("uncertainty_rd_sum_eff", snap.get("uncertainty_rd_sum", 110.0))), 1),
    }
    if base_p_home is not None:
        out["delta_p_home_pp"] = round((p_h - float(base_p_home)) * 100.0, 2)
    return out


def compute_coherent_overlay(
    row: pd.Series,
    set_model: CoherentBo5SetModel,
    tp_model: Optional[ThreeModalTotalPointsModel],
    *,
    home_absent: List[str],
    away_absent: List[str],
    ai_insight: Optional[Dict[str, Any]] = None,
    ai_mode: str = "off",
    allow_top1_opposite_stack: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Unified 1C overlay combining optional manual Shock + optional AI adjustment with deduplication.
    Returns `(snap_dict, meta_dict)`.
    """
    h_man = [x.strip() for x in (home_absent or []) if x.strip()]
    a_man = [x.strip() for x in (away_absent or []) if x.strip()]
    has_manual = bool(h_man or a_man)

    ai_active = (
        ai_mode in ("full", "context_only")
        and ai_insight is not None
        and ai_insight.get("status") in ("ok", "no_news")
    )
    ai_eff_delta = float(ai_insight.get("effective_delta_logit", 0.0)) if ai_active else 0.0
    ai_hca_delta = float(ai_insight.get("delta_hca_logit", 0.0)) if ai_active else 0.0
    ai_rd_delta = float(ai_insight.get("delta_rd", 0.0)) if ai_active else 0.0

    # If neither manual shock nor non-zero AI adjustment applies, return untouched Raw 1C
    if not has_manual and (not ai_active or (abs(ai_eff_delta) < 1e-6 and ai_rd_delta <= 0.0)):
        raw_snap = row.to_dict()
        raw_snap["uncertainty_rd_sum_eff"] = float(row.get("uncertainty_rd_sum", 110.0))
        raw_snap["warnings"] = []
        raw_snap["resolved_tags"] = []
        return raw_snap, {
            "has_manual_shock": False,
            "has_ai_adjustment": False,
            "delta_shock_logit": 0.0,
            "delta_ai_logit": 0.0,
            "delta_total_logit": 0.0,
            "delta_rd": 0.0,
            "prob_source": "raw_1c",
        }

    warnings: List[str] = []
    resolved_tags: List[Dict[str, Any]] = []
    manual_delta = 0.0

    if has_manual:
        adj = PreMatchShockAdjuster(gender="M", prior_season_max="2025-26")
        if h_man:
            pen_h = adj.shock_logit_for_tags(
                h_man, allow_top1_opposite_stack=allow_top1_opposite_stack
            )
            warnings.extend(adj.last_warnings)
            resolved_tags.extend(adj.last_resolved)
        else:
            pen_h = 0.0
        if a_man:
            pen_a = adj.shock_logit_for_tags(
                a_man, allow_top1_opposite_stack=allow_top1_opposite_stack
            )
            warnings.extend(adj.last_warnings)
            resolved_tags.extend(adj.last_resolved)
        else:
            pen_a = 0.0
        manual_delta = float(pen_h - pen_a)

    # Deduplicate AI absences if user ALSO passed manual absences on the same side
    used_ai_delta = ai_eff_delta
    if ai_active and has_manual:
        if ai_mode == "context_only":
            used_ai_delta = float(ai_insight.get("context_delta_logit", 0.0))
        else:
            _, dw_h = merge_and_deduplicate_tags(
                list(ai_insight.get("home_absent_tags") or []), h_man, allow_top1_opposite_stack
            )
            _, dw_a = merge_and_deduplicate_tags(
                list(ai_insight.get("away_absent_tags") or []), a_man, allow_top1_opposite_stack
            )
            if dw_h or dw_a:
                warnings.extend(dw_h + dw_a)
                # Fall back to non-absence AI context only to guarantee zero double-counting
                used_ai_delta = float(ai_insight.get("context_delta_logit", 0.0))

    delta_total = _clip(manual_delta + used_ai_delta, -0.85, 0.85)
    snap = project_1c_from_delta(
        row,
        set_model,
        tp_model,
        delta_logit=delta_total,
        delta_hca_logit=ai_hca_delta,
        delta_rd=ai_rd_delta,
    )
    snap["delta_shock_logit"] = round(delta_total, 4)
    snap["warnings"] = warnings
    snap["resolved_tags"] = resolved_tags

    has_ai_applied = bool(ai_active and (abs(used_ai_delta) >= 1e-6 or ai_rd_delta > 0.0))
    if has_manual and has_ai_applied:
        src = "ai_plus_manual_1c"
    elif has_manual:
        src = "manual_shock_1c"
    elif has_ai_applied:
        src = "ai_1c"
    else:
        src = "raw_1c"

    return snap, {
        "has_manual_shock": has_manual,
        "has_ai_adjustment": has_ai_applied,
        "delta_shock_logit": round(manual_delta, 4),
        "delta_ai_logit": round(used_ai_delta, 4),
        "delta_total_logit": round(delta_total, 4),
        "delta_rd": round(ai_rd_delta, 2),
        "prob_source": src,
    }
