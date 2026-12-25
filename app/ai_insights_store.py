"""
Append-Only Storage, Pre-Match A/B Accuracy Evaluator, Kill-Switch & Bundle Exporter for AI Insights.

Persists:
  - `data_live/ai_match_insights_pl_m_2026_27.jsonl` (append-only, last-write-wins per match_id,
    with strict immutability of the latest valid pre-match snapshot before kickoff - 15 min)
  - `data_live/ai_calibration_state.json` (active mode, lambda shrinkage, Kill-Switch history)
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.ai_guardrails import PRE_MATCH_LOCK_MINUTES, parse_iso_utc
from app.runtime_paths import resolve_app_root
from app.schemas import AiMatchInsightRecord

DATA_LIVE_DIR = resolve_app_root() / "data_live"
DEFAULT_AI_INSIGHTS_PATH = DATA_LIVE_DIR / "ai_match_insights_pl_m_2026_27.jsonl"
DEFAULT_IT_AI_INSIGHTS_PATH = DATA_LIVE_DIR / "ai_match_insights_it_m_2026_27.jsonl"
DEFAULT_AI_CALIBRATION_STATE_PATH = DATA_LIVE_DIR / "ai_calibration_state.json"

DEFAULT_CALIBRATION_STATE: Dict[str, Any] = {
    "mode": "active",  # active | yellow_alert | shadow
    "active_lambda": 1.0,
    "active_lambda_hard": 1.0,
    "active_lambda_soft": 1.0,
    "mode_hard": "active",
    "mode_soft": "active",
    "kill_switch_triggered": False,
    "kill_switch_reason": None,
    "updated_at_utc": None,
    "last_ab_n_nonzero": 0,
    "last_ab_delta_ll": None,
}


def read_ai_insights_history(path: Path = DEFAULT_AI_INSIGHTS_PATH) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        try:
            rec = json.loads(s)
            if isinstance(rec, dict) and rec.get("match_id"):
                out.append(rec)
        except json.JSONDecodeError:
            continue
    return out


def read_ai_insights_latest(path: Path = DEFAULT_AI_INSIGHTS_PATH) -> Dict[str, Dict[str, Any]]:
    """
    Read latest AI insight per match_id while protecting pre-match frozen records:
    a post-kickoff non-eligible record NEVER overwrites a previously locked pre-match record.
    """
    by_id: Dict[str, Dict[str, Any]] = {}
    for rec in read_ai_insights_history(path):
        mid = str(rec["match_id"])
        prev = by_id.get(mid)
        if prev is not None and prev.get("eligible_for_ab") and not rec.get("eligible_for_ab"):
            continue
        by_id[mid] = rec
    return by_id


def append_ai_insight(
    record: Dict[str, Any] | AiMatchInsightRecord,
    path: Path = DEFAULT_AI_INSIGHTS_PATH,
) -> Dict[str, Any]:
    validated = (
        record.model_dump()
        if isinstance(record, AiMatchInsightRecord)
        else AiMatchInsightRecord.model_validate(record).model_dump()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(validated, ensure_ascii=False) + "\n")
    return validated


def read_calibration_state(path: Path = DEFAULT_AI_CALIBRATION_STATE_PATH) -> Dict[str, Any]:
    state = dict(DEFAULT_CALIBRATION_STATE)
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state.update(loaded)
        except Exception:
            pass
    return state


def write_calibration_state(state: Dict[str, Any], path: Path = DEFAULT_AI_CALIBRATION_STATE_PATH) -> Dict[str, Any]:
    merged = dict(DEFAULT_CALIBRATION_STATE)
    merged.update(state)
    merged["updated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    return merged


def build_ai_badge(rec: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not rec or rec.get("status") not in ("ok", "no_news", "fallback"):
        return None
    raw_1c = rec.get("raw_1c") or {}
    ai_1c = rec.get("ai_1c") or raw_1c
    p_raw = float(raw_1c.get("p_home", 0.5))
    p_ai = float(ai_1c.get("p_home", p_raw))
    delta_pp = round((p_ai - p_raw) * 100.0, 1)
    top_raw = str(raw_1c.get("top_exact_score") or "")
    top_ai = str(ai_1c.get("top_exact_score") or top_raw)
    has_material = abs(delta_pp) >= 2.0 or (bool(top_raw) and top_raw != top_ai)
    return {
        "status": rec.get("status", "ok"),
        "grounding_mode": rec.get("grounding_mode", "rss_only"),
        "confidence": rec.get("confidence", "medium"),
        "has_material_shift": bool(has_material),
        "delta_logit": round(float(rec.get("effective_delta_logit", 0.0)), 4),
        "delta_p_home_pp": delta_pp,
        "delta_rd": round(float(rec.get("delta_rd", 0.0)), 1),
        "ai_p_home": round(p_ai, 4),
        "ai_p_away": round(1.0 - p_ai, 4),
        "ai_fair_odds_home": ai_1c.get("fair_odds_home"),
        "ai_fair_odds_away": ai_1c.get("fair_odds_away"),
        "ai_top_exact": top_ai,
        "ai_top_exact_prob": ai_1c.get("top_exact_prob"),
        "factors_count": len(rec.get("factors_accepted") or []),
        "sources_count": len(rec.get("sources") or []),
        "headline_pl": str(rec.get("headline_pl") or "")[:150],
        "generated_at_utc": rec.get("generated_at_utc"),
    }


def build_compact_bundle_insight(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Keep static/bundle.json lightweight while preserving all fields needed by OLED UI & static_engine.js."""
    return {
        "match_id": rec["match_id"],
        "generated_at_utc": rec.get("generated_at_utc"),
        "kickoff_utc": rec.get("kickoff_utc"),
        "status": rec.get("status", "ok"),
        "grounding_mode": rec.get("grounding_mode", "rss_only"),
        "model_name": rec.get("model_name", ""),
        "confidence": rec.get("confidence", "medium"),
        "ai_lambda_applied": rec.get("ai_lambda_applied", 1.0),
        "effective_delta_logit": round(float(rec.get("effective_delta_logit", 0.0)), 4),
        "delta_hca_logit": round(float(rec.get("delta_hca_logit", 0.0)), 4),
        "delta_rd": round(float(rec.get("delta_rd", 0.0)), 2),
        "home_absent_tags": list(rec.get("home_absent_tags") or []),
        "away_absent_tags": list(rec.get("away_absent_tags") or []),
        "context_delta_logit": round(float(rec.get("context_delta_logit", 0.0)), 4),
        "headline_pl": str(rec.get("headline_pl") or "")[:180],
        "match_flow_pl": str(rec.get("match_flow_pl") or "")[:600],
        "reasoning_pl": str(rec.get("reasoning_pl") or "")[:650],
        "watch_before_whistle_pl": str(rec.get("watch_before_whistle_pl") or "")[:240],
        "factors_accepted": list(rec.get("factors_accepted") or [])[:6],
        "sources": [
            {
                "id": s.get("id", ""),
                "title": str(s.get("title") or "")[:110],
                "url": s.get("url", ""),
                "domain": s.get("domain", ""),
                "published_at_utc": s.get("published_at_utc"),
                "source_tier": s.get("source_tier", "tier2"),
            }
            for s in (rec.get("sources") or [])[:5]
        ],
        "warnings": list(rec.get("warnings") or [])[:4],
        "raw_1c": rec.get("raw_1c") or {},
        "ai_1c": rec.get("ai_1c") or {},
    }


def _exact_rps_single(p_exact: List[float], actual_idx: int) -> float:
    p_arr = np.asarray(p_exact, dtype=np.float64)
    cdf_p = np.cumsum(p_arr)[:-1]
    y_oh = np.zeros(6, dtype=np.float64)
    y_oh[actual_idx] = 1.0
    cdf_y = np.cumsum(y_oh)[:-1]
    return float(np.sum((cdf_p - cdf_y) ** 2) / 5.0)


def _extract_exact_vec(snap: Dict[str, Any]) -> Optional[List[float]]:
    ex = snap.get("exact_scores")
    if isinstance(ex, list) and len(ex) == 6:
        return [float(x["prob"]) for x in ex]
    if all(k in snap for k in ("p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3")):
        return [float(snap[k]) for k in ("p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3")]
    return None


# Exact one-sided 95% Student's t critical values t_{df, 0.95} (for 90% two-sided CI)
_STUDENT_T_95_TABLE: Dict[int, float] = {
    1: 6.3138, 2: 2.9200, 3: 2.3534, 4: 2.1318, 5: 2.0150,
    6: 1.9432, 7: 1.8946, 8: 1.8595, 9: 1.8331, 10: 1.8125,
    11: 1.7959, 12: 1.7823, 13: 1.7709, 14: 1.7613, 15: 1.7531,
    16: 1.7459, 17: 1.7396, 18: 1.7341, 19: 1.7291, 20: 1.7247,
    21: 1.7207, 22: 1.7171, 23: 1.7139, 24: 1.7109, 25: 1.7081,
    26: 1.7056, 27: 1.7033, 28: 1.7011, 29: 1.6991, 30: 1.6973,
}


def _student_t_95(df: int) -> float:
    """Exact t_{df, 0.95} critical value (Cornish-Fisher expansion for df > 30, zero external deps)."""
    d = max(1, int(df))
    if d in _STUDENT_T_95_TABLE:
        return _STUDENT_T_95_TABLE[d]
    z = 1.6448536269514722
    g1 = (z**3 + z) / 4.0
    g2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / 96.0
    return float(z + g1 / d + g2 / (d * d))


def _summarize_cohort(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "raw_winner_acc_pct": None,
            "ai_winner_acc_pct": None,
            "raw_top1_pct": None,
            "ai_top1_pct": None,
            "raw_top2_pct": None,
            "ai_top2_pct": None,
            "raw_log_loss": None,
            "ai_log_loss": None,
            "delta_log_loss": None,
            "raw_brier": None,
            "ai_brier": None,
            "delta_brier": None,
            "raw_rps": None,
            "ai_rps": None,
            "delta_rps": None,
            "ll_improved_count": 0,
            "catastrophic_misses": 0,
            "ci90_low": None,
            "ci90_high": None,
        }

    raw_win = sum(1 for r in rows if r["raw_win_hit"])
    ai_win = sum(1 for r in rows if r["ai_win_hit"])
    raw_t1 = sum(1 for r in rows if r["raw_top1_hit"])
    ai_t1 = sum(1 for r in rows if r["ai_top1_hit"])
    raw_t2 = sum(1 for r in rows if r["raw_top2_hit"])
    ai_t2 = sum(1 for r in rows if r["ai_top2_hit"])

    raw_ll = float(np.mean([r["raw_ll"] for r in rows]))
    ai_ll = float(np.mean([r["ai_ll"] for r in rows]))
    diffs = np.array([r["ai_ll"] - r["raw_ll"] for r in rows], dtype=np.float64)
    mean_d = float(np.mean(diffs))
    se_d = float(np.std(diffs, ddof=1) / math.sqrt(n)) if n >= 2 else 0.0

    raw_br = float(np.mean([r["raw_brier"] for r in rows]))
    ai_br = float(np.mean([r["ai_brier"] for r in rows]))
    raw_rps = float(np.mean([r["raw_rps"] for r in rows]))
    ai_rps = float(np.mean([r["ai_rps"] for r in rows]))

    t_crit = _student_t_95(n - 1) if n >= 2 else 0.0
    return {
        "n": n,
        "raw_winner_acc_pct": round(100.0 * raw_win / n, 1),
        "ai_winner_acc_pct": round(100.0 * ai_win / n, 1),
        "raw_top1_pct": round(100.0 * raw_t1 / n, 1),
        "ai_top1_pct": round(100.0 * ai_t1 / n, 1),
        "raw_top2_pct": round(100.0 * raw_t2 / n, 1),
        "ai_top2_pct": round(100.0 * ai_t2 / n, 1),
        "raw_log_loss": round(raw_ll, 4),
        "ai_log_loss": round(ai_ll, 4),
        "delta_log_loss": round(mean_d, 4),
        "raw_brier": round(raw_br, 4),
        "ai_brier": round(ai_br, 4),
        "delta_brier": round(ai_br - raw_br, 4),
        "raw_rps": round(raw_rps, 4),
        "ai_rps": round(ai_rps, 4),
        "delta_rps": round(ai_rps - raw_rps, 4),
        "ll_improved_count": int(sum(1 for d in diffs if d < -1e-6)),
        "catastrophic_misses": int(sum(1 for d in diffs if d > 0.35)),
        "ci90_low": round(mean_d - t_crit * se_d, 4) if n >= 2 else None,
        "ci90_high": round(mean_d + t_crit * se_d, 4) if n >= 2 else None,
        "t_crit_95": round(t_crit, 4) if n >= 2 else None,
        "power_sufficient": bool(n >= 40),
    }


def evaluate_paired_ai_ab(
    played_df: pd.DataFrame,
    insights_by_id: Dict[str, Dict[str, Any]],
    cal_state: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, str]]:
    """
    Strictly paired pre-match A/B evaluation (`Raw 1C` vs `AI + 1C`) on finished 2026-27 matches.
    Also evaluates Yellow Alert (Auto-Shrink) & Red Alert (Hard Kill-Switch).
    Returns `(ab_report, updated_cal_state, per_match_ai_tag)`.
    """
    state = dict(DEFAULT_CALIBRATION_STATE)
    if cal_state:
        state.update(cal_state)

    p26 = played_df.loc[played_df["season"] == "2026-27"].sort_values(["date", "match_id"])
    paired_all: List[Dict[str, Any]] = []
    paired_nonzero: List[Dict[str, Any]] = []
    paired_hard: List[Dict[str, Any]] = []
    paired_soft: List[Dict[str, Any]] = []
    per_match_tag: Dict[str, str] = {}

    for r in p26.itertuples(index=False):
        mid = str(r.match_id)
        rec = insights_by_id.get(mid)
        if not rec or not rec.get("eligible_for_ab"):
            continue
        locked_dt = parse_iso_utc(rec.get("pre_match_locked_at_utc"))
        kickoff_dt = parse_iso_utc(rec.get("kickoff_utc"))
        if locked_dt is None or kickoff_dt is None:
            continue
        if (kickoff_dt - locked_dt).total_seconds() < PRE_MATCH_LOCK_MINUTES * 60 - 1:
            continue

        raw_snap = rec.get("raw_1c") or {}
        is_shadow_rec = (
            str(rec.get("calibration_mode_used") or "") == "shadow"
            or (float(rec.get("ai_lambda_applied", 1.0)) <= 1e-6 and bool(rec.get("shadow_ai_1c")))
            or state.get("mode") == "shadow"
        )
        if is_shadow_rec and rec.get("shadow_ai_1c"):
            ai_snap = rec["shadow_ai_1c"]
        else:
            ai_snap = rec.get("ai_1c") or rec.get("shadow_ai_1c") or raw_snap
        if "p_home" not in raw_snap or "p_home" not in ai_snap:
            continue

        p_raw = max(1e-6, min(1.0 - 1e-6, float(raw_snap["p_home"])))
        p_ai = max(1e-6, min(1.0 - 1e-6, float(ai_snap["p_home"])))
        y_h = int(r.y_home)
        y_ex = int(r.y_exact_idx)

        raw_ll = -(y_h * math.log(p_raw) + (1 - y_h) * math.log(1.0 - p_raw))
        ai_ll = -(y_h * math.log(p_ai) + (1 - y_h) * math.log(1.0 - p_ai))
        raw_brier = (p_raw - y_h) ** 2
        ai_brier = (p_ai - y_h) ** 2

        ex_raw = _extract_exact_vec(raw_snap) or [1 / 6] * 6
        ex_ai = _extract_exact_vec(ai_snap) or ex_raw
        ord_raw = list(np.argsort(-np.asarray(ex_raw)))
        ord_ai = list(np.argsort(-np.asarray(ex_ai)))

        eff_dl = float(rec.get("effective_delta_logit", 0.0))
        lam_applied = float(rec.get("ai_lambda_applied", 1.0))
        sh_dl = rec.get("shadow_delta_logit")
        if sh_dl is not None:
            unshrunk_dl = float(sh_dl)
        elif abs(eff_dl) > 1e-6 and lam_applied > 0.05:
            unshrunk_dl = eff_dl / lam_applied
        else:
            unshrunk_dl = float(rec.get("raw_delta_logit", eff_dl))

        row_eval = {
            "match_id": mid,
            "date": str(r.date),
            "p_raw": p_raw,
            "y_home": y_h,
            "raw_win_hit": (p_raw >= 0.5) == bool(y_h),
            "ai_win_hit": (p_ai >= 0.5) == bool(y_h),
            "raw_top1_hit": ord_raw[0] == y_ex,
            "ai_top1_hit": ord_ai[0] == y_ex,
            "raw_top2_hit": y_ex in ord_raw[:2],
            "ai_top2_hit": y_ex in ord_ai[:2],
            "raw_ll": raw_ll,
            "ai_ll": ai_ll,
            "raw_brier": raw_brier,
            "ai_brier": ai_brier,
            "raw_rps": _exact_rps_single(ex_raw, y_ex),
            "ai_rps": _exact_rps_single(ex_ai, y_ex),
            "delta_logit": eff_dl,
            "unshrunk_delta_logit": unshrunk_dl,
        }
        paired_all.append(row_eval)

        if abs(p_ai - p_raw) < 1e-4:
            per_match_tag[mid] = "eq"
        elif ai_ll < raw_ll - 1e-4:
            per_match_tag[mid] = "gain"
        else:
            per_match_tag[mid] = "drop"

        if abs(unshrunk_dl) > 1e-6 or abs(eff_dl) > 1e-6 or abs(p_ai - p_raw) > 1e-4:
            paired_nonzero.append(row_eval)
            facs = rec.get("factors_accepted") or []
            has_hard = any(f.get("category") in ("injury_absence", "venue_hca_change") for f in facs)
            if has_hard:
                paired_hard.append(row_eval)
            else:
                paired_soft.append(row_eval)

    sum_all = _summarize_cohort(paired_all)
    sum_nz = _summarize_cohort(paired_nonzero)
    sum_hard = _summarize_cohort(paired_hard)
    sum_soft = _summarize_cohort(paired_soft)

    # Evaluate Kill-Switch / Auto-Shrink on paired_nonzero AND separately on Hard vs Soft buckets
    n_nz = sum_nz["n"]
    d_ll = sum_nz["delta_log_loss"]
    d_br = sum_nz["delta_brier"]
    cat_misses = sum_nz["catastrophic_misses"]
    ci_lo = sum_nz["ci90_low"]

    state["last_ab_n_nonzero"] = n_nz
    state["last_ab_delta_ll"] = d_ll

    # Compute continuous Empirical-Bayes MAP calibration telemetry BEFORE state update
    map_tel = estimate_map_ai_lambdas(paired_hard, paired_soft)

    # Separate bucket guardrails + Stage-11 closed-loop Empirical-Bayes MAP update (when n >= 5)
    for bucket_name, b_sum, lam_key, mode_key, map_key in (
        ("hard", sum_hard, "active_lambda_hard", "mode_hard", "map_lambda_hard"),
        ("soft", sum_soft, "active_lambda_soft", "mode_soft", "map_lambda_soft"),
    ):
        bn = b_sum["n"]
        bd_ll = b_sum["delta_log_loss"]
        b_ci = b_sum["ci90_low"]
        b_cat = b_sum["catastrophic_misses"]
        if state.get(mode_key) == "shadow":
            # Auto-recovery from shadow when rolling shadow A/B proves genuine LL improvement
            if bn >= 8 and bd_ll is not None and bd_ll < -0.005 and b_cat == 0:
                state[mode_key] = "active"
                state[lam_key] = round(min(1.0, max(0.25, float(map_tel[map_key]))), 3)
        else:
            if bn >= 12 and (
                (bd_ll is not None and bd_ll > 0.020)
                or (b_ci is not None and b_ci > 0.0)
                or b_cat >= 2
            ):
                state[mode_key] = "shadow"
                state[lam_key] = 0.0
            elif bn >= 8 and (bd_ll is not None and bd_ll > 0.012):
                state[mode_key] = "yellow_alert"
                state[lam_key] = max(0.25, round(float(state.get(lam_key, 1.0)) * 0.5, 2))
            elif bn >= 5:
                # Active closed-loop MAP update (clamped [0.15, 1.0], fit on unshrunk delta_logit)
                state[lam_key] = round(min(1.0, max(0.15, float(map_tel[map_key]))), 3)

    if state.get("mode") == "shadow":
        if n_nz >= 8 and d_ll is not None and d_ll < -0.005 and cat_misses == 0:
            state["mode"] = "active"
            state["kill_switch_triggered"] = False
            state["active_lambda"] = round(
                min(1.0, max(0.35, 0.5 * (float(map_tel["map_lambda_hard"]) + float(map_tel["map_lambda_soft"])))),
                3,
            )
            state["active_lambda_hard"] = round(min(1.0, max(0.25, float(map_tel["map_lambda_hard"]))), 3)
            state["active_lambda_soft"] = round(min(1.0, max(0.20, float(map_tel["map_lambda_soft"]))), 3)
            state["mode_hard"] = "active"
            state["mode_soft"] = "active"
            state["kill_switch_reason"] = (
                f"AUTO-RECOVERY z Shadow (n={n_nz}, ΔLL={d_ll:+.4f}): przywrócono kalibrację MAP."
            )
    else:
        if n_nz >= 15 and (
            (d_ll is not None and d_ll > 0.025)
            or (ci_lo is not None and ci_lo > 0.0)
            or cat_misses >= 2
        ):
            state["mode"] = "shadow"
            state["active_lambda"] = 0.0
            state["active_lambda_hard"] = 0.0
            state["active_lambda_soft"] = 0.0
            state["mode_hard"] = "shadow"
            state["mode_soft"] = "shadow"
            state["kill_switch_triggered"] = True
            state["kill_switch_reason"] = (
                f"RED ALERT Kill-Switch (n={n_nz}, ΔLL={d_ll:+.4f}, katast.={cat_misses}): "
                "AI przełączone w tryb opisowy/Shadow."
            )
        elif n_nz >= 10 and (
            (d_ll is not None and d_ll > 0.015)
            or (d_br is not None and d_br > 0.008)
        ):
            state["mode"] = "yellow_alert"
            state["active_lambda"] = max(0.25, round(float(state.get("active_lambda", 1.0)) * 0.5, 2))
            state["kill_switch_reason"] = (
                f"YELLOW ALERT Auto-Shrink (n={n_nz}, ΔLL={d_ll:+.4f}): "
                f"redukcja shrinkage λ={state['active_lambda']}."
            )

    ab_report = {
        "n": sum_all["n"],
        "n_shifted": sum_nz["n"],
        "paired_all": sum_all,
        "paired_nonzero": sum_nz,
        "paired_hard": sum_hard,
        "paired_soft": sum_soft,
        "map_telemetry": map_tel,
        "calibration_state": state,
    }
    return ab_report, state, per_match_tag


def estimate_map_ai_lambdas(
    paired_hard: List[Dict[str, Any]],
    paired_soft: List[Dict[str, Any]],
    *,
    prior_n: float = 25.0,
    prior_hard: float = 0.85,
    prior_soft: float = 0.35,
) -> Dict[str, Any]:
    """
    Continuous Empirical-Bayes MAP calibration for AI overlay weights (lambda_hard, lambda_soft).
    Avoids noisy step-function jumps on small samples by shrinking toward domain priors (`prior_n=25`).
    """
    def _fit_one(rows: List[Dict[str, Any]], prior: float) -> float:
        if not rows:
            return round(float(prior), 3)
        z_raw = np.array(
            [math.log(max(1e-6, min(1 - 1e-6, r["p_raw"])) / (1.0 - max(1e-6, min(1 - 1e-6, r["p_raw"])))) for r in rows],
            dtype=np.float64,
        )
        d_raw = np.array(
            [float(r.get("unshrunk_delta_logit", r.get("delta_logit", 0.0))) for r in rows],
            dtype=np.float64,
        )
        y = np.array([float(r.get("y_home", 0.0)) for r in rows], dtype=np.float64)
        # 1D grid search over [0.0, 1.2] in 0.025 increments (strictly convex, zero extra deps)
        best_lam = float(prior)
        best_loss = float("inf")
        for lam in np.linspace(0.0, 1.2, 49):
            z = z_raw + lam * d_raw
            nll = float(np.sum(np.logaddexp(0.0, z) - y * z))
            pen = 0.5 * float(prior_n) * ((lam - float(prior)) ** 2) * 0.25
            loss = nll + pen
            if loss < best_loss:
                best_loss = loss
                best_lam = float(lam)
        return round(best_lam, 3)

    return {
        "n_hard": len(paired_hard),
        "n_soft": len(paired_soft),
        "prior_n": float(prior_n),
        "map_lambda_hard": _fit_one(paired_hard, prior_hard),
        "map_lambda_soft": _fit_one(paired_soft, prior_soft),
    }
