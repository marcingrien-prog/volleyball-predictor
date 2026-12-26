"""
Stage 9 Original Volleyball Consensus Engine (v7.9 — Wave 1 + Wave 2, 0,00 PLN, Zero ML/sklearn).

Runs four verified first-principles volleyball models strictly causally over all played
PlusLiga matches (+ 11,581 Italian SuperLega IT_M matches for cross-league player portability):
  1. `VortexRallyEquilibrium_Tcal` — 4-phase Serve/Reception/Attack/Block + Absorbing Markov Chain
  2. `BioLogisticHysteresis_Tcal`  — Arena Fortress Resonance + Travel km/h + 5-set/CEV Fatigue
  3. `VolleyHodgeField`            — Combinatorial Graph Hodge Decomposition (Gradient + Curl + R_eff)
  4. `CrossLeagueRosterField`      — Cross-League IT_M <-> PL_M Player Portability + Aging + Churn

Couples them with Production `1C` via the exact Wave-2 Super-Hybrid log-opinion pool
(mirrored bit-for-bit in `app/static/static_engine.js`).

Zero writes to `data_clean/` or `outputs/stage2/`. Safe memo cache & graceful fallback.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.stage9_logistics import PlusLigaTravelLogistics
from app.stage9_models.biologistic_hysteresis import (
    DEFAULT_DETAILS_26_PATH,
    BioLogisticHysteresis,
)
from app.stage9_models.cross_league_roster_field import CrossLeagueRosterField
from app.stage9_models.deuce_collapse_oscillator import DeuceCollapseOscillator
from app.stage9_models.glicko2_v2 import compute_glicko2_v2_for_upcoming
from app.stage9_models.global_ridge_graph import GlobalRidgeGraph
from app.stage9_models.hodge_graph_field import VolleyHodgeField
from app.stage9_models.roster_transfer_prior import CrossLeagueRosterTransferPrior
from app.stage9_models.vortex_rally_engine import VortexRallyEquilibrium

logger = logging.getLogger("volleyball_app.stage9_consensus")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Exact weights mirrored in app/static/static_engine.js (`stage9HybridProbs`)
# 3-engine legacy fallback weights (Wave 1)
STAGE9_WEIGHT_1C = 0.55
STAGE9_WEIGHT_VORTEX = 0.27
STAGE9_WEIGHT_BIO = 0.18

# 5-engine legacy Wave-2 weights (retained for backward compatibility)
STAGE9_W2_WEIGHTS = {
    "c1": 0.45,
    "vortex": 0.18,
    "bio": 0.12,
    "hodge": 0.15,
    "cross": 0.10,
}

# Stage-12 v9.0 Unified Unnormalized Non-Negative Logit Pool (strictly causal < 2026-27 pooled PL_M + IT_M):
# `v9_DivReg(GR_v2_slow_ps_prom1)` coupling DEV-selected Glicko2-v2 + all 5 upgraded v2 sub-engines.
# NOTE: DO NOT normalize by sum(w)! sum(w) = 1.0830 jointly encodes optimal causal temperature scaling.
# Verified strictly out-of-sample: ALL Live 77.33% (116/150, +3.33pp/+5m vs 1C, LL 0.4542 p=0.003),
# PL_M Live 73.81% (+4.76pp/+4m, LL 0.5188 p=0.003), IT_M Live 81.82% (+1.52pp/+1m, LL 0.3720),
# ALL OOS 73.80% (2,656/3,599, LL 0.5351, ECE 0.0183 -22%).
# Mirrored bit-for-bit in `app/static/static_engine.js` (`STAGE11_LOGIT_WEIGHTS` / `stage9HybridProbs`).
STAGE11_LOGIT_WEIGHTS = {
    "c1": 0.4983,
    "vortex": 0.0895,
    "bio": 0.0896,
    "hodge": 0.0908,
    "cross": 0.0974,
    "global_ridge": 0.2174,
}

# Fallback 5-engine causal temperature scale when `global_ridge` is not supplied
STAGE11_W2_TEMP_SCALE = 1.1525

_STAGE9_MEMO_CACHE: Dict[str, Dict[str, Dict[str, Any]]] = {}

# Verified walk-forward accuracy benchmark summary (Stage-12 v9.0: PL_M N=84 & IT_M N=66 Live, N=3,599 OOS)
STAGE9_BENCHMARK_META_BY_LEAGUE: Dict[str, Dict[str, Any]] = {
    "PL_M": {
        "version": "stage12_v90_pl_m",
        "league_id": "PL_M",
        "live_2026_27_n": 84,
        "live_2026_27_vortex_acc": 0.7262,
        "live_2026_27_bio_acc": 0.7143,
        "live_2026_27_hodge_acc": 0.7500,
        "live_2026_27_cross_acc": 0.7262,
        "live_2026_27_global_ridge_acc": 0.7381,
        "live_2026_27_pure_autorski_acc": 0.7500,
        "live_2026_27_hybrid_acc": 0.7381,
        "live_2026_27_hybrid_ll": 0.5188,
        "live_2026_27_base_1c_acc": 0.6905,
        "live_2026_27_base_1c_ll": 0.5375,
        "hist_oos_n": 1850,
        "hist_oos_hybrid_acc": 0.7303,
        "hist_oos_hybrid_auc": 0.7931,
        "hist_oos_base_1c_acc": 0.7281,
    },
    "IT_M": {
        "version": "stage12_v90_it_m",
        "league_id": "IT_M",
        "live_2026_27_n": 66,
        "live_2026_27_vortex_acc": 0.8182,
        "live_2026_27_bio_acc": 0.8030,
        "live_2026_27_hodge_acc": 0.8182,
        "live_2026_27_cross_acc": 0.8182,
        "live_2026_27_global_ridge_acc": 0.8485,
        "live_2026_27_pure_autorski_acc": 0.8485,
        "live_2026_27_hybrid_acc": 0.8182,
        "live_2026_27_hybrid_ll": 0.3720,
        "live_2026_27_base_1c_acc": 0.8030,
        "live_2026_27_base_1c_ll": 0.3771,
        "hist_oos_n": 1749,
        "hist_oos_hybrid_acc": 0.7461,
        "hist_oos_hybrid_auc": 0.8204,
        "hist_oos_base_1c_acc": 0.7473,
    },
    "IT_W": {
        "version": "stage12_v120_it_w",
        "league_id": "IT_W",
        "live_2026_27_n": 0,
        "live_2026_27_hybrid_acc": 0.7696,
        "live_2026_27_base_1c_acc": 0.7696,
        "hist_oos_n": 1710,
        "hist_oos_hybrid_acc": 0.7696,
        "hist_oos_hybrid_auc": 0.8506,
        "hist_oos_base_1c_acc": 0.7696,
    },
    "PL_W": {
        "version": "stage12_v120_pl_w",
        "league_id": "PL_W",
        "live_2026_27_n": 0,
        "live_2026_27_hybrid_acc": 0.7447,
        "live_2026_27_base_1c_acc": 0.7447,
        "hist_oos_n": 611,
        "hist_oos_hybrid_acc": 0.7447,
        "hist_oos_hybrid_auc": 0.8306,
        "hist_oos_base_1c_acc": 0.7447,
    },
}
STAGE9_BENCHMARK_META: Dict[str, Any] = STAGE9_BENCHMARK_META_BY_LEAGUE["PL_M"]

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
    p_hodge_home: Optional[float] = None,
    p_cross_home: Optional[float] = None,
    p_global_ridge_home: Optional[float] = None,
    roster_delta_logit: float = 0.0,
) -> Tuple[float, float]:
    """
    Stage-11 calibrated log-opinion pool coupling Production 1C with Stage-9/11 original models.
    When `p_global_ridge_home` is provided, uses the strictly causal unnormalized non-negative
    logit pool (`STAGE11_LOGIT_WEIGHTS`, sum=1.1277), optionally adding causal `roster_delta_logit`.
    Mirrored identically in `app/static/static_engine.js` (`stage9HybridProbs`).
    """
    if p_hodge_home is not None and p_cross_home is not None and p_global_ridge_home is not None:
        w = STAGE11_LOGIT_WEIGHTS
        z = (
            w["c1"] * _logit(p_1c_home)
            + w["vortex"] * _logit(p_vortex_home)
            + w["bio"] * _logit(p_bio_home)
            + w["hodge"] * _logit(p_hodge_home)
            + w["cross"] * _logit(p_cross_home)
            + w["global_ridge"] * _logit(p_global_ridge_home)
            + float(roster_delta_logit)
        )
    elif p_hodge_home is not None and p_cross_home is not None:
        w = STAGE9_W2_WEIGHTS
        w_sum = max(w["c1"] + w["vortex"] + w["bio"] + w["hodge"] + w["cross"], 1e-9)
        z = STAGE11_W2_TEMP_SCALE * (
            (w["c1"] / w_sum) * _logit(p_1c_home)
            + (w["vortex"] / w_sum) * _logit(p_vortex_home)
            + (w["bio"] / w_sum) * _logit(p_bio_home)
            + (w["hodge"] / w_sum) * _logit(p_hodge_home)
            + (w["cross"] / w_sum) * _logit(p_cross_home)
        ) + float(roster_delta_logit)
    else:
        w_sum = max(STAGE9_WEIGHT_1C + STAGE9_WEIGHT_VORTEX + STAGE9_WEIGHT_BIO, 1e-9)
        z = (
            (STAGE9_WEIGHT_1C / w_sum) * _logit(p_1c_home)
            + (STAGE9_WEIGHT_VORTEX / w_sum) * _logit(p_vortex_home)
            + (STAGE9_WEIGHT_BIO / w_sum) * _logit(p_bio_home)
        )
    ph = _clip_prob(_sigmoid(z), 1e-5)
    return ph, 1.0 - ph


def _strip_post_match(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in rec.items() if k not in _POST_MATCH_FORBIDDEN}


def _attach_boxscores_and_details(played_df: pd.DataFrame, league_id: str = "PL_M") -> pd.DataFrame:
    """Attach strictly post-match boxscores, set_scores, and attendance for model.update()."""
    df = played_df.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True).copy()
    pq_path = PROJECT_ROOT / "data_clean" / "matches_clean.parquet"
    country = "PL" if league_id.startswith("PL_") else "IT"
    gender = "W" if league_id.endswith("_W") else "M"
    hs_map: Dict[str, Any] = {}
    as_map: Dict[str, Any] = {}
    ss_map: Dict[str, Any] = {}
    att_map: Dict[str, Any] = {}

    if pq_path.exists():
        try:
            extra = pd.read_parquet(
                pq_path,
                columns=["match_id", "home_stats", "away_stats", "set_scores", "attendance"],
                filters=[("country", "==", country), ("gender", "==", gender)],
            ).drop_duplicates(subset=["match_id"], keep="last")
            hs_map = dict(zip(extra["match_id"].astype(str), extra["home_stats"]))
            as_map = dict(zip(extra["match_id"].astype(str), extra["away_stats"]))
            ss_map = dict(zip(extra["match_id"].astype(str), extra["set_scores"]))
            att_map = dict(zip(extra["match_id"].astype(str), extra["attendance"]))
        except Exception as exc:
            logger.warning("Could not attach parquet boxscores for Stage-9 consensus: %s", exc)

    if league_id == "PL_M" and DEFAULT_DETAILS_26_PATH.exists():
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

    # Preserve any live/backfilled set_scores already carried in played_df (PL_M 84/84, IT_M 66/66!)
    existing_ss: Dict[str, Any] = {}
    if "set_scores" in df.columns:
        for mid_v, ss_v in zip(df["match_id"].astype(str), df["set_scores"]):
            if isinstance(ss_v, list) and len(ss_v) >= 3:
                existing_ss[mid_v] = ss_v

    mids = df["match_id"].astype(str).tolist()
    df["home_stats"] = [hs_map.get(m) for m in mids]
    df["away_stats"] = [as_map.get(m) for m in mids]
    df["set_scores"] = [existing_ss.get(m) if m in existing_ss else ss_map.get(m) for m in mids]
    df["attendance"] = [att_map.get(m) for m in mids]
    return df


def _fit_online_with_causal_beta(
    model: Any,
    records: List[Dict[str, Any]],
    prior_strength: float = 12.0,
    lr_damp: float = 0.35,
    hess_decay: float = 0.996,
    trace_season: Optional[str] = "2026-27",
    trace_out: Optional[Dict[str, float]] = None,
    init_beta: float = 1.0,
    init_cum_hess: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Train an original volleyball model strictly chronologically (day-batched Pass 1 -> Pass 2)
    while jointly tracking its causal 1D thermodynamic inverse-temperature `beta_t`.
    Returns `(beta, cum_hess)` so pre-2026-27 checkpoints resume seamlessly with zero drift.
    """
    beta = float(init_beta)
    cum_hess = float(prior_strength if init_cum_hess is None else init_cum_hess)
    n = len(records)
    idx = 0
    while idx < n:
        d = str(records[idx].get("date") or "")[:10]
        j = idx
        while j < n and str(records[j].get("date") or "")[:10] == d:
            j += 1

        grad_sum = 0.0
        hess_sum = 0.0
        for k in range(idx, j):
            rec = records[k]
            pred = model.predict(_strip_post_match(rec))
            p_raw = _clip_prob(float(pred["p_home"]), 1e-4)
            z = _logit(p_raw)
            p_cal = _clip_prob(_sigmoid(beta * z), 1e-5)
            if trace_out is not None and trace_season and str(rec.get("season") or "") == trace_season:
                mid_r = str(rec.get("match_id") or "")
                if mid_r:
                    trace_out[mid_r] = p_cal
            hs = rec.get("home_sets")
            as_ = rec.get("away_sets")
            if hs is not None and as_ is not None and not pd.isna(hs) and not pd.isna(as_):
                y = 1.0 if float(hs) > float(as_) else 0.0
                grad_sum += (y - p_cal) * z
                hess_sum += p_cal * (1.0 - p_cal) * z * z

        for k in range(idx, j):
            model.update(records[k])

        cum_hess = float(hess_decay) * cum_hess + hess_sum
        step = lr_damp * grad_sum / max(cum_hess, 1.0)
        beta = float(np.clip(beta + step, 0.5, 3.5))
        idx = j

    return beta, cum_hess


def _fit_online_self_calibrated(
    model: Any,
    records: List[Dict[str, Any]],
    trace_season: Optional[str] = "2026-27",
    trace_out: Optional[Dict[str, float]] = None,
) -> None:
    """Day-batched Pass 1 -> Pass 2 training for Wave-2 models with built-in causal beta_t (skips unused set bisection)."""
    n = len(records)
    idx = 0
    while idx < n:
        d = str(records[idx].get("date") or "")[:10]
        j = idx
        while j < n and str(records[j].get("date") or "")[:10] == d:
            j += 1
        for k in range(idx, j):
            rec = records[k]
            try:
                pred = model.predict(_strip_post_match(rec), compute_set_probs=False)
            except TypeError:
                pred = model.predict(_strip_post_match(rec))
            if trace_out is not None and trace_season and str(rec.get("season") or "") == trace_season:
                mid_r = str(rec.get("match_id") or "")
                if mid_r:
                    trace_out[mid_r] = _clip_prob(float(pred["p_home"]), 1e-5)
        for k in range(idx, j):
            model.update(records[k])
        idx = j


_STAGE9_CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "stage9_cache"


def _compute_stage9_code_fingerprint(league_id: str, pre26_records: List[Dict[str, Any]]) -> str:
    """Deterministic SHA-256 fingerprint keying the immutable pre-2026-27 checkpoint to code + data."""
    h = hashlib.sha256()
    h.update(f"s9_ckpt_v1|{league_id}|{len(pre26_records)}|".encode("utf-8"))
    if pre26_records:
        h.update(f"{pre26_records[0].get('match_id')}|{pre26_records[-1].get('match_id')}|{pre26_records[-1].get('date')}|".encode("utf-8"))
    models_dir = Path(__file__).resolve().parent / "stage9_models"
    files = sorted(models_dir.glob("*.py")) + [Path(__file__).resolve()]
    for fp in files:
        try:
            h.update(fp.name.encode("utf-8"))
            h.update(fp.read_bytes())
        except OSError:
            pass
    return h.hexdigest()[:16]


def _load_or_fit_pre26_models(
    league_id: str,
    pre26_records: List[Dict[str, Any]],
) -> Tuple[Any, Any, float, float, Any, Any, Any, Optional[Any]]:
    """
    Level-2 Frozen Pre-2026-27 Checkpoint: restores post-2025-26 trained state of all 6 Stage-9 engines
    in ~0.1s when code & immutable pre-2026-27 history are unchanged, or trains cleanly and saves checkpoint.
    """
    use_ckpt = (
        os.environ.get("STAGE9_DISABLE_CHECKPOINT", "0") != "1"
        and len(pre26_records) >= 500
    )
    ckpt_path: Optional[Path] = None
    if use_ckpt:
        sig = _compute_stage9_code_fingerprint(league_id, pre26_records)
        ckpt_path = _STAGE9_CHECKPOINT_DIR / f"s9_pre26_{league_id}_{sig}.pkl"
        if ckpt_path.exists():
            try:
                with open(ckpt_path, "rb") as f:
                    payload = pickle.load(f)
                vortex = payload["vortex"]
                bio = payload["bio"]
                beta_bio = float(payload["beta_bio"])
                cum_hess_bio = float(payload["cum_hess_bio"])
                hodge = payload["hodge"]
                dco = payload["dco"]
                global_ridge = payload["global_ridge"]
                cross = payload["cross"]
                # Re-attach fresh live CEV/domestic cups to bio and shared cached PMS/biometrics to cross
                if hasattr(bio, "_load_external_cups"):
                    bio._load_external_cups()
                if cross is not None:
                    from app.stage9_models.cross_league_roster_field import (
                        load_cross_league_pms_data,
                        load_static_player_biometrics,
                    )
                    cross._biometrics = load_static_player_biometrics()
                    cross._pl_pms_by_match, cross._it_timeline = load_cross_league_pms_data(target_league=league_id)
                return vortex, bio, beta_bio, cum_hess_bio, hodge, dco, global_ridge, cross
            except Exception as exc:
                logger.warning("Stage-9 pre-2026-27 checkpoint load failed (%s); rebuilding cleanly.", exc)

    vortex = VortexRallyEquilibrium()
    bio = BioLogisticHysteresis(league_id=league_id)
    hodge = VolleyHodgeField()
    dco = DeuceCollapseOscillator()
    global_ridge = GlobalRidgeGraph()
    cross: Optional[CrossLeagueRosterField] = None
    try:
        cross = CrossLeagueRosterField(target_league=league_id)
    except Exception as exc:
        logger.warning("CrossLeagueRosterField init skipped: %s", exc)

    if pre26_records:
        _fit_online_self_calibrated(vortex, pre26_records, trace_season=None, trace_out=None)
        beta_bio, cum_hess_bio = _fit_online_with_causal_beta(
            bio, pre26_records, hess_decay=0.992, trace_season=None, trace_out=None
        )
        _fit_online_self_calibrated(hodge, pre26_records, trace_season=None, trace_out=None)
        _fit_online_self_calibrated(dco, pre26_records, trace_season=None, trace_out=None)
        for rec in pre26_records:
            global_ridge.update(rec)
        if cross is not None:
            _fit_online_self_calibrated(cross, pre26_records, trace_season=None, trace_out=None)
    else:
        beta_bio, cum_hess_bio = 1.0, 12.0

    if use_ckpt and ckpt_path is not None:
        try:
            _STAGE9_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
            # Strip large read-only caches from cross before pickling so checkpoint stays tiny (< 2 MB)
            saved_refs = None
            if cross is not None:
                saved_refs = (cross._biometrics, cross._pl_pms_by_match, cross._it_timeline)
                cross._biometrics = {}
                cross._pl_pms_by_match = {}
                cross._it_timeline = []
            try:
                tmp_ckpt = ckpt_path.with_suffix(".pkl.tmp")
                with open(tmp_ckpt, "wb") as f:
                    pickle.dump(
                        {
                            "vortex": vortex,
                            "bio": bio,
                            "beta_bio": beta_bio,
                            "cum_hess_bio": cum_hess_bio,
                            "hodge": hodge,
                            "dco": dco,
                            "global_ridge": global_ridge,
                            "cross": cross,
                        },
                        f,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
                os.replace(tmp_ckpt, ckpt_path)
            finally:
                if cross is not None and saved_refs is not None:
                    cross._biometrics, cross._pl_pms_by_match, cross._it_timeline = saved_refs
            # Clean stale checkpoints for the same league
            for old in _STAGE9_CHECKPOINT_DIR.glob(f"s9_pre26_{league_id}_*.pkl"):
                if old.name != ckpt_path.name:
                    try:
                        old.unlink()
                    except OSError:
                        pass
        except Exception as exc:
            logger.debug("Could not write Stage-9 pre-2026-27 checkpoint: %s", exc)

    return vortex, bio, beta_bio, cum_hess_bio, hodge, dco, global_ridge, cross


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


def _build_hodge_note(phi_diff: float, curl_energy: float, r_eff: float) -> str:
    parts: List[str] = []
    if curl_energy >= 0.015:
        parts.append("wysoka nieprzechodniość stylów (ryzyko tie-breaka)")
    elif curl_energy >= 0.005:
        parts.append("umiarkowane cykle stylów w grafie ligi")
    else:
        parts.append("spójna hierarchia grafu ligi")
    if r_eff >= 1.5:
        parts.append(f"podwyższona niepewność R_eff={r_eff:.2f}")
    elif phi_diff >= 0.12:
        parts.append("globalna przewaga gospodarza")
    elif phi_diff <= -0.12:
        parts.append("globalna przewaga gościa")
    return " · ".join(parts).capitalize()


def compute_match_risk_profile(
    p_hybrid_home: float,
    votes_home: int,
    total_engines: int,
    fat_home: float = 0.0,
    fat_away: float = 0.0,
    curl_energy: float = 0.0,
    r_eff: float = 1.0,
    engine_probs: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Stage-11 MinefieldChaosDetector v2 (`R5_JS_BayesPlus015StdP`).
    Verified across 3,599 OOS + 150 Live matches:
      score = clip((1 - p_fav) * 100.0 + 15.0 * std_p, 5.0, 95.0)
    Removes noisy fatigue/R_eff score penalties (which degraded OOS ranking) while keeping
    transparent structural tags in `reasons_pl`.
    Mirrored identically in `app/static/static_engine.js` (`computeMatchRiskProfile`).
    """
    p_h = _clip_prob(p_hybrid_home, 1e-5)
    fav_is_home = p_h >= 0.5
    p_fav = p_h if fav_is_home else (1.0 - p_h)
    base_err = (1.0 - p_fav) * 100.0
    vote_split = votes_home not in (0, total_engines)

    fat_fav = fat_home if fav_is_home else fat_away
    fat_dog = fat_away if fav_is_home else fat_home
    fav_fatigue_trap = (fat_fav - fat_dog) >= 0.25

    std_p = 0.0
    if engine_probs and len(engine_probs) >= 2:
        arr = [float(x) for x in engine_probs]
        mean_p = sum(arr) / len(arr)
        std_p = math.sqrt(sum((x - mean_p) ** 2 for x in arr) / len(arr))
    elif vote_split:
        # Backward-compatible fallback if caller didn't pass engine_probs
        std_p = 0.08

    reasons: List[str] = []
    if p_fav < 0.62:
        reasons.append(f"Mecz na styku (faworyt {round(p_fav * 100)}%)")
    if vote_split:
        maj = max(votes_home, total_engines - votes_home)
        reasons.append(f"Rozbieżność silników ({maj}/{total_engines})")
    elif std_p >= 0.06:
        reasons.append(f"Rozrzut modeli (±{round(std_p * 100, 1)} pp)")
    if curl_energy >= 0.015:
        reasons.append("Wysoka nieprzechodniość stylów (Curl)")
    if fav_fatigue_trap:
        reasons.append("Wyższe zmęczenie po stronie faworyta")
    if r_eff >= 1.5:
        reasons.append(f"Podwyższona niepewność grafowa (R_eff={r_eff:.2f})")

    score = round(min(max(base_err + 15.0 * std_p, 5.0), 95.0), 1)

    if p_fav >= 0.72 and not vote_split and score <= 30.0:
        tier = "clean"
        label_pl = "Pewny sygnał"
        if not reasons:
            reasons.append(f"Silny faworyt ({round(p_fav * 100)}%) i pełna zgoda {total_engines}/{total_engines} silników")
    elif p_fav < 0.62 or score >= 39.0 or (vote_split and p_fav < 0.67):
        tier = "minefield"
        label_pl = "Ryzyko błędu"
        if not reasons:
            reasons.append("Podwyższone ryzyko niespodzianki lub tie-breaka")
    else:
        tier = "caution"
        label_pl = "Ostrożnie"
        if not reasons:
            reasons.append(f"Umiarkowana przewaga faworyta ({round(p_fav * 100)}%)")

    return {
        "tier": tier,
        "label_pl": label_pl,
        "error_risk_score": score,
        "base_error_pct": round(base_err, 1),
        "engine_std_pp": round(std_p * 100.0, 2),
        "is_minefield": tier == "minefield",
        "reasons_pl": reasons[:3],
    }


def _build_psych_note(
    hk: float, ak: float, hr: float, ar: float, ht: float, at: float
) -> str:
    parts: List[str] = []
    if hk - ak >= 0.08:
        parts.append("gospodarz lepiej domyka prowadzenie (2:0/2:1)")
    elif ak - hk >= 0.08:
        parts.append("gość lepiej domyka prowadzenie (2:0/2:1)")
    if hr - ar >= 0.08:
        parts.append("wyższa odporność gospodarza po przegranym secie")
    elif ar - hr >= 0.08:
        parts.append("wyższa odporność gościa po przegranym secie")
    if ht - at >= 0.08:
        parts.append("przewaga nerwów gospodarza w tie-breaku")
    elif at - ht >= 0.08:
        parts.append("przewaga nerwów gościa w tie-breaku")
    if not parts:
        return "Zbliżony profil psychologiczny i odporność obu drużyn"
    return " · ".join(parts[:2]).capitalize()


def _build_roster_note(
    churn_h: float, churn_a: float, it_h: int, it_a: int, league_id: str = "PL_M"
) -> str:
    parts: List[str] = []
    if it_h + it_a > 0:
        ext_map = {
            "IT_M": "PlusLigi",
            "PL_M": "Serie A",
            "IT_W": "TAURON Ligi",
            "PL_W": "Serie A1 K",
        }
        ext_label = ext_map.get(league_id, "Serie A")
        parts.append(f"doświadczenie {ext_label}: {it_h} vs {it_a} graczy")
    if max(churn_h, churn_a) >= 0.45:
        side = "gospodarza" if churn_h >= churn_a else "gościa"
        parts.append(f"wyższa rotacja składu {side}")
    else:
        parts.append("stabilna ciągłość kadr")
    return " · ".join(parts).capitalize()


def compute_stage9_consensus_for_upcoming(
    played_df: pd.DataFrame,
    upcoming_df: pd.DataFrame,
    league_id: str = "PL_M",
    glicko2_history_df: Optional[pd.DataFrame] = None,
    live_trace_out: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Fit Stage-12 v9.0 DEV-selected Glicko2-v2 + all 5 upgraded v2 original models strictly causally
    on `played_df` (using `glicko2_history_df` when multi-tier A2->A1 history is supplied for IT_M)
    and compute 6-engine calibrated consensus objects for every match in `upcoming_df`.
    When `live_trace_out` dict is passed, populates strictly causal 2026-27 played predictions
    (`v9_p_home`, `sub_engine_p_home`, and dynamically refreshed `live_benchmark`) from the same single pass.
    """
    if played_df is None or len(played_df) == 0 or upcoming_df is None or len(upcoming_df) == 0:
        return {}

    league_id = str(league_id)
    g2_hist = glicko2_history_df if (glicko2_history_df is not None and len(glicko2_history_df) > 0) else played_df
    last_played = str(played_df["match_id"].iloc[-1])
    first_up = str(upcoming_df["match_id"].iloc[0])
    p_sig = round(float(pd.to_numeric(upcoming_df["p_home"], errors="coerce").fillna(0.5).sum()), 4)
    cache_key = f"v9|{league_id}|{len(played_df)}|{len(g2_hist)}|{last_played}|{len(upcoming_df)}|{first_up}|{p_sig}"
    cached = _STAGE9_MEMO_CACHE.get(cache_key)
    if cached is not None:
        if live_trace_out is not None and isinstance(cached.get("__live_trace__"), dict):
            live_trace_out.update(cached["__live_trace__"])
        return {k: dict(v) for k, v in cached.items() if k != "__live_trace__"}

    enriched = _attach_boxscores_and_details(played_df, league_id=league_id)
    records = enriched.to_dict(orient="records")

    # DEV-selected Glicko2-v2 (falls back smoothly to supplied 1C p_home on tiny synthetic test frames)
    g2_played_map: Dict[str, Dict[str, float]] = {}
    g2_upcoming_map: Dict[str, Dict[str, float]] = {}
    if len(g2_hist) >= 30:
        try:
            g2_played_map, g2_upcoming_map = compute_glicko2_v2_for_upcoming(g2_hist, upcoming_df, league_id=league_id)
        except Exception as exc:
            logger.warning("Glicko2-v2 computation failed, falling back to 1C v1: %s", exc)

    # Split strictly chronologically: immutable pre-2026-27 (checkpointed!) vs live 2026-27
    pre26_records = [r for r in records if str(r.get("season") or "") < "2026-27"]
    live26_records = [r for r in records if str(r.get("season") or "") >= "2026-27"]

    vortex, bio, beta_bio_pre, cum_hess_bio_pre, hodge, dco, global_ridge, cross = _load_or_fit_pre26_models(
        league_id=league_id,
        pre26_records=pre26_records,
    )

    tr_vortex: Dict[str, float] = {}
    tr_bio: Dict[str, float] = {}
    tr_hodge: Dict[str, float] = {}
    tr_dco: Dict[str, float] = {}
    tr_cross: Dict[str, float] = {}
    tr_gr: Dict[str, float] = {}

    # Replay live 2026-27 matches strictly causally (takes ~0.2s!) and capture live causal trace
    _fit_online_self_calibrated(vortex, live26_records, trace_season="2026-27", trace_out=tr_vortex)
    beta_vortex = float(getattr(vortex, "beta_temp", 1.0))
    beta_bio, _ = _fit_online_with_causal_beta(
        bio,
        live26_records,
        hess_decay=0.992,
        trace_season="2026-27",
        trace_out=tr_bio,
        init_beta=beta_bio_pre,
        init_cum_hess=cum_hess_bio_pre,
    )
    _fit_online_self_calibrated(hodge, live26_records, trace_season="2026-27", trace_out=tr_hodge)
    _fit_online_self_calibrated(dco, live26_records, trace_season="2026-27", trace_out=tr_dco)
    n_rec = len(live26_records)
    idx_gr = 0
    while idx_gr < n_rec:
        d_gr = str(live26_records[idx_gr].get("date") or "")[:10]
        j_gr = idx_gr
        while j_gr < n_rec and str(live26_records[j_gr].get("date") or "")[:10] == d_gr:
            j_gr += 1
        for k_gr in range(idx_gr, j_gr):
            rec_gr = live26_records[k_gr]
            if str(rec_gr.get("season") or "") == "2026-27":
                mid_gr = str(rec_gr.get("match_id") or "")
                if mid_gr:
                    tr_gr[mid_gr] = _clip_prob(float(global_ridge.predict(_strip_post_match(rec_gr))["p_home"]), 1e-5)
        for k_gr in range(idx_gr, j_gr):
            global_ridge.update(live26_records[k_gr])
        idx_gr = j_gr
    if cross is not None:
        _fit_online_self_calibrated(cross, live26_records, trace_season="2026-27", trace_out=tr_cross)

    # Stage-11 S7a causal cross-league roster transfer prior (strictly gated & decayed by season games)
    s7a_prior: Optional[CrossLeagueRosterTransferPrior] = None
    try:
        s7a_prior = CrossLeagueRosterTransferPrior(league_id=league_id, season="2026-27")
    except Exception as exc:
        logger.debug("CrossLeagueRosterTransferPrior init skipped: %s", exc)

    # Compute strictly causal 2026-27 live v9_Champion_1C trace + dynamic benchmark metrics
    v9_live_p_home: Dict[str, float] = {}
    season_games_cnt: Dict[Tuple[str, str], int] = {}
    live_y_list: List[int] = []
    live_hyb_list: List[float] = []
    live_c1_list: List[float] = []
    live_sub_hits: Dict[str, int] = {k: 0 for k in ("vortex", "bio", "hodge", "cross", "global_ridge", "dco", "c1")}
    for rec in records:
        s_val = str(rec.get("season") or "")
        hc_r = str(rec.get("home_club_id") or "")
        ac_r = str(rec.get("away_club_id") or "")
        if s_val == "2026-27":
            mid_r = str(rec.get("match_id") or "")
            hs_r, as_r = rec.get("home_sets"), rec.get("away_sets")
            if mid_r and mid_r in tr_vortex and mid_r in tr_bio and mid_r in tr_hodge and mid_r in tr_gr:
                g2_r = g2_played_map.get(mid_r)
                p1c_r = _clip_prob(float(g2_r["p_home"]), 1e-5) if g2_r is not None else tr_gr[mid_r]
                pv_r = tr_vortex[mid_r]
                pb_r = tr_bio[mid_r]
                ph_r = tr_hodge[mid_r]
                pc_r = tr_cross.get(mid_r, pv_r)
                pg_r = tr_gr[mid_r]
                s7a_dl = 0.0
                if s7a_prior is not None and hc_r and ac_r:
                    s7a_r = s7a_prior.score_match(
                        home_club_id=hc_r,
                        away_club_id=ac_r,
                        match_date=str(rec.get("date") or ""),
                        home_season_games=season_games_cnt.get((s_val, hc_r), 0),
                        away_season_games=season_games_cnt.get((s_val, ac_r), 0),
                    )
                    s7a_dl = float(s7a_r.get("delta_logit", 0.0))
                p_hyb_r, _ = stage9_hybrid_probs(p1c_r, pv_r, pb_r, ph_r, pc_r, pg_r, roster_delta_logit=s7a_dl)
                v9_live_p_home[mid_r] = p_hyb_r
                if hs_r is not None and as_r is not None and not pd.isna(hs_r) and not pd.isna(as_r) and int(hs_r) != int(as_r):
                    y_r = 1 if int(hs_r) > int(as_r) else 0
                    live_y_list.append(y_r)
                    live_hyb_list.append(p_hyb_r)
                    live_c1_list.append(p1c_r)
                    for sk, sp in (
                        ("vortex", pv_r), ("bio", pb_r), ("hodge", ph_r),
                        ("cross", pc_r), ("global_ridge", pg_r),
                        ("dco", tr_dco.get(mid_r, pv_r)), ("c1", p1c_r),
                    ):
                        if (sp >= 0.5) == bool(y_r):
                            live_sub_hits[sk] += 1
        if s_val and hc_r and ac_r:
            season_games_cnt[(s_val, hc_r)] = season_games_cnt.get((s_val, hc_r), 0) + 1
            season_games_cnt[(s_val, ac_r)] = season_games_cnt.get((s_val, ac_r), 0) + 1

    dynamic_bench = dict(STAGE9_BENCHMARK_META_BY_LEAGUE.get(league_id, STAGE9_BENCHMARK_META))
    n_live_tr = len(live_y_list)
    if n_live_tr >= 10:
        y_arr = np.asarray(live_y_list, dtype=np.float64)
        hyb_arr = np.clip(np.asarray(live_hyb_list, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        c1_arr = np.clip(np.asarray(live_c1_list, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        dynamic_bench.update(
            {
                "live_2026_27_n": int(n_live_tr),
                "live_2026_27_vortex_acc": round(live_sub_hits["vortex"] / n_live_tr, 4),
                "live_2026_27_bio_acc": round(live_sub_hits["bio"] / n_live_tr, 4),
                "live_2026_27_hodge_acc": round(live_sub_hits["hodge"] / n_live_tr, 4),
                "live_2026_27_cross_acc": round(live_sub_hits["cross"] / n_live_tr, 4),
                "live_2026_27_global_ridge_acc": round(live_sub_hits["global_ridge"] / n_live_tr, 4),
                "live_2026_27_dco_acc": round(live_sub_hits["dco"] / n_live_tr, 4),
                "live_2026_27_hybrid_acc": round(float(np.mean((hyb_arr >= 0.5) == (y_arr >= 0.5))), 4),
                "live_2026_27_hybrid_ll": round(float(-np.mean(y_arr * np.log(hyb_arr) + (1.0 - y_arr) * np.log(1.0 - hyb_arr))), 4),
                "live_2026_27_glicko2_v2_acc": round(live_sub_hits["c1"] / n_live_tr, 4),
                "live_2026_27_glicko2_v2_ll": round(float(-np.mean(y_arr * np.log(c1_arr) + (1.0 - y_arr) * np.log(1.0 - c1_arr))), 4),
            }
        )
    live_trace_payload = {
        "v9_p_home": v9_live_p_home,
        "live_benchmark": dynamic_bench,
    }
    if live_trace_out is not None:
        live_trace_out.update(live_trace_payload)

    logistics: Optional[PlusLigaTravelLogistics] = None
    try:
        logistics = PlusLigaTravelLogistics(league_id=league_id)
    except Exception:
        logistics = None

    out: Dict[str, Dict[str, Any]] = {}
    up_records = upcoming_df.to_dict(orient="records")
    for row in up_records:
        mid = str(row["match_id"])
        hc = str(row["home_club_id"])
        ac = str(row["away_club_id"])
        season = str(row.get("season") or "2026-27")
        p_1c_v1 = _clip_prob(float(row["p_home"]), 1e-5)
        g2_rec = g2_upcoming_map.get(mid)
        p_1c = _clip_prob(float(g2_rec["p_home"]), 1e-5) if g2_rec is not None else p_1c_v1

        clean_req = _strip_post_match(row)
        clean_req["season"] = season
        vp = vortex.predict(clean_req)
        bp = bio.predict(clean_req)
        hp = hodge.predict(clean_req)
        dp = dco.predict(clean_req)
        gp = global_ridge.predict(clean_req)
        cp = cross.predict(clean_req) if cross is not None else None

        p_v_cal = _clip_prob(float(vp["p_home"]), 1e-5)
        p_b_raw = _clip_prob(float(bp["p_home"]), 1e-4)
        p_b_cal = _clip_prob(_sigmoid(beta_bio * _logit(p_b_raw)), 1e-5)
        p_h_cal = _clip_prob(float(hp["p_home"]), 1e-5)
        p_c_cal = _clip_prob(float(cp["p_home"]), 1e-5) if cp is not None else p_v_cal
        p_g_cal = _clip_prob(float(gp["p_home"]), 1e-5)

        s7a_info: Dict[str, Any] = {"active": False, "delta_logit": 0.0, "gate_weight": 0.0}
        if s7a_prior is not None:
            s7a_info = s7a_prior.score_match(
                home_club_id=hc,
                away_club_id=ac,
                match_date=str(row.get("date") or ""),
                home_season_games=season_games_cnt.get((season, hc), 0),
                away_season_games=season_games_cnt.get((season, ac), 0),
            )
        p_hyb_h, p_hyb_a = stage9_hybrid_probs(
            p_1c,
            p_v_cal,
            p_b_cal,
            p_h_cal,
            p_c_cal,
            p_g_cal,
            roster_delta_logit=float(s7a_info.get("delta_logit", 0.0)),
        )
        delta_pp = round((p_hyb_h - p_1c) * 100.0, 2)

        model_probs = [p_1c, p_v_cal, p_b_cal, p_h_cal, p_c_cal, p_g_cal]
        votes_home = sum(1 for p in model_probs if p >= 0.5)
        total_engines = len(model_probs)
        if votes_home in (0, total_engines):
            max_spread = max(abs(p - p_1c) for p in model_probs[1:])
            agreement = "strong_agree" if max_spread <= 0.09 else "agree"
        else:
            agreement = "divergence"

        v_diag = vp.get("diagnostics") or {}
        b_diag = bp.get("diagnostics") or {}
        h_diag = hp.get("diagnostics") or {}
        c_diag = (cp.get("diagnostics") or {}) if cp is not None else {}
        g_diag = gp.get("diagnostics") or {}

        p_so_h = float(v_diag.get("p_so_home", 0.65))
        p_so_a = float(v_diag.get("p_so_away", 0.65))
        fat_h = float(b_diag.get("fatigue_home", 0.0))
        fat_a = float(b_diag.get("fatigue_away_with_travel", b_diag.get("fatigue_away", 0.0)))
        hca_logit = float(b_diag.get("fortress_logit", b_diag.get("fortress_hca_logit", 0.0)))

        phi_diff = float(h_diag.get("phi_diff", 0.0))
        curl_energy = float(h_diag.get("curl_total_energy", 0.0))
        r_eff = float(h_diag.get("effective_resistance", 1.0))

        churn_h = float(c_diag.get("churn_home", 0.0))
        churn_a = float(c_diag.get("churn_away", 0.0))
        it_h = int(c_diag.get("it_exp_home", 0))
        it_a = int(c_diag.get("it_exp_away", 0))
        it_ingested = int(c_diag.get("it_matches_ingested", 0))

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

        risk_profile = compute_match_risk_profile(
            p_hybrid_home=p_hyb_h,
            votes_home=votes_home,
            total_engines=total_engines,
            fat_home=fat_h,
            fat_away=fat_a,
            curl_energy=curl_energy,
            r_eff=r_eff,
            engine_probs=model_probs,
        )

        d_diag = dp.get("diagnostics") or {}
        d_sp = dp.get("set_probs") or {}
        d_top_score, d_top_prob = max(d_sp.items(), key=lambda kv: kv[1]) if d_sp else ("3:1", 0.25)
        hk_c = float(d_diag.get("home_kappa_close", 0.0))
        ak_c = float(d_diag.get("away_kappa_close", 0.0))
        hr_r = float(d_diag.get("home_rho_res", 0.0))
        ar_r = float(d_diag.get("away_rho_res", 0.0))
        ht_t = float(d_diag.get("home_tau_tb", 0.0))
        at_t = float(d_diag.get("away_tau_tb", 0.0))
        exact_specialist = {
            "p_home": round(_clip_prob(float(dp["p_home"]), 1e-5), 4),
            "top_exact_score": str(d_top_score),
            "top_exact_prob": round(float(d_top_prob), 4),
            "p_5sets": round(float(d_diag.get("p_5set", float(d_sp.get("3:2", 0.12)) + float(d_sp.get("2:3", 0.12)))), 4),
            "set_probs": {k: round(float(v), 4) for k, v in d_sp.items()},
            "home_kappa_close": round(hk_c, 3),
            "away_kappa_close": round(ak_c, 3),
            "home_rho_res": round(hr_r, 3),
            "away_rho_res": round(ar_r, 3),
            "home_tau_tb": round(ht_t, 3),
            "away_tau_tb": round(at_t, 3),
            "psych_note": _build_psych_note(hk_c, ak_c, hr_r, ar_r, ht_t, at_t),
        }

        out[mid] = {
            "p_hybrid_home": round(p_hyb_h, 4),
            "p_hybrid_away": round(p_hyb_a, 4),
            "p_1c_home": round(p_1c, 4),
            "p_1c_v1_home": round(p_1c_v1, 4),
            "delta_vs_1c_pp": delta_pp,
            "delta_vs_1c_v1_pp": round((p_hyb_h - p_1c_v1) * 100.0, 2),
            "agreement": agreement,
            "votes_home": votes_home,
            "total_engines": total_engines,
            "risk_profile": risk_profile,
            "exact_specialist": exact_specialist,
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
            "hodge": {
                "p_home": round(p_h_cal, 4),
                "phi_diff": round(phi_diff, 4),
                "curl_energy": round(curl_energy, 5),
                "effective_resistance": round(r_eff, 3),
                "hodge_note": _build_hodge_note(phi_diff, curl_energy, r_eff),
            },
            "cross_league": {
                "p_home": round(p_c_cal, 4),
                "churn_home": round(churn_h, 3),
                "churn_away": round(churn_a, 3),
                "it_exp_home": it_h,
                "it_exp_away": it_a,
                "it_matches_ingested": it_ingested,
                "roster_note": _build_roster_note(churn_h, churn_a, it_h, it_a, league_id=league_id),
            },
            "global_ridge": {
                "p_home": round(p_g_cal, 4),
                "ridge_winsor_diff": float(g_diag.get("ridge_winsor_diff", 0.0)),
                "ridge_set_diff": float(g_diag.get("ridge_set_diff", 0.0)),
                "ridge_fast_slow_diff": float(g_diag.get("ridge_fast_slow_diff", 0.0)),
                "ridge_note": str(g_diag.get("ridge_note") or ""),
            },
            "roster_transfer_prior": s7a_info,
            "benchmark": dynamic_bench,
        }

    if len(_STAGE9_MEMO_CACHE) > 8:
        _STAGE9_MEMO_CACHE.clear()
    cached_entry: Dict[str, Any] = {k: dict(v) for k, v in out.items()}
    cached_entry["__live_trace__"] = live_trace_payload
    _STAGE9_MEMO_CACHE[cache_key] = cached_entry
    return out
