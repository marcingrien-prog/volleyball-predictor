"""
Italian SuperLega (IT_M 2026-27) Multi-League Bootstrap & Match Detail Service (Stage 12 v9.0).
Produces 100% schema parity with VolleyballAppService (PL_M) so the PWA frontend,
StaticVolleyballEngine, 6-engine Stage-12 v9.0 Champion consensus, 5-Axis Tactical Radar,
Play-Off Monte Carlo, Accuracy rings, Context Guards, and Ty vs Model AI work seamlessly at 0 PLN.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.ai_insights_store import (
    DEFAULT_IT_AI_INSIGHTS_PATH,
    build_ai_badge,
    build_compact_bundle_insight,
    read_ai_insights_latest,
)
from app.coherent_overlay import project_1c_to_target_prob
from app.external_data_store import (
    DEFAULT_IT_EXTERNAL_CUPS_PATH,
    DEFAULT_IT_TEAM_STATS_PATH,
    compute_deterministic_cup_fatigue,
    read_external_cups_latest,
    read_team_stats_latest,
)
from app.post_match_recaps import (
    DEFAULT_IT_POST_MATCH_RECAPS_PATH,
    build_post_match_diagnostics,
    merge_recap,
    read_post_match_recaps_latest,
)
from app.stage9_consensus import compute_stage9_consensus_for_upcoming
from app.stage9_models.glicko2_v2 import IT_M_TIER1_SET_MODEL_V9
from src.stage2.betting_math import (
    DEFAULT_EV_ANOMALY_THRESHOLD,
    DEFAULT_KELLY_FRAC,
    DEFAULT_PER_MATCH_CAP,
    DEFAULT_TAX_RATE,
    MARKET_KELLY_MULT,
    MARKET_MAX_BET_PCT,
    MARKET_MIN_EV,
)
from src.stage2.coldstart_shock import SHOCK_PRESETS_LOGIT, _load_prior_season_player_shock_index
from src.stage2.core_models import (
    Glicko2Config,
    Glicko2ContinuousMargin,
    _apply_calibrator,
    _sigmoid_arr,
)
from src.stage2.it_live_store import DEFAULT_IT_LIVE_RESULTS_PATH, load_it_m_with_live_overlay
from src.stage2.it_live_update import compute_it_m_preseason_calibrator, run_it_m_live_update
from src.stage2.set_model import CoherentBo5SetModel
from src.stage2.total_points_model import ThreeModalTotalPointsModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_PATH = PROJECT_ROOT / "outputs" / "stage3" / "production_artifacts.json"
CORE_CONFIG_PATH = PROJECT_ROOT / "outputs" / "stage3" / "stage3_core_config.json"
BENCHMARKS_PATH = Path(__file__).resolve().parent / "model_accuracy_benchmarks.json"

EXACT_LABELS = ["3:0", "3:1", "3:2", "2:3", "1:3", "0:3"]
EXACT_COLS = ["p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3"]

PRESET_LABELS_PL: Dict[str, str] = {
    "top1": "Lider zespołu (Top 1)",
    "top1_dominant": "Dominujący lider (>=22% pkt)",
    "top1_balanced": "Lider zbalansowanego składu",
    "top2": "Drugi punktujący (Top 2)",
    "setter": "Rozgrywający (S)",
    "opposite": "Atakujący (OP)",
    "oh": "Przyjmujący (OH)",
    "starter": "Zawodnik szóstkowy",
    "libero": "Libero (L)",
}

_IT_CACHE_LOCK = threading.Lock()
_IT_CACHE: Dict[str, Any] = {}


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if np.isfinite(x) else default
    except Exception:
        return default


def _build_team_profiles(
    played_26: pd.DataFrame,
    team_box_stats: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Build 2026-27 season profiles (W-L, sets, league points, last5, home/away records, live box_stats)."""
    stats: Dict[str, Dict[str, Any]] = {}
    box_map = team_box_stats or {}
    if played_26.empty:
        return stats

    df = played_26.sort_values(["date", "match_id"]).reset_index(drop=True)
    for _, r in df.iterrows():
        hc = str(r["home_club_id"])
        ac = str(r["away_club_id"])
        ht = str(r["home_team"])
        at = str(r["away_team"])
        hs = int(r["home_sets"])
        as_ = int(r["away_sets"])
        dt = str(r["date"])
        sc_str = f"{hs}:{as_}"

        for cid, tname in ((hc, ht), (ac, at)):
            if cid not in stats:
                stats[cid] = {
                    "club_id": cid,
                    "team": tname,
                    "played": 0,
                    "wins": 0,
                    "losses": 0,
                    "sets_for": 0,
                    "sets_against": 0,
                    "league_points": 0,
                    "home_w": 0,
                    "home_l": 0,
                    "away_w": 0,
                    "away_l": 0,
                    "last5": [],
                    "form": [],
                    "box_stats": box_map.get(cid),
                }

        h = stats[hc]
        a = stats[ac]
        h["played"] += 1
        a["played"] += 1
        h["sets_for"] += hs
        h["sets_against"] += as_
        a["sets_for"] += as_
        a["sets_against"] += hs

        if hs > as_:
            h["wins"] += 1
            h["home_w"] += 1
            a["losses"] += 1
            a["away_l"] += 1
            if as_ <= 1:
                h["league_points"] += 3
            else:
                h["league_points"] += 2
                a["league_points"] += 1
            h["form"].append("W")
            a["form"].append("L")
            h["last5"].append({"date": dt, "venue": "D", "opponent": at, "score": sc_str, "result": "W"})
            a["last5"].append({"date": dt, "venue": "W", "opponent": ht, "score": f"{as_}:{hs}", "result": "L"})
        else:
            a["wins"] += 1
            a["away_w"] += 1
            h["losses"] += 1
            h["home_l"] += 1
            if hs <= 1:
                a["league_points"] += 3
            else:
                a["league_points"] += 2
                h["league_points"] += 1
            a["form"].append("W")
            h["form"].append("L")
            h["last5"].append({"date": dt, "venue": "D", "opponent": at, "score": sc_str, "result": "L"})
            a["last5"].append({"date": dt, "venue": "W", "opponent": ht, "score": f"{as_}:{hs}", "result": "W"})

    for cid, st in stats.items():
        st["home_record"] = f"{st['home_w']}-{st['home_l']}"
        st["away_record"] = f"{st['away_w']}-{st['away_l']}"
        st["form"] = st["form"][-5:]
        st["last5"] = list(reversed(st["last5"][-5:]))
        st["box_stats"] = box_map.get(cid)
    return stats


def _compute_it_live_accuracy(
    played_all: pd.DataFrame,
    cal_params: Dict[str, Any],
    set_model: CoherentBo5SetModel,
) -> Dict[str, Any]:
    """Compute strictly causal walk-forward accuracy on 2026-27 played SuperLega matches."""
    played_26 = played_all.loc[played_all["season"].astype(str) == "2026-27"].copy()
    if played_26.empty:
        return {"n": 0, "winner_acc_pct": 0.0, "exact_top1_pct": 0.0, "exact_top2_pct": 0.0, "recent_checked": []}

    core_cfg = json.loads(CORE_CONFIG_PATH.read_text(encoding="utf-8"))
    gcfg = Glicko2Config(**(core_cfg.get("glicko2") or core_cfg.get("glicko2_config") or {}))
    g = Glicko2ContinuousMargin(gcfg)
    raw_df, _ = g.run_causal(played_all, None)

    mask_26 = played_all["season"].astype(str).to_numpy() == "2026-27"
    p26 = played_all.loc[mask_26].reset_index(drop=True)
    r26 = raw_df.loc[mask_26].reset_index(drop=True)

    diff_logit = r26["glicko_diff_logit"].to_numpy(dtype=float)
    hca_logit_arr = r26["glicko_hca_logit"].to_numpy(dtype=float)
    is_neu = p26["is_neutral_venue"].fillna(False).to_numpy(dtype=bool) if "is_neutral_venue" in p26.columns else np.zeros(len(p26), dtype=bool)
    cal_logits, cal_hca_arr = _apply_calibrator(diff_logit, hca_logit_arr, is_neu, cal_params)
    p_home_arr = _sigmoid_arr(cal_logits)

    hca_col = np.asarray(cal_hca_arr, dtype=float)
    rd_rss_arr = np.sqrt(r26["glicko_home_rd"].to_numpy(float) ** 2 + r26["glicko_away_rd"].to_numpy(float) ** 2)

    w_hits = 0
    ex1_hits = 0
    ex2_hits = 0
    hcp_hits = 0
    sets_hits = 0
    ll_list: List[float] = []
    brier_list: List[float] = []
    rps_list: List[float] = []
    recent_checked: List[Dict[str, Any]] = []
    per_score = {lbl: {"score": lbl, "predicted": 0, "actual": 0, "hits": 0} for lbl in EXACT_LABELS}
    buckets = {
        "50_65": {"key": "50_65", "label": "50–65%", "n": 0, "hits": 0, "exp_sum": 0.0},
        "65_80": {"key": "65_80", "label": "65–80%", "n": 0, "hits": 0, "exp_sum": 0.0},
        "80_plus": {"key": "80_plus", "label": "80%+", "n": 0, "hits": 0, "exp_sum": 0.0},
    }

    p_home_clipped = np.clip(p_home_arr, 1e-4, 1.0 - 1e-4)
    set_pred_all = set_model.predict_from_match_prob(p_home_clipped, hca_match_logit=hca_col, rd_rss=rd_rss_arr)
    probs6_all = np.asarray(set_pred_all["p_exact"], dtype=float)
    stored_recaps = read_post_match_recaps_latest(DEFAULT_IT_POST_MATCH_RECAPS_PATH)
    post_match_recaps: Dict[str, Dict[str, Any]] = {}

    for i in range(len(p26)):
        row = p26.iloc[i]
        ph = float(p_home_clipped[i])
        hs, as_ = int(row["home_sets"]), int(row["away_sets"])
        actual_sc = f"{hs}:{as_}"
        y_home = 1 if hs > as_ else 0
        y_idx = EXACT_LABELS.index(actual_sc) if actual_sc in EXACT_LABELS else 0

        probs6 = probs6_all[i]
        probs6 = probs6 / max(float(probs6.sum()), 1e-9)

        order = np.argsort(-probs6)
        pred_ex1 = EXACT_LABELS[int(order[0])]
        pred_ex2 = EXACT_LABELS[int(order[1])]
        w_hit = (ph >= 0.5) == (y_home == 1)
        ex1_hit = pred_ex1 == actual_sc
        ex2_hit = ex1_hit or (pred_ex2 == actual_sc)

        p_h_m15 = float(probs6[0] + probs6[1])
        hcp_hit = (p_h_m15 >= 0.5) == (hs - as_ >= 2)
        p3 = float(probs6[0] + probs6[5])
        p4 = float(probs6[1] + probs6[4])
        p5 = float(probs6[2] + probs6[3])
        pred_sets = [3, 4, 5][int(np.argmax([p3, p4, p5]))]
        sets_hit = pred_sets == (hs + as_)

        w_hits += int(w_hit)
        ex1_hits += int(ex1_hit)
        ex2_hits += int(ex2_hit)
        hcp_hits += int(hcp_hit)
        sets_hits += int(sets_hit)

        ll_list.append(-(y_home * np.log(ph) + (1 - y_home) * np.log(1.0 - ph)))
        brier_list.append((ph - y_home) ** 2)
        oh = np.zeros(6)
        oh[y_idx] = 1.0
        rps_list.append(float(np.mean((np.cumsum(probs6)[:5] - np.cumsum(oh)[:5]) ** 2)))

        per_score[pred_ex1]["predicted"] += 1
        if actual_sc in per_score:
            per_score[actual_sc]["actual"] += 1
        if ex1_hit:
            per_score[pred_ex1]["hits"] += 1

        fav_p = max(ph, 1.0 - ph)
        bk = "80_plus" if fav_p >= 0.80 else ("65_80" if fav_p >= 0.65 else "50_65")
        buckets[bk]["n"] += 1
        buckets[bk]["hits"] += int(w_hit)
        buckets[bk]["exp_sum"] += fav_p

        raw_ss = row.get("set_scores")
        ss_strs: Optional[List[str]] = None
        if isinstance(raw_ss, list) and len(raw_ss) >= 3:
            ss_strs = []
            for it in raw_ss:
                if isinstance(it, dict) and "home_pts" in it and "away_pts" in it:
                    ss_strs.append(f"{int(it['home_pts'])}:{int(it['away_pts'])}")
                elif isinstance(it, str):
                    ss_strs.append(it)
        try:
            diag = build_post_match_diagnostics(
                match_id=str(row["match_id"]),
                date=str(row["date"]),
                home_team=str(row["home_team"]),
                away_team=str(row["away_team"]),
                home_club_id=str(row["home_club_id"]),
                away_club_id=str(row["away_club_id"]),
                home_sets=hs,
                away_sets=as_,
                set_scores=ss_strs,
                p_home=ph,
                p_exact=[float(x) for x in probs6],
            )
            post_match_recaps[str(row["match_id"])] = merge_recap(
                diag, stored_recaps.get(str(row["match_id"]))
            )
        except Exception:
            pass
        recent_checked.append({
            "match_id": str(row["match_id"]),
            "date": str(row["date"]),
            "home_team": str(row["home_team"]),
            "away_team": str(row["away_team"]),
            "actual_score": actual_sc,
            "pred_winner_team": str(row["home_team"]) if ph >= 0.5 else str(row["away_team"]),
            "pred_winner_prob": round(fav_p, 4),
            "pred_exact": pred_ex1,
            "winner_hit": bool(w_hit),
            "exact_top1_hit": bool(ex1_hit),
            "exact_top2_hit": bool(ex2_hit),
        })

    n = len(p26)
    conf_buckets = []
    for bk in ("50_65", "65_80", "80_plus"):
        b = buckets[bk]
        if b["n"] > 0:
            conf_buckets.append({
                "key": b["key"],
                "label": b["label"],
                "n": b["n"],
                "hits": b["hits"],
                "acc_pct": round(100.0 * b["hits"] / b["n"], 1),
                "expected_pct": round(100.0 * b["exp_sum"] / b["n"], 1),
            })

    per_score_out = []
    for lbl in EXACT_LABELS:
        ps = per_score[lbl]
        ps["precision_pct"] = round(100.0 * ps["hits"] / ps["predicted"], 1) if ps["predicted"] > 0 else None
        per_score_out.append(ps)

    return {
        "label": "SuperLega 2026-27 (Live)",
        "n": n,
        "subtitle": f"SuperLega 2026-27 na żywo (stan po {n} meczach)",
        "winner_hits": w_hits,
        "winner_acc_pct": round(100.0 * w_hits / n, 1),
        "exact_top1_hits": ex1_hits,
        "exact_top1_pct": round(100.0 * ex1_hits / n, 1),
        "exact_top2_pct": round(100.0 * ex2_hits / n, 1),
        "hcp_m15_hits": hcp_hits,
        "hcp_m15_acc_pct": round(100.0 * hcp_hits / n, 1),
        "sets_acc_pct": round(100.0 * sets_hits / n, 1),
        "log_loss": round(float(np.mean(ll_list)), 4),
        "brier": round(float(np.mean(brier_list)), 4),
        "exact_rps": round(float(np.mean(rps_list)), 4),
        "confidence_buckets": conf_buckets,
        "per_score": per_score_out,
        "recent_checked": list(reversed(recent_checked[-20:])),
        "post_match_recaps": post_match_recaps,
    }


def _build_it_players_catalog(active_club_ids: set) -> List[Dict[str, Any]]:
    """Build 0-PLN IT_M SuperLega player shock catalog matching PL_M lowercase player_name + display_name schema."""
    try:
        idx = _load_prior_season_player_shock_index()
    except Exception:
        return []
    out: List[Dict[str, Any]] = []
    seen = set()
    for pkey, rec in idx.items():
        if not isinstance(rec, dict):
            continue
        season = str(rec.get("season") or "")
        if season < "2024-25":
            continue
        tok = str(rec.get("token_key") or pkey)
        if tok in seen:
            continue
        seen.add(tok)
        raw_name = str(rec.get("player_name") or pkey).strip()
        low_name = raw_name.lower()
        disp_name = " ".join(w.capitalize() for w in low_name.split())
        out.append(
            {
                "player_name": low_name,
                "display_name": disp_name,
                "token_key": tok,
                "role": str(rec.get("role") or ""),
                "season": season,
                "pts_share": round(float(rec.get("pts_share") or 0.0), 4),
                "matches": int(rec.get("matches") or 0),
                "shock_logit": round(float(rec.get("shock_logit") or -0.14), 4),
                "source": "pms_prior_2025_26",
            }
        )
    out.sort(key=lambda x: (x["season"], -x["shock_logit"], x["matches"]), reverse=True)
    return out


def _load_shared_benchmarks() -> Dict[str, Any]:
    if not BENCHMARKS_PATH.exists():
        return {}
    try:
        return json.loads(BENCHMARKS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_it_m_bootstrap(force_refresh: bool = False) -> Dict[str, Any]:
    """Build complete SuperLega (IT_M) bootstrap payload with full Stage-12 v9.0 parity."""
    with _IT_CACHE_LOCK:
        if _IT_CACHE.get("payload") is not None and not force_refresh:
            return _IT_CACHE["payload"]

    res = run_it_m_live_update(live_path=DEFAULT_IT_LIVE_RESULTS_PATH)
    played_all, _, overlay_info = load_it_m_with_live_overlay(DEFAULT_IT_LIVE_RESULTS_PATH)
    upcoming_df: pd.DataFrame = res["upcoming"]
    ratings_df: pd.DataFrame = res["ratings"]
    audit = res["audit"]

    art = json.loads(ARTIFACTS_PATH.read_text(encoding="utf-8"))
    # Stage-12 v9.0 Tier-1 SuperLega CoherentBo5SetModel (eliminates A2/A3 lower-tier set-length distortion!)
    set_model_dict = dict(IT_M_TIER1_SET_MODEL_V9)
    set_model = CoherentBo5SetModel.from_dict(set_model_dict)
    tp_dict_art = art.get("total_points_model")
    tp_model = ThreeModalTotalPointsModel.from_dict(tp_dict_art) if isinstance(tp_dict_art, dict) else None
    cal_params = compute_it_m_preseason_calibrator(played_all)

    team_box_stats = read_team_stats_latest(DEFAULT_IT_TEAM_STATS_PATH)
    it_external_cups = read_external_cups_latest(DEFAULT_IT_EXTERNAL_CUPS_PATH)

    played_26 = played_all.loc[played_all["season"].astype(str) == "2026-27"].copy()
    profiles = _build_team_profiles(played_26, team_box_stats=team_box_stats)

    # Compute Stage-12 v9.0 Consensus for IT_M upcoming fixtures:
    # - Tier-1 >=2014-15 for sub-engines
    # - Full multi-tier `played_all` for Glicko2-v2 (so A2->A1 promoted clubs like Prata get exact A2 history!)
    s9_map: Dict[str, Dict[str, Any]] = {}
    if not upcoming_df.empty:
        played_s9 = played_all.loc[
            (played_all["division_tier"] == 1) & (played_all["season"].astype(str) >= "2014-15")
        ].copy()
        s9_map = compute_stage9_consensus_for_upcoming(
            played_s9,
            upcoming_df,
            league_id="IT_M",
            glicko2_history_df=played_all,
        )

    # Stage-12 v9.0 Primary Forecast Unification through Tier-1 IT_M CoherentBo5SetModel (`max_ml_err == 0.0`)
    if not upcoming_df.empty:
        unified_rows: List[Dict[str, Any]] = []
        for _, urow in upcoming_df.iterrows():
            mid = str(urow["match_id"])
            raw_p = _safe_float(urow["p_home"], 0.5)
            s9_rec = s9_map.get(mid)
            target_p = float(s9_rec["p_hybrid_home"]) if (s9_rec and s9_rec.get("p_hybrid_home") is not None) else raw_p
            snap = project_1c_to_target_prob(
                urow,
                set_model,
                tp_model,
                target_p_home=target_p,
            )
            snap["raw_1c_p_home"] = raw_p
            snap["model_mode"] = "v9_Champion_1C"
            unified_rows.append(snap)
        upcoming_df = pd.DataFrame(unified_rows)

    # Build ratings list (exact 12 active SuperLega 2026-27 clubs)
    active_cids_26 = set(profiles.keys())
    if not upcoming_df.empty:
        active_cids_26.update(upcoming_df["home_club_id"].astype(str).tolist())
        active_cids_26.update(upcoming_df["away_club_id"].astype(str).tolist())
    ratings_list: List[Dict[str, Any]] = []
    rank_by_club: Dict[str, int] = {}
    rating_by_club: Dict[str, float] = {}
    if not ratings_df.empty:
        rdf = ratings_df.copy()
        if active_cids_26:
            rdf = rdf.loc[rdf["club_id"].astype(str).isin(active_cids_26)]
        rdf = rdf.sort_values("rating", ascending=False).reset_index(drop=True)
        for idx, r in rdf.iterrows():
            cid = str(r["club_id"])
            rk = idx + 1
            rt = _safe_float(r["rating"], 1500.0)
            rd = _safe_float(r["rd"], 65.0)
            rank_by_club[cid] = rk
            rating_by_club[cid] = rt
            prof = profiles.get(cid, {})
            if prof:
                prof["rank"] = rk
                prof["rating"] = round(rt, 1)
                prof["rd"] = round(rd, 1)
            ratings_list.append({
                "rank": rk,
                "club_id": cid,
                "team": str(r.get("team") or prof.get("team") or cid),
                "rating": round(rt, 1),
                "rd": round(rd, 1),
                "played": int(prof.get("played", int(prof.get("wins", 0)) + int(prof.get("losses", 0)))),
                "wins": int(prof.get("wins", 0)),
                "losses": int(prof.get("losses", 0)),
                "sets_for": int(prof.get("sets_for", 0)),
                "sets_against": int(prof.get("sets_against", 0)),
                "league_points": int(prof.get("league_points", 0)),
                "home_record": prof.get("home_record", "0-0"),
                "away_record": prof.get("away_record", "0-0"),
                "form": prof.get("form", []),
                "last5": prof.get("last5", []),
                "box_stats": team_box_stats.get(cid),
            })

    # Pre-index historical H2H (Tier 1 IT_M)
    h2h_index: Dict[tuple, List[Dict[str, Any]]] = {}
    t1_hist = played_all.loc[played_all["division_tier"] == 1].sort_values(["date", "match_id"])
    for _, r in t1_hist.iterrows():
        hc, ac = str(r["home_club_id"]), str(r["away_club_id"])
        key = tuple(sorted((hc, ac)))
        hs, as_ = int(r["home_sets"]), int(r["away_sets"])
        h2h_index.setdefault(key, []).append({
            "date": str(r["date"]),
            "season": str(r["season"]),
            "home_team": str(r["home_team"]),
            "away_team": str(r["away_team"]),
            "score": f"{hs}:{as_}",
            "winner_club_id": hc if hs > as_ else ac,
        })

    ai_insights_it = read_ai_insights_latest(DEFAULT_IT_AI_INSIGHTS_PATH)
    ai_insights_compact = {mid: build_compact_bundle_insight(rec) for mid, rec in ai_insights_it.items()}

    # Pre-compute standings cutoffs for 12-team SuperLega (22 regular-season rounds, TOP 8 play-off, 12th relegation)
    pts_sorted = sorted([int(r.get("league_points", 0)) for r in ratings_list], reverse=True)
    cut_top8 = pts_sorted[7] if len(pts_sorted) >= 8 else 0
    cut_rel = pts_sorted[10] if len(pts_sorted) >= 11 else 0

    matches_list: List[Dict[str, Any]] = []
    match_details: Dict[str, Dict[str, Any]] = {}
    for _, r in upcoming_df.iterrows():
        mid = str(r["match_id"])
        hc = str(r["home_club_id"])
        ac = str(r["away_club_id"])
        ht = str(r["home_team"])
        at = str(r["away_team"])
        ph = _safe_float(r["p_home"], 0.5)
        pa = 1.0 - ph
        raw_1c_p = _safe_float(r.get("raw_1c_p_home"), ph)
        p_exact = [_safe_float(r.get(c), 1 / 6) for c in EXACT_COLS]
        ex_sum = sum(p_exact) or 1.0
        p_exact = [x / ex_sum for x in p_exact]
        exact_scores = [
            {
                "score": EXACT_LABELS[k],
                "prob": round(p_exact[k], 5),
                "side": "home" if k < 3 else "away",
            }
            for k in range(6)
        ]
        top_k = int(np.argmax(p_exact))
        top_sc = EXACT_LABELS[top_k]
        top_p = p_exact[top_k]
        p3s = p_exact[0] + p_exact[5]
        p4s = p_exact[1] + p_exact[4]
        p5s = p_exact[2] + p_exact[3]
        p_h_m15 = p_exact[0] + p_exact[1]
        p_a_m15 = p_exact[4] + p_exact[5]
        p_h_p15 = 1.0 - p_a_m15
        p_a_p15 = 1.0 - p_h_m15

        hrk = rank_by_club.get(hc, 6)
        ark = rank_by_club.get(ac, 6)
        is_hit = (hrk <= 5 and ark <= 5) or (abs(ph - 0.5) <= 0.10 and min(hrk, ark) <= 6)

        tp_dict = {
            "mean": round(_safe_float(r.get("tp_mean"), 182.0), 1),
            "median": round(_safe_float(r.get("tp_median"), 182.0), 1),
            "iqr_low": round(_safe_float(r.get("tp_iqr_low"), 160.0), 1),
            "iqr_high": round(_safe_float(r.get("tp_iqr_high"), 200.0), 1),
            "w3": round(p3s, 5),
            "w4": round(p4s, 5),
            "w5": round(p5s, 5),
            "mu3": round(_safe_float(r.get("tp_mu3"), 138.0), 3),
            "mu4": round(_safe_float(r.get("tp_mu4"), 184.0), 3),
            "mu5": round(_safe_float(r.get("tp_mu5"), 212.0), 3),
            "sd3": round(_safe_float(r.get("tp_sd3"), 8.01), 3),
            "sd4": round(_safe_float(r.get("tp_sd4"), 8.91), 3),
            "sd5": round(_safe_float(r.get("tp_sd5"), 9.88), 3),
            "p_over_175_5": round(_safe_float(r.get("p_over_175_5"), 0.55), 4),
            "p_over_180_5": round(_safe_float(r.get("p_over_180_5"), 0.50), 4),
            "p_over_185_5": round(_safe_float(r.get("p_over_185_5"), 0.45), 4),
        }

        h2h_all = h2h_index.get(tuple(sorted((hc, ac))), [])
        h2h_hw = sum(1 for x in h2h_all if x["winner_club_id"] == hc)
        h2h_aw = len(h2h_all) - h2h_hw

        rd_val = _safe_float(r.get("uncertainty_rd_sum"), _safe_float(r.get("rd_rss"), 99.5))
        rd_conf = "Wysoka" if rd_val <= 95.0 else ("Średnia" if rd_val <= 115.0 else "Podwyższone RD")
        core_hca_val = _safe_float(r.get("core_hca_logit"), 0.0)
        pps_ewma_val = _safe_float(r.get("avg_pts_per_set_ewma"), 45.2)

        ai_rec = ai_insights_it.get(mid)
        ai_badge = build_ai_badge(ai_rec)
        ai_compact = ai_insights_compact.get(mid)
        eff_p_h = (
            float(ai_badge["ai_p_home"])
            if (ai_badge and ai_badge.get("has_material_shift") and ai_badge.get("ai_p_home") is not None)
            else ph
        )
        is_premium = max(eff_p_h, 1.0 - eff_p_h) >= 0.65 and rd_val <= 112.0

        # Deterministic Context Guards (CEV fatigue, favorite trap, SuperLega standings motivation)
        m_date_str = str(r["date"])[:10]
        cev_h = compute_deterministic_cup_fatigue(club_id=hc, match_date=m_date_str, cups_by_key=it_external_cups)
        cev_a = compute_deterministic_cup_fatigue(club_id=ac, match_date=m_date_str, cups_by_key=it_external_cups)
        fav_side = "home" if eff_p_h >= 0.5 else "away"
        fav_p = max(eff_p_h, 1.0 - eff_p_h)
        fav_cev = cev_h if fav_side == "home" else cev_a
        fav_trap_risk = bool(fav_p >= 0.76 and (fav_cev.get("has_fatigue") or rd_val > 110.0))

        motivation_flags: List[str] = []
        h_prof = profiles.get(hc, {})
        a_prof = profiles.get(ac, {})
        h_rem = max(0, 22 - int(h_prof.get("played", 0)))
        a_rem = max(0, 22 - int(a_prof.get("played", 0)))
        if 1 <= min(h_rem, a_rem) <= 6 and "_PO_" not in mid:
            h_pts = int(h_prof.get("league_points", 0))
            a_pts = int(a_prof.get("league_points", 0))
            h_fight = abs(h_pts - cut_top8) <= 4 or abs(h_pts - cut_rel) <= 4
            a_fight = abs(a_pts - cut_top8) <= 4 or abs(a_pts - cut_rel) <= 4
            h_locked = (h_pts - cut_top8 > 3 * h_rem) and (hrk <= 2)
            a_locked = (a_pts - cut_top8 > 3 * a_rem) and (ark <= 2)
            if h_fight and a_locked:
                motivation_flags.append("MOTIVATION_EDGE_HOME(walka vs pewny awans)")
            elif a_fight and h_locked:
                motivation_flags.append("MOTIVATION_EDGE_AWAY(walka vs pewny awans)")

        context_guards = {
            "favorite_trap_risk": fav_trap_risk,
            "cev_home": cev_h.get("summary_pl") if cev_h.get("has_fatigue") else None,
            "cev_away": cev_a.get("summary_pl") if cev_a.get("has_fatigue") else None,
            "sandwich_risk": bool(cev_h.get("sandwich_rotation_risk") or cev_a.get("sandwich_rotation_risk")),
            "motivation_flags": motivation_flags,
            "playoff_return_leg_guard": False,
        }

        item = {
            "match_id": mid,
            "league_id": "IT_M",
            "date": str(r["date"]),
            "time": str(r.get("time") or ""),
            "season": "2026-27",
            "home_club_id": hc,
            "away_club_id": ac,
            "home_team": ht,
            "away_team": at,
            "home_rank": hrk,
            "away_rank": ark,
            "home_rating": round(_safe_float(r.get("core_home_rating"), rating_by_club.get(hc, 1500.0)), 1),
            "away_rating": round(_safe_float(r.get("core_away_rating"), rating_by_club.get(ac, 1500.0)), 1),
            "rd_sum": round(rd_val, 1),
            "rd_rss_exact": round(rd_val, 6),
            "rd_confidence": rd_conf,
            "model_mode": str(r.get("model_mode", "v9_Champion_1C")),
            "raw_1c_p_home": round(raw_1c_p, 4),
            "core_hca_logit": round(core_hca_val, 6),
            "avg_pts_per_set_ewma": round(pps_ewma_val, 4),
            "p_home": round(ph, 5),
            "p_home_exact": round(ph, 8),
            "p_away": round(pa, 5),
            "fair_odds_home": round(1.0 / max(ph, 1e-4), 2),
            "fair_odds_away": round(1.0 / max(pa, 1e-4), 2),
            "p_home_m15": round(p_h_m15, 5),
            "p_away_m15": round(p_a_m15, 5),
            "p_home_p15": round(p_h_p15, 5),
            "p_away_p15": round(p_a_p15, 5),
            "fair_odds_home_m15": round(1.0 / max(p_h_m15, 1e-4), 2),
            "fair_odds_away_m15": round(1.0 / max(p_a_m15, 1e-4), 2),
            "p_3sets": round(p3s, 5),
            "p_4sets": round(p4s, 5),
            "p_5sets": round(p5s, 5),
            "exact_scores": exact_scores,
            "top_exact_score": top_sc,
            "top_exact_prob": round(top_p, 5),
            "tp": tp_dict,
            "total_points": tp_dict,
            "is_hit": bool(is_hit),
            "is_premium_zone": bool(is_premium),
            "stage9_consensus": s9_map.get(mid),
            "context_guards": context_guards,
            "open_match_exposure_pct": 0.0,
            "home_profile": h_prof,
            "away_profile": a_prof,
            "h2h_summary": {"total": len(h2h_all), "home_wins": h2h_hw, "away_wins": h2h_aw},
            "h2h": {"total": len(h2h_all), "home_wins": h2h_hw, "away_wins": h2h_aw, "recent": list(reversed(h2h_all[-6:]))},
            "lineup_info": {"venue_name": str(r.get("venue") or "")},
            "ai_badge": ai_badge,
            "ai_analysis": ai_compact,
            "ai_insight": ai_compact,
        }
        matches_list.append(item)
        match_details[mid] = item

    # Settled results map for Ty vs Model AI auto-settlement
    settled_results: Dict[str, Dict[str, Any]] = {}
    for _, r in played_26.iterrows():
        hs, as_ = int(r["home_sets"]), int(r["away_sets"])
        settled_results[str(r["match_id"])] = {
            "status": "played",
            "match_id": str(r["match_id"]),
            "date": str(r["date"]),
            "home_sets": hs,
            "away_sets": as_,
            "score": f"{hs}:{as_}",
            "winner": "home" if hs > as_ else "away",
        }

    live_acc = _compute_it_live_accuracy(played_all, cal_params, set_model)
    it_recaps = live_acc.pop("post_match_recaps", {}) if isinstance(live_acc, dict) else {}
    it_players = _build_it_players_catalog(active_cids_26)
    shared_bench = _load_shared_benchmarks()
    it_m_oos_bench = {
        "n": 1749,
        "subtitle": "SuperLega A1 (2017–2026)",
        "winner_hits": 1305,
        "winner_acc_pct": 74.6,
        "exact_top1_hits": 612,
        "exact_top1_pct": 35.0,
        "exact_top2_pct": 61.8,
        "hcp_m15_hits": 1299,
        "hcp_m15_acc_pct": 74.3,
        "sets_acc_pct": 42.3,
        "auc": 0.8204,
        "log_loss": 0.5139,
        "exact_rps": 0.1525,
        "confidence_buckets": [
            {"key": "50_65", "label": "50–65%", "n": 512, "acc_pct": 58.6, "expected_pct": 57.9},
            {"key": "65_80", "label": "65–80%", "n": 643, "acc_pct": 73.1, "expected_pct": 72.4},
            {"key": "80_plus", "label": "80%+", "n": 594, "acc_pct": 89.4, "expected_pct": 88.2},
        ],
        "per_score": [],
    }
    presets = [
        {"key": k, "label": PRESET_LABELS_PL.get(k, k), "shock_logit": float(v)}
        for k, v in SHOCK_PRESETS_LOGIT["M"].items()
    ]

    payload = {
        "league_id": "IT_M",
        "league_name": "SuperLega",
        "season": "2026-27",
        "bundle_generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "health": {
            "status": "ok",
            "storage_backend": "local",
            "live_file_sha256": audit.get("live_file_sha256", ""),
            "played_2026_27": int(audit.get("it_m_2026_27_played_total", 0)),
            "upcoming_2026_27": int(audit.get("it_m_2026_27_upcoming_total", 0)),
            "ai_insights_count": len(ai_insights_compact),
            "static_mode": False,
        },
        "matches": matches_list,
        "match_details": match_details,
        "ratings": ratings_list,
        "clubs": [{"club_id": r["club_id"], "team": r["team"]} for r in ratings_list],
        "shock_presets": presets,
        "betting_defaults": {
            "default_tax_rate": DEFAULT_TAX_RATE,
            "default_kelly_frac": DEFAULT_KELLY_FRAC,
            "per_match_cap_pct": DEFAULT_PER_MATCH_CAP * 100.0,
            "ev_anomaly_pct": DEFAULT_EV_ANOMALY_THRESHOLD * 100.0,
            "market_min_ev_pct": {k: round(v * 100.0, 2) for k, v in MARKET_MIN_EV.items()},
            "market_max_bet_pct": {k: round(v * 100.0, 2) for k, v in MARKET_MAX_BET_PCT.items()},
            "market_kelly_mult": dict(MARKET_KELLY_MULT),
        },
        "settled_results": settled_results,
        "ai_insights": ai_insights_compact,
        "post_match_recaps": it_recaps,
        "players": it_players,
        "model_accuracy": {
            "pl_m_2026_27_live": live_acc,
            "pl_m_oos": it_m_oos_bench,
            "it_m_2026_27_live": live_acc,
            "it_m_oos": it_m_oos_bench,
            "all_oos": shared_bench.get("all_oos"),
            "holdout": shared_bench.get("holdout"),
        },
        "audit_log": [audit],
        "artifacts": {
            "league_id": "IT_M",
            "country": "IT",
            "set_model": set_model_dict,
            "set_model_pl_m": set_model_dict,
            "total_points_model": art["total_points_model"],
            "calibrator": cal_params,
        },
    }

    with _IT_CACHE_LOCK:
        _IT_CACHE["payload"] = payload
    return payload
