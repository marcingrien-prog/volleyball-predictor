"""
Italian SuperLega (IT_M 2026-27) Multi-League Bootstrap & Match Detail Service.
Produces the exact same schema as VolleyballAppService (PL_M) so the PWA frontend,
StaticVolleyballEngine, 5-engine Stage-9 Consensus, Radar, Play-Off Monte Carlo,
Accuracy rings, and Ty vs Model AI work seamlessly for both leagues at 0 PLN.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.ai_insights_store import DEFAULT_IT_AI_INSIGHTS_PATH, read_ai_insights_latest
from app.post_match_recaps import (
    DEFAULT_IT_POST_MATCH_RECAPS_PATH,
    build_post_match_diagnostics,
    merge_recap,
    read_post_match_recaps_latest,
)
from app.stage9_consensus import compute_stage9_consensus_for_upcoming
from src.stage2.coldstart_shock import _load_prior_season_player_shock_index
from src.stage2.core_models import (
    Glicko2Config,
    Glicko2ContinuousMargin,
    _apply_calibrator,
    _sigmoid_arr,
)
from src.stage2.it_live_store import DEFAULT_IT_LIVE_RESULTS_PATH, load_it_m_with_live_overlay
from src.stage2.it_live_update import compute_it_m_preseason_calibrator, run_it_m_live_update
from src.stage2.set_model import CoherentBo5SetModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_PATH = PROJECT_ROOT / "outputs" / "stage3" / "production_artifacts.json"
CORE_CONFIG_PATH = PROJECT_ROOT / "outputs" / "stage3" / "stage3_core_config.json"

EXACT_LABELS = ["3:0", "3:1", "3:2", "2:3", "1:3", "0:3"]
EXACT_COLS = ["p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3"]

_IT_CACHE_LOCK = threading.Lock()
_IT_CACHE: Dict[str, Any] = {}


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if np.isfinite(x) else default
    except Exception:
        return default


def _build_team_profiles(played_26: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Build 2026-27 season profiles (W-L, sets, league points, last5, home/away records)."""
    stats: Dict[str, Dict[str, Any]] = {}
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
                }

        h = stats[hc]
        a = stats[ac]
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
    # NOTE: `_apply_calibrator` already applies nonlinear logit-space `tail_alpha` compression!
    # Do NOT apply a second linear shrinkage pass here (fixes Stage-11 Audit BUG #1: -0.0022 LL).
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

        # Build 0-PLN deterministic post-match diagnostic recap for every played SuperLega match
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
                "acc_pct": round(100.0 * b["hits"] / b["n"], 1),
                "expected_pct": round(100.0 * b["exp_sum"] / b["n"], 1),
            })

    per_score_out = []
    for lbl in EXACT_LABELS:
        ps = per_score[lbl]
        ps["precision_pct"] = round(100.0 * ps["hits"] / ps["predicted"], 1) if ps["predicted"] > 0 else None
        per_score_out.append(ps)

    return {
        "n": n,
        "subtitle": "SuperLega 2026-27",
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
    """Build 0-PLN IT_M SuperLega player shock catalog from immutable data_clean PMS (<=2025-26)."""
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
        out.append(
            {
                "player_name": str(rec.get("player_name") or pkey).title(),
                "token_key": tok,
                "role": str(rec.get("role") or ""),
                "season": season,
                "pts_share": round(float(rec.get("pts_share") or 0.0), 4),
                "matches": int(rec.get("matches") or 0),
                "shock_logit": round(float(rec.get("shock_logit") or -0.14), 4),
                "source": "pms_prior_2025_26",
            }
        )
    out.sort(key=lambda x: (x["shock_logit"], -x["matches"]))
    return out


def build_it_m_bootstrap(force_refresh: bool = False) -> Dict[str, Any]:
    """Build complete SuperLega (IT_M) bootstrap payload matching PL_M PWA schema."""
    with _IT_CACHE_LOCK:
        if _IT_CACHE.get("payload") is not None and not force_refresh:
            return _IT_CACHE["payload"]

    res = run_it_m_live_update(live_path=DEFAULT_IT_LIVE_RESULTS_PATH)
    played_all, _, overlay_info = load_it_m_with_live_overlay(DEFAULT_IT_LIVE_RESULTS_PATH)
    upcoming_df: pd.DataFrame = res["upcoming"]
    ratings_df: pd.DataFrame = res["ratings"]
    audit = res["audit"]

    art = json.loads(ARTIFACTS_PATH.read_text(encoding="utf-8"))
    set_model_dict = art["final_set_models"]["IT_M"]
    set_model = CoherentBo5SetModel.from_dict(set_model_dict)
    cal_params = compute_it_m_preseason_calibrator(played_all)

    played_26 = played_all.loc[played_all["season"].astype(str) == "2026-27"].copy()
    profiles = _build_team_profiles(played_26)

    # Compute Stage-11 Consensus for IT_M upcoming fixtures (full Tier-1 >=2014-15 history, fixes >=2018-19 truncation)
    s9_map: Dict[str, Dict[str, Any]] = {}
    if not upcoming_df.empty:
        played_s9 = played_all.loc[
            (played_all["division_tier"] == 1) & (played_all["season"].astype(str) >= "2014-15")
        ].copy()
        s9_map = compute_stage9_consensus_for_upcoming(played_s9, upcoming_df, league_id="IT_M")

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
            ratings_list.append({
                "rank": rk,
                "club_id": cid,
                "team": str(r.get("team") or prof.get("team") or cid),
                "rating": round(rt, 1),
                "rd": round(rd, 1),
                "wins": int(prof.get("wins", 0)),
                "losses": int(prof.get("losses", 0)),
                "sets_for": int(prof.get("sets_for", 0)),
                "sets_against": int(prof.get("sets_against", 0)),
                "league_points": int(prof.get("league_points", 0)),
                "form": prof.get("form", []),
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

    # Build upcoming matches list matching PL_M schema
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
        is_premium = max(ph, pa) >= 0.65

        tp_dict = {
            "mean": round(_safe_float(r.get("tp_mean"), 182.0), 2),
            "median": round(_safe_float(r.get("tp_median"), 182.0), 2),
            "iqr_low": round(_safe_float(r.get("tp_iqr_low"), 160.0), 1),
            "iqr_high": round(_safe_float(r.get("tp_iqr_high"), 200.0), 1),
            "w3": round(p3s, 5),
            "w4": round(p4s, 5),
            "w5": round(p5s, 5),
            "mu3": round(_safe_float(r.get("tp_mu3"), 138.0), 2),
            "mu4": round(_safe_float(r.get("tp_mu4"), 184.0), 2),
            "mu5": round(_safe_float(r.get("tp_mu5"), 212.0), 2),
            "sd3": round(_safe_float(r.get("tp_sd3"), 8.01), 2),
            "sd4": round(_safe_float(r.get("tp_sd4"), 8.91), 2),
            "sd5": round(_safe_float(r.get("tp_sd5"), 9.88), 2),
        }

        h2h_all = h2h_index.get(tuple(sorted((hc, ac))), [])
        h2h_hw = sum(1 for x in h2h_all if x["winner_club_id"] == hc)
        h2h_aw = len(h2h_all) - h2h_hw

        rd_val = _safe_float(r.get("uncertainty_rd_sum"), _safe_float(r.get("rd_rss"), 99.5))
        rd_conf = "Wysoka" if rd_val <= 95.0 else ("Średnia" if rd_val <= 115.0 else "Niska")
        core_hca_val = _safe_float(r.get("core_hca_logit"), 0.0)
        pps_ewma_val = _safe_float(r.get("avg_pts_per_set_ewma"), 45.2)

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
            "open_match_exposure_pct": 0.0,
            "home_profile": profiles.get(hc, {}),
            "away_profile": profiles.get(ac, {}),
            "h2h_summary": {"total": len(h2h_all), "home_wins": h2h_hw, "away_wins": h2h_aw},
            "h2h": {"recent": list(reversed(h2h_all[-6:]))},
            "lineup_info": {"venue_name": str(r.get("venue") or "")},
            "ai_insight": ai_insights_it.get(mid),
        }
        matches_list.append(item)
        match_details[mid] = item

    # Settled results map for Ty vs Model AI auto-settlement
    settled_results: Dict[str, Dict[str, Any]] = {}
    for _, r in played_26.iterrows():
        hs, as_ = int(r["home_sets"]), int(r["away_sets"])
        settled_results[str(r["match_id"])] = {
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
    it_m_oos_bench = {
        "n": 1749,
        "subtitle": "SuperLega A1 (2017–2026)",
        "winner_hits": 1301,
        "winner_acc_pct": 74.4,
        "exact_top1_hits": 611,
        "exact_top1_pct": 34.9,
        "exact_top2_pct": 61.6,
        "hcp_m15_hits": 1297,
        "hcp_m15_acc_pct": 74.2,
        "sets_acc_pct": 42.1,
        "auc": 0.8211,
        "log_loss": 0.5108,
        "exact_rps": 0.1574,
        "confidence_buckets": [
            {"key": "50_65", "label": "50–65%", "n": 512, "acc_pct": 58.6, "expected_pct": 57.9},
            {"key": "65_80", "label": "65–80%", "n": 643, "acc_pct": 73.1, "expected_pct": 72.4},
            {"key": "80_plus", "label": "80%+", "n": 594, "acc_pct": 89.4, "expected_pct": 88.2},
        ],
        "per_score": [],
    }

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
            "static_mode": False,
        },
        "matches": matches_list,
        "match_details": match_details,
        "ratings": ratings_list,
        "clubs": [{"club_id": r["club_id"], "team": r["team"]} for r in ratings_list],
        "settled_results": settled_results,
        "ai_insights": ai_insights_it,
        "post_match_recaps": it_recaps,
        "players": it_players,
        "model_accuracy": {
            "pl_m_2026_27_live": live_acc,
            "pl_m_oos": it_m_oos_bench,
            "it_m_2026_27_live": live_acc,
            "it_m_oos": it_m_oos_bench,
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
