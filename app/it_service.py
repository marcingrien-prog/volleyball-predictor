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
    evaluate_paired_ai_ab,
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
from app.stage9_models.glicko2_v2 import IT_M_TIER1_SET_MODEL_V9, TOTAL_POINTS_MODEL_V10
from src.stage2.betting_math import (
    DEFAULT_EV_ANOMALY_THRESHOLD,
    DEFAULT_KELLY_FRAC,
    DEFAULT_PER_MATCH_CAP,
    DEFAULT_TAX_RATE,
    MARKET_KELLY_MULT,
    MARKET_MAX_BET_PCT,
    MARKET_MIN_EV,
    ou_line_density,
    price_market,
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
from src.stage2.set_model import CoherentBo5SetModel, compute_causal_seasonal_sweep_bias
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

    ordered_table = sorted(
        stats.values(),
        key=lambda st: (
            int(st["league_points"]),
            int(st["wins"]),
            float("inf") if int(st["sets_against"]) == 0 and int(st["sets_for"]) > 0 else (
                int(st["sets_for"]) / max(int(st["sets_against"]), 1)
            ),
        ),
        reverse=True,
    )
    for trk, st in enumerate(ordered_table, start=1):
        st["table_rank"] = trk
    return stats


def _compute_it_live_accuracy(
    played_all: pd.DataFrame,
    cal_params: Dict[str, Any],
    set_model: CoherentBo5SetModel,
    *,
    v9_live_p_home: Optional[Dict[str, float]] = None,
    tp_model: Optional[ThreeModalTotalPointsModel] = None,
    ai_insights_it: Optional[Dict[str, Dict[str, Any]]] = None,
    it_external_cups: Optional[Dict[str, Dict[str, Any]]] = None,
    ai_match_tags: Optional[Dict[str, str]] = None,
    precomputed_glicko_played: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Compute strictly causal walk-forward accuracy on 2026-27 played SuperLega matches.
    Evaluates primary `v9_Champion_1C` (retaining `baseline_1c_v1`), full O/U audit, AUC, Top-3,
    and enriched post-match recaps matching PL_M schema parity.
    """
    played_26 = played_all.loc[played_all["season"].astype(str) == "2026-27"].copy()
    if played_26.empty:
        return {"n": 0, "winner_acc_pct": 0.0, "exact_top1_pct": 0.0, "exact_top2_pct": 0.0, "recent_checked": []}

    if precomputed_glicko_played is not None and len(precomputed_glicko_played) == len(played_all):
        raw_df = precomputed_glicko_played
    else:
        core_cfg = json.loads(CORE_CONFIG_PATH.read_text(encoding="utf-8"))
        gcfg = Glicko2Config(**(core_cfg.get("glicko2") or core_cfg.get("glicko2_config") or {}))
        g = Glicko2ContinuousMargin(gcfg)
        raw_df, _ = g.run_causal(played_all, None)

    mask_26 = played_all["season"].astype(str).to_numpy() == "2026-27"
    p26 = played_all.loc[mask_26].reset_index(drop=True)
    r26 = raw_df.loc[mask_26].reset_index(drop=True)
    n = len(p26)

    diff_logit = r26["glicko_diff_logit"].to_numpy(dtype=float)
    hca_logit_arr = r26["glicko_hca_logit"].to_numpy(dtype=float)
    is_neu = p26["is_neutral_venue"].fillna(False).to_numpy(dtype=bool) if "is_neutral_venue" in p26.columns else np.zeros(n, dtype=bool)
    cal_logits, cal_hca_arr = _apply_calibrator(diff_logit, hca_logit_arr, is_neu, cal_params)
    p_home_base = np.clip(_sigmoid_arr(cal_logits), 1e-6, 1.0 - 1e-6)

    hca_col = np.asarray(cal_hca_arr, dtype=float)
    rd_rss_arr = np.sqrt(r26["glicko_home_rd"].to_numpy(float) ** 2 + r26["glicko_away_rd"].to_numpy(float) ** 2)

    # Legacy 1C_v1 baseline metrics for transparent comparison
    set_pred_base = set_model.predict_from_match_prob(p_home_base, hca_match_logit=hca_col, rd_rss=rd_rss_arr)
    probs6_base = np.asarray(set_pred_base["p_exact"], dtype=float)
    y_h_arr = (p26["home_sets"].to_numpy(dtype=int) > p26["away_sets"].to_numpy(dtype=int)).astype(np.int64)
    y_ex_arr = np.array(
        [EXACT_LABELS.index(f"{int(hs)}:{int(as_)}") if f"{int(hs)}:{int(as_)}" in EXACT_LABELS else 0 for hs, as_ in zip(p26["home_sets"], p26["away_sets"])],
        dtype=np.int64,
    )
    base_win_hits = int(((p_home_base >= 0.5).astype(np.int64) == y_h_arr).sum())
    base_ll = float(-np.mean(y_h_arr * np.log(p_home_base) + (1.0 - y_h_arr) * np.log(1.0 - p_home_base)))
    base_brier = float(np.mean((p_home_base - y_h_arr) ** 2))
    y_oh_b = np.zeros_like(probs6_base)
    y_oh_b[np.arange(n), y_ex_arr] = 1.0
    base_rps = float(
        np.mean(np.sum((np.cumsum(probs6_base, axis=1)[:, :-1] - np.cumsum(y_oh_b, axis=1)[:, :-1]) ** 2, axis=1) / 5.0)
    )

    # Primary production model: strictly causal v9_Champion_1C when trace covers 2026-27
    v9_map = v9_live_p_home or {}
    mids_26 = p26["match_id"].astype(str).tolist()
    v9_cov = sum(1 for m in mids_26 if m in v9_map)
    if v9_cov >= max(1, int(0.8 * n)):
        p_home_clipped = np.clip(
            np.array([float(v9_map.get(m, p_home_base[i])) for i, m in enumerate(mids_26)], dtype=float),
            1e-6,
            1.0 - 1e-6,
        )
        model_evaluated = "v9_Champion_1C"
        set_pred_all = set_model.predict_from_match_prob(p_home_clipped, hca_match_logit=hca_col, rd_rss=rd_rss_arr)
        probs6_all = np.asarray(set_pred_all["p_exact"], dtype=float)
    else:
        p_home_clipped = p_home_base
        model_evaluated = "1C_v1"
        probs6_all = probs6_base

    # Live O/U Total Points Audit on real SuperLega set_scores + causal seasonal sweep_bias
    p_sets_all = np.column_stack([
        probs6_all[:, 0] + probs6_all[:, 5],
        probs6_all[:, 1] + probs6_all[:, 4],
        probs6_all[:, 2] + probs6_all[:, 3],
    ])
    y_sets_it = (p26["home_sets"].to_numpy(dtype=int) + p26["away_sets"].to_numpy(dtype=int))
    causal_sweep_bias = compute_causal_seasonal_sweep_bias(
        (y_sets_it == 3).astype(np.float64),
        p_sets_all[:, 0],
        prior_n=35.0,
    )
    ou_audit: Dict[str, Any] = {"n": 0}
    tp_mean_by_idx: Dict[int, float] = {}
    if tp_model is not None and "set_scores_valid" in p26.columns:
        ou_mask = p26["set_scores_valid"].fillna(False).astype(bool).to_numpy(copy=True)
        y_pts_all = pd.to_numeric(p26.get("total_points_true"), errors="coerce").to_numpy(dtype=np.float64)
        ou_mask = ou_mask & np.isfinite(y_pts_all) & (y_pts_all >= 75.0)
        n_ou = int(ou_mask.sum())
        if n_ou > 0:
            # Apply day-batched strictly causal seasonal sweep adaptation on live IT_M O/U audit
            p_sets_eff = p_sets_all.copy()
            obs3_hist: List[float] = []
            prd3_hist: List[float] = []
            idx_s = 0
            while idx_s < n:
                cd_s = str(p26.iloc[idx_s]["date"])[:10]
                j_s = idx_s + 1
                while j_s < n and str(p26.iloc[j_s]["date"])[:10] == cd_s:
                    j_s += 1
                sw_b = compute_causal_seasonal_sweep_bias(
                    np.asarray(obs3_hist, dtype=np.float64),
                    np.asarray(prd3_hist, dtype=np.float64),
                    prior_n=35.0,
                )
                if abs(sw_b) > 1e-6:
                    sm_m = float(np.exp(sw_b))
                    for ii_s in range(idx_s, j_s):
                        row_p = probs6_all[ii_s]
                        phs = row_p[0] + row_p[1] + row_p[2]
                        pas = row_p[3] + row_p[4] + row_p[5]
                        hv = np.array([row_p[0] * sm_m, row_p[1], row_p[2]])
                        hv = hv / max(float(hv.sum()), 1e-12) * phs
                        av = np.array([row_p[3], row_p[4], row_p[5] * sm_m])
                        av = av / max(float(av.sum()), 1e-12) * pas
                        p_sets_eff[ii_s, 0] = hv[0] + av[2]
                        p_sets_eff[ii_s, 1] = hv[1] + av[1]
                        p_sets_eff[ii_s, 2] = hv[2] + av[0]
                for ii_s in range(idx_s, j_s):
                    obs3_hist.append(1.0 if y_sets_it[ii_s] == 3 else 0.0)
                    prd3_hist.append(float(p_sets_all[ii_s, 0]))
                idx_s = j_s

            tp_out = tp_model.predict_params(
                p26.loc[ou_mask],
                p_home_clipped[ou_mask],
                p_sets_eff[ou_mask, 0],
                p_sets_eff[ou_mask, 1],
                p_sets_eff[ou_mask, 2],
                avg_pps=pd.to_numeric(p26.loc[ou_mask].get("avg_pts_per_set_ewma"), errors="coerce").to_numpy(dtype=np.float64)
                if "avg_pts_per_set_ewma" in p26.columns
                else None,
            )
            y_ou = y_pts_all[ou_mask]
            mu_ou = tp_out["tp_mean"]
            p_o180 = tp_out["p_over_180_5"]
            y_o180 = (y_ou > 180.5).astype(np.int64)
            ou_audit = {
                "n": n_ou,
                "mae_pts": round(float(np.mean(np.abs(y_ou - mu_ou))), 2),
                "bias_pts": round(float(np.mean(mu_ou - y_ou)), 2),
                "ou_180_5_acc_pct": round(100.0 * float(np.mean((p_o180 >= 0.5).astype(np.int64) == y_o180)), 1),
                "ou_180_5_brier": round(float(np.mean((p_o180 - y_o180) ** 2)), 4),
            }
            for k_ou, ii in enumerate(np.flatnonzero(ou_mask)):
                tp_mean_by_idx[int(ii)] = float(mu_ou[k_ou])

    # Exact ROC AUC
    auc_val: Optional[float] = None
    pos = int(y_h_arr.sum())
    neg = n - pos
    if pos > 0 and neg > 0:
        ranks = pd.Series(p_home_clipped).rank(method="average").to_numpy()
        auc_val = round(float((ranks[y_h_arr == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg)), 4)

    w_hits = 0
    ex1_hits = 0
    ex2_hits = 0
    ex3_hits = 0
    hcp_hits = 0
    sets_hits = 0
    top1_prob_sum = 0.0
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

    stored_recaps = read_post_match_recaps_latest(DEFAULT_IT_POST_MATCH_RECAPS_PATH)
    post_match_recaps: Dict[str, Dict[str, Any]] = {}
    ai_map = ai_insights_it or {}
    cups_map = it_external_cups or {}

    for i in range(n):
        row = p26.iloc[i]
        mid_i = str(row["match_id"])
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
        pred_ex3 = EXACT_LABELS[int(order[2])]
        top1_prob_sum += float(probs6[int(order[0])])
        w_hit = (ph >= 0.5) == (y_home == 1)
        ex1_hit = pred_ex1 == actual_sc
        ex2_hit = ex1_hit or (pred_ex2 == actual_sc)
        ex3_hit = ex2_hit or (pred_ex3 == actual_sc)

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
        ex3_hits += int(ex3_hit)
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
            d_str = str(row["date"])[:10]
            hc_i = str(row["home_club_id"])
            ac_i = str(row["away_club_id"])
            fat_h = compute_deterministic_cup_fatigue(club_id=hc_i, match_date=d_str, cups_by_key=cups_map) if cups_map else None
            fat_a = compute_deterministic_cup_fatigue(club_id=ac_i, match_date=d_str, cups_by_key=cups_map) if cups_map else None
            diag = build_post_match_diagnostics(
                match_id=mid_i,
                date=str(row["date"]),
                home_team=str(row["home_team"]),
                away_team=str(row["away_team"]),
                home_club_id=hc_i,
                away_club_id=ac_i,
                home_sets=hs,
                away_sets=as_,
                set_scores=ss_strs,
                p_home=ph,
                p_exact=[float(x) for x in probs6],
                tp_mean=tp_mean_by_idx.get(i),
                ai_snapshot=ai_map.get(mid_i),
                fatigue_home=fat_h,
                fatigue_away=fat_a,
            )
            post_match_recaps[mid_i] = merge_recap(diag, stored_recaps.get(mid_i))
        except Exception:
            pass
        recent_checked.append({
            "match_id": mid_i,
            "date": str(row["date"]),
            "home_team": str(row["home_team"]),
            "away_team": str(row["away_team"]),
            "actual_score": actual_sc,
            "pred_winner_team": str(row["home_team"]) if ph >= 0.5 else str(row["away_team"]),
            "pred_winner_prob": round(fav_p, 4),
            "pred_exact": pred_ex1,
            "pred_exact_prob": round(float(probs6[int(order[0])]), 4),
            "pred_top2": [pred_ex1, pred_ex2],
            "winner_hit": bool(w_hit),
            "exact_top1_hit": bool(ex1_hit),
            "exact_top2_hit": bool(ex2_hit),
            "ai_ab_tag": (ai_match_tags or {}).get(mid_i),
        })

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

    ll_mean = float(np.mean(ll_list))
    brier_mean = float(np.mean(brier_list))
    rps_mean = float(np.mean(rps_list))

    return {
        "label": "SuperLega 2026-27 (Live)",
        "model_evaluated": model_evaluated,
        "n": n,
        "subtitle": f"SuperLega 2026-27 na żywo — {model_evaluated} (stan po {n} meczach)",
        "winner_hits": w_hits,
        "winner_acc_pct": round(100.0 * w_hits / n, 1),
        "exact_top1_hits": ex1_hits,
        "exact_top1_pct": round(100.0 * ex1_hits / n, 1),
        "exact_top1_expected_pct": round(100.0 * top1_prob_sum / n, 1),
        "exact_top2_hits": ex2_hits,
        "exact_top2_pct": round(100.0 * ex2_hits / n, 1),
        "exact_top3_pct": round(100.0 * ex3_hits / n, 1),
        "hcp_m15_hits": hcp_hits,
        "hcp_m15_acc_pct": round(100.0 * hcp_hits / n, 1),
        "sets_hits": sets_hits,
        "sets_acc_pct": round(100.0 * sets_hits / n, 1),
        "log_loss": round(ll_mean, 4),
        "brier": round(brier_mean, 4),
        "auc": auc_val,
        "exact_rps": round(rps_mean, 4),
        "baseline_1c_v1": {
            "winner_hits": base_win_hits,
            "winner_acc_pct": round(100.0 * base_win_hits / n, 1),
            "log_loss": round(base_ll, 4),
            "brier": round(base_brier, 4),
            "exact_rps": round(base_rps, 4),
            "delta_acc_pp": round(100.0 * (w_hits - base_win_hits) / n, 2),
            "delta_ll": round(ll_mean - base_ll, 4),
        },
        "causal_sweep_bias": round(float(causal_sweep_bias), 6),
        "ou_live_audit": ou_audit,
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
    played_all = res.get("played")
    if played_all is None:
        played_all, _, _ = load_it_m_with_live_overlay(DEFAULT_IT_LIVE_RESULTS_PATH)
    played_glicko_pre = res.get("played_glicko")
    upcoming_df: pd.DataFrame = res["upcoming"]
    ratings_df: pd.DataFrame = res["ratings"]
    audit = res["audit"]

    # Stage-12 v10.0 True Tier-1 SuperLega CoherentBo5SetModel + Active avg_pps ThreeModalTotalPointsModel
    set_model_base = CoherentBo5SetModel.from_dict(dict(IT_M_TIER1_SET_MODEL_V9))
    tp_model = ThreeModalTotalPointsModel.from_dict(TOTAL_POINTS_MODEL_V10)
    cal_params = compute_it_m_preseason_calibrator(played_all)

    team_box_stats = read_team_stats_latest(DEFAULT_IT_TEAM_STATS_PATH)
    it_external_cups = read_external_cups_latest(DEFAULT_IT_EXTERNAL_CUPS_PATH)
    ai_insights_it = read_ai_insights_latest(DEFAULT_IT_AI_INSIGHTS_PATH)

    played_26 = played_all.loc[played_all["season"].astype(str) == "2026-27"].copy()
    profiles = _build_team_profiles(played_26, team_box_stats=team_box_stats)

    # Compute Stage-12 Consensus + live 2026-27 causal trace FIRST so seasonal sweep_bias is strictly causal
    s9_map: Dict[str, Dict[str, Any]] = {}
    s9_live_trace: Dict[str, Any] = {}
    if not upcoming_df.empty:
        played_s9 = played_all.loc[
            (played_all["division_tier"] == 1) & (played_all["season"].astype(str) >= "2014-15")
        ].copy()
        s9_map = compute_stage9_consensus_for_upcoming(
            played_s9,
            upcoming_df,
            league_id="IT_M",
            glicko2_history_df=played_all,
            live_trace_out=s9_live_trace,
        )

    it_ai_ab_report, _, it_ai_tags = evaluate_paired_ai_ab(played_all, ai_insights_it)
    live_acc = _compute_it_live_accuracy(
        played_all,
        cal_params,
        set_model_base,
        v9_live_p_home=s9_live_trace.get("v9_p_home"),
        tp_model=tp_model,
        ai_insights_it=ai_insights_it,
        it_external_cups=it_external_cups,
        ai_match_tags=it_ai_tags,
        precomputed_glicko_played=played_glicko_pre,
    )
    it_recaps = live_acc.pop("post_match_recaps", {}) if isinstance(live_acc, dict) else {}

    # Apply strictly causal seasonal sweep_bias from played 2026-27 matches to upcoming IT_M projection
    set_model = CoherentBo5SetModel.from_dict(set_model_base.to_dict())
    set_model.sweep_bias = float(live_acc.get("causal_sweep_bias") or 0.0)
    set_model_dict = set_model.to_dict()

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
        from app.league_common import compute_club_momentum_trends

        final_r_it = {str(r["club_id"]): _safe_float(r["rating"], 1500.0) for _, r in rdf.iterrows()}
        trends_it = compute_club_momentum_trends(played_26, final_r_it, max_points=10)
        for idx, r in rdf.iterrows():
            cid = str(r["club_id"])
            rk = idx + 1
            rt = _safe_float(r["rating"], 1500.0)
            rd = _safe_float(r["rd"], 65.0)
            rank_by_club[cid] = rk
            rating_by_club[cid] = rt
            prof = profiles.get(cid, {})
            tr_series = trends_it.get(cid, [round(rt, 1)])
            if prof:
                prof["rank"] = rk
                prof["rating"] = round(rt, 1)
                prof["rd"] = round(rd, 1)
                prof["rating_trend"] = tr_series
            ratings_list.append({
                "rank": rk,
                "table_rank": int(prof.get("table_rank", rk)),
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
                "rating_trend": tr_series,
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

        from app.league_common import build_motivation_flags, detect_playoff_return_leg

        h_prof = profiles.get(hc, {})
        a_prof = profiles.get(ac, {})
        n_clubs_it = len(pts_sorted)
        is_po_match = bool("_PO_" in mid or str(r.get("phase") or "").lower().startswith("play"))
        motivation_flags = build_motivation_flags(
            home_profile=h_prof,
            away_profile=a_prof,
            home_fallback_rank=hrk,
            away_fallback_rank=ark,
            cut_top8=cut_top8,
            cut_rel=cut_rel,
            n_clubs=n_clubs_it,
            regular_season_games=22,
            late_window_games=6,
            is_playoff=is_po_match,
        )

        playoff_return_leg, clinch_telemetry = detect_playoff_return_leg(
            is_playoff=is_po_match,
            match_date_str=m_date_str,
            home_club_id=hc,
            h2h_recent=list(reversed(h2h_all[-6:])),
            p_3_0=float(r["p_3_0"]),
            p_3_1=float(r["p_3_1"]),
            p_3_2=float(r["p_3_2"]),
            p_2_3=float(r["p_2_3"]),
            p_1_3=float(r["p_1_3"]),
            p_0_3=float(r["p_0_3"]),
        )

        context_guards = {
            "favorite_trap_risk": fav_trap_risk,
            "cev_home": cev_h.get("summary_pl") if cev_h.get("has_fatigue") else None,
            "cev_away": cev_a.get("summary_pl") if cev_a.get("has_fatigue") else None,
            "sandwich_risk": bool(cev_h.get("sandwich_rotation_risk") or cev_a.get("sandwich_rotation_risk")),
            "motivation_flags": motivation_flags,
            "playoff_return_leg_guard": playoff_return_leg,
            "clinch_telemetry": clinch_telemetry,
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
            "ai_ab_comparison": it_ai_ab_report,
            "all_oos": shared_bench.get("all_oos"),
            "holdout": shared_bench.get("holdout"),
        },
        "audit_log": [audit],
        "artifacts": {
            "league_id": "IT_M",
            "country": "IT",
            "set_model": set_model_dict,
            "set_model_pl_m": set_model_dict,
            "total_points_model": tp_model.to_dict(),
            "calibrator": cal_params,
        },
    }

    with _IT_CACHE_LOCK:
        _IT_CACHE["payload"] = payload
    return payload


def _it_detail_to_row(det: Dict[str, Any]) -> pd.Series:
    ex_map = {str(x["score"]): float(x["prob"]) for x in (det.get("exact_scores") or [])}
    tp = det.get("tp") or {}
    return pd.Series(
        {
            "match_id": det["match_id"],
            "date": det["date"],
            "home_club_id": det["home_club_id"],
            "away_club_id": det["away_club_id"],
            "home_team": det["home_team"],
            "away_team": det["away_team"],
            "country": "IT",
            "gender": "M",
            "division_tier": 1,
            "is_post_covid": 1,
            "p_home": float(det.get("p_home_exact", det["p_home"])),
            "p_away": 1.0 - float(det.get("p_home_exact", det["p_home"])),
            "p_home_m15": float(det.get("p_home_m15", 0.5)),
            "p_away_m15": float(det.get("p_away_m15", 0.5)),
            "p_3_0": ex_map.get("3:0", 0.20),
            "p_3_1": ex_map.get("3:1", 0.18),
            "p_3_2": ex_map.get("3:2", 0.12),
            "p_2_3": ex_map.get("2:3", 0.12),
            "p_1_3": ex_map.get("1:3", 0.18),
            "p_0_3": ex_map.get("0:3", 0.20),
            "tp_w3": float(tp.get("w3", det.get("p_3sets", 0.40))),
            "tp_w4": float(tp.get("w4", det.get("p_4sets", 0.36))),
            "tp_w5": float(tp.get("w5", det.get("p_5sets", 0.24))),
            "tp_mu3": float(tp.get("mu3", 138.0)),
            "tp_mu4": float(tp.get("mu4", 183.0)),
            "tp_mu5": float(tp.get("mu5", 211.0)),
            "tp_sd3": float(tp.get("sd3", 8.0)),
            "tp_sd4": float(tp.get("sd4", 8.9)),
            "tp_sd5": float(tp.get("sd5", 9.9)),
            "tp_mean": float(tp.get("mean", 178.0)),
            "tp_median": float(tp.get("median", 180.0)),
            "tp_iqr_low": float(tp.get("iqr_low", 145.0)),
            "tp_iqr_high": float(tp.get("iqr_high", 198.0)),
            "p_over_175_5": float(tp.get("p_over_175_5", 0.55)),
            "p_over_180_5": float(tp.get("p_over_180_5", 0.48)),
            "p_over_185_5": float(tp.get("p_over_185_5", 0.40)),
            "core_hca_logit": float(det.get("core_hca_logit", 0.0)),
            "uncertainty_rd_sum": float(det.get("rd_rss_exact", det.get("rd_sum", 100.0))),
            "avg_pts_per_set_ewma": float(det.get("avg_pts_per_set_ewma", 45.2)),
            "model_mode": str(det.get("model_mode", "v9_Champion_1C")),
        }
    )


def compute_it_shock(req: Any) -> Dict[str, Any]:
    """Coherent 1C shock & AI overlay recalculation for IT_M SuperLega matches."""
    from app.coherent_overlay import compute_coherent_overlay, serialize_compact_1c_snapshot

    boot = build_it_m_bootstrap()
    det = (boot.get("match_details") or {}).get(req.match_id)
    if not det:
        raise KeyError(f"Nie znaleziono meczu SuperLegi {req.match_id!r}.")
    art = boot.get("artifacts") or {}
    set_model = CoherentBo5SetModel.from_dict(art["set_model"])
    tp_model = ThreeModalTotalPointsModel.from_dict(art["total_points_model"])
    row = _it_detail_to_row(det)
    ai_rec = (boot.get("ai_insights") or {}).get(req.match_id)
    snap, meta = compute_coherent_overlay(
        row=row,
        set_model=set_model,
        tp_model=tp_model,
        home_absent=list(req.home_absent),
        away_absent=list(req.away_absent),
        ai_insight=ai_rec,
        ai_mode=str(req.ai_mode),
        allow_top1_opposite_stack=bool(req.allow_top1_opposite_stack),
    )
    out = serialize_compact_1c_snapshot(snap, base_p_home=float(row["p_home"]))
    out["match_id"] = req.match_id
    out["league_id"] = "IT_M"
    out["has_shock"] = bool(meta.get("has_manual_shock"))
    out["ai_applied"] = bool(meta.get("has_ai_adjustment"))
    out["delta_shock_logit"] = float(meta.get("delta_shock_logit", 0.0))
    out["delta_ai_logit"] = float(meta.get("delta_ai_logit", 0.0))
    out["delta_total_logit"] = float(meta.get("delta_total_logit", 0.0))
    out["prob_source"] = str(meta.get("prob_source", "raw_1c"))
    out["warnings"] = list(snap.get("warnings") or [])
    out["resolved_tags"] = list(snap.get("resolved_tags") or [])
    out["rd_sum"] = float(out.get("rd_sum_eff", det.get("rd_sum", 100.0)))
    return out


def compute_it_ou(req: Any) -> Dict[str, Any]:
    """Coherent 3-modal Over/Under evaluation for any custom line on IT_M SuperLega matches."""
    from app.schemas import ShockRequest
    from src.stage2.metrics import gaussian_mixture_cdf

    sh = compute_it_shock(
        ShockRequest(
            match_id=req.match_id,
            home_absent=req.home_absent,
            away_absent=req.away_absent,
            allow_top1_opposite_stack=req.allow_top1_opposite_stack,
            ou_line=req.line,
            ai_mode=req.ai_mode,
        )
    )
    tp = sh["tp"]
    w = np.array([[tp["w3"], tp["w4"], tp["w5"]]], dtype=np.float64)
    mu = np.array([[tp["mu3"], tp["mu4"], tp["mu5"]]], dtype=np.float64)
    sd = np.array([[tp["sd3"], tp["sd4"], tp["sd5"]]], dtype=np.float64)
    p_under = float(gaussian_mixture_cdf(np.array([float(req.line)]), w, mu, sd)[0])
    p_over = float(np.clip(1.0 - p_under, 1e-6, 1.0 - 1e-6))
    p_under = float(np.clip(1.0 - p_over, 1e-6, 1.0 - 1e-6))
    return {
        "match_id": req.match_id,
        "line": float(req.line),
        "p_over": round(p_over, 4),
        "p_under": round(p_under, 4),
        "fair_odds_over": round(1.0 / p_over, 2),
        "fair_odds_under": round(1.0 / p_under, 2),
        "density": ou_line_density(
            tp["w3"], tp["w4"], tp["w5"],
            tp["mu3"], tp["mu4"], tp["mu5"],
            tp["sd3"], tp["sd4"], tp["sd5"],
            float(req.line),
        ),
        "tp": tp,
    }


def compute_it_price(req: Any) -> Dict[str, Any]:
    """Coherent 1C EV, devig, Bayesian shrink, and RD-aware Kelly pricing for IT_M SuperLega matches."""
    from app.schemas import ShockRequest

    boot = build_it_m_bootstrap()
    det = (boot.get("match_details") or {}).get(req.match_id)
    if not det:
        raise KeyError(f"Nie znaleziono meczu SuperLegi {req.match_id!r}.")
    sh = compute_it_shock(
        ShockRequest(
            match_id=req.match_id,
            home_absent=req.home_absent,
            away_absent=req.away_absent,
            allow_top1_opposite_stack=req.allow_top1_opposite_stack,
            ou_line=float(req.line or 180.5),
            ai_mode=req.ai_mode,
        )
    )
    mkt = str(req.market).lower()
    if mkt == "ml":
        probs = [sh["p_home"], sh["p_away"]]
        labels = ["home", "away"]
    elif mkt == "hcp_m15":
        if req.side == "away":
            probs = [sh["p_away_m15"], sh["p_home_p15"]]
            labels = ["away_m15", "home_p15"]
        else:
            probs = [sh["p_home_m15"], sh["p_away_p15"]]
            labels = ["home_m15", "away_p15"]
    elif mkt == "exact":
        probs = [float(x["prob"]) for x in sh["exact_scores"]]
        labels = [str(x["score"]) for x in sh["exact_scores"]]
    elif mkt == "ou":
        ou = compute_it_ou(
            type("OuReq", (), {
                "match_id": req.match_id,
                "line": float(req.line or 180.5),
                "home_absent": req.home_absent,
                "away_absent": req.away_absent,
                "allow_top1_opposite_stack": req.allow_top1_opposite_stack,
                "ai_mode": req.ai_mode,
            })()
        )
        probs = [ou["p_over"], ou["p_under"]]
        labels = [f"over_{float(req.line or 180.5)}", f"under_{float(req.line or 180.5)}"]
    else:
        p_ex = [float(x["prob"]) for x in sh["exact_scores"]]
        if mkt == "hcp_m25":
            probs = [p_ex[0], 1.0 - p_ex[0]] if req.side == "home" else [p_ex[5], 1.0 - p_ex[5]]
            labels = ["home_m25", "away_p25"] if req.side == "home" else ["away_m25", "home_p25"]
        elif mkt == "sets_ou_35":
            p3 = sh["p_3sets"]
            probs = [1.0 - p3, p3]
            labels = ["over_3.5", "under_3.5"]
        elif mkt == "sets_ou_45":
            p5 = sh["p_5sets"]
            probs = [p5, 1.0 - p5]
            labels = ["over_4.5", "under_4.5"]
        else:
            probs = [sh["p_3sets"], sh["p_4sets"], sh["p_5sets"]]
            labels = ["3_sets", "4_sets", "5_sets"]

    p32 = float(sh["exact_scores"][2]["prob"])
    p23 = float(sh["exact_scores"][3]["prob"])
    priced = price_market(
        probs=probs,
        odds=req.odds,
        labels=labels,
        market=mkt,
        rd_sum=float(sh.get("rd_sum", det.get("rd_sum", 100.0))),
        model_mode=str(det.get("model_mode", "v9_Champion_1C")),
        has_shock=bool(req.home_absent or req.away_absent),
        devig_method=req.devig,
        tax_rate=float(req.tax_rate),
        kelly_frac=float(req.kelly_frac),
        bankroll=float(req.bankroll),
        shrink_mode=str(req.shrink_mode),
        super_przewaga=bool(req.super_przewaga),
        exact_tiebreak_probs=(p32, p23),
        favorite_trap_risk=bool((det.get("context_guards") or {}).get("favorite_trap_risk")),
        ou_density_info=ou_line_density(
            sh["tp"]["w3"], sh["tp"]["w4"], sh["tp"]["w5"],
            sh["tp"]["mu3"], sh["tp"]["mu4"], sh["tp"]["mu5"],
            sh["tp"]["sd3"], sh["tp"]["sd4"], sh["tp"]["sd5"],
            float(req.line or 180.5),
        ) if mkt == "ou" else None,
        has_live_boxscore=False,
    )
    priced["match_id"] = req.match_id
    priced["league_id"] = "IT_M"
    priced["ai_applied"] = bool(sh.get("ai_applied", False))
    return priced
