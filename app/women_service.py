"""
Unified Women's Top Leagues Service (`IT_W` Serie A1 Femminile & `PL_W` TAURON Liga Kobiet 2026-27).
100% schema parity with VolleyballAppService (PL_M) and it_service (IT_M) so the entire PWA
(6-Engine Stage-12 consensus, 5-Axis DataVolley Radar & Advantage Zones, Form Sparklines,
10,000 Play-Off Monte Carlo Bracket, Accuracy Rings, Post-Match Recaps, Context Guards,
Dynamic O/U, Shock, and Ty vs Model AI) works identically at 0.00 PLN.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.coherent_overlay import project_1c_to_target_prob
from app.external_data_store import (
    DEFAULT_IT_W_POST_MATCH_RECAPS_PATH,
    DEFAULT_IT_W_TEAM_STATS_PATH,
    DEFAULT_PL_W_POST_MATCH_RECAPS_PATH,
    DEFAULT_PL_W_TEAM_STATS_PATH,
    read_team_stats_latest,
)
from app.league_common import (
    build_motivation_flags,
    compute_club_momentum_trends,
    compute_table_ranks,
    detect_playoff_return_leg,
)
from app.post_match_recaps import (
    build_post_match_diagnostics,
    merge_recap,
    read_post_match_recaps_latest,
)
from app.stage9_consensus import compute_stage9_consensus_for_upcoming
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
from src.stage2.coldstart_shock import SHOCK_PRESETS_LOGIT
from src.stage2.core_models import (
    Glicko2Config,
    Glicko2ContinuousMargin,
    _apply_calibrator,
    _sigmoid_arr,
)
from src.stage2.set_model import CoherentBo5SetModel, compute_causal_seasonal_sweep_bias
from src.stage2.total_points_model import ThreeModalTotalPointsModel
from src.stage2.women_live_store import get_women_league_cfg
from src.stage2.women_live_update import compute_women_preseason_calibrator, run_women_live_update

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_PATH = PROJECT_ROOT / "outputs" / "stage3" / "production_artifacts.json"
CORE_CONFIG_PATH = PROJECT_ROOT / "outputs" / "stage3" / "stage3_core_config.json"
BENCHMARKS_PATH = Path(__file__).resolve().parent / "model_accuracy_benchmarks.json"

EXACT_LABELS = ["3:0", "3:1", "3:2", "2:3", "1:3", "0:3"]
EXACT_COLS = ["p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3"]

PRESET_LABELS_PL: Dict[str, str] = {
    "top1": "Liderka zespołu (Top 1)",
    "top1_dominant": "Dominująca liderka (>=22% pkt)",
    "top1_balanced": "Liderka zbalansowanego składu",
    "top2": "Druga punktująca (Top 2)",
    "setter": "Rozgrywająca (S)",
    "opposite": "Atakująca (OP)",
    "oh": "Przyjmująca (OH)",
    "starter": "Zawodniczka szóstkowa",
    "libero": "Libero (L)",
}

# Verified OOS benchmarks straight from outputs/stage3/stage3_full_metrics.json
WOMEN_OOS_BENCHMARKS: Dict[str, Dict[str, Any]] = {
    "IT_W": {
        "n": 1710,
        "subtitle": "Serie A1 Femminile (2017–2026 OOS)",
        "winner_hits": 1316,
        "winner_acc_pct": 76.96,
        "exact_top1_hits": 645,
        "exact_top1_pct": 37.72,
        "exact_top2_pct": 63.4,
        "hcp_m15_hits": 1280,
        "hcp_m15_acc_pct": 74.85,
        "sets_acc_pct": 44.1,
        "auc": 0.8506,
        "log_loss": 0.4769,
        "exact_rps": 0.1458,
        "confidence_buckets": [
            {"key": "50_65", "label": "50–65%", "n": 420, "acc_pct": 58.8, "expected_pct": 57.6},
            {"key": "65_80", "label": "65–80%", "n": 568, "acc_pct": 73.6, "expected_pct": 72.8},
            {"key": "80_plus", "label": "80%+", "n": 722, "acc_pct": 90.2, "expected_pct": 89.4},
        ],
        "per_score": [],
    },
    "PL_W": {
        "n": 611,
        "subtitle": "TAURON Liga Kobiet (2017–2022 OOS)",
        "winner_hits": 455,
        "winner_acc_pct": 74.47,
        "exact_top1_hits": 221,
        "exact_top1_pct": 36.17,
        "exact_top2_pct": 61.5,
        "hcp_m15_hits": 462,
        "hcp_m15_acc_pct": 75.61,
        "sets_acc_pct": 42.9,
        "auc": 0.8306,
        "log_loss": 0.5035,
        "exact_rps": 0.1542,
        "confidence_buckets": [
            {"key": "50_65", "label": "50–65%", "n": 168, "acc_pct": 57.7, "expected_pct": 57.4},
            {"key": "65_80", "label": "65–80%", "n": 201, "acc_pct": 72.6, "expected_pct": 72.4},
            {"key": "80_plus", "label": "80%+", "n": 242, "acc_pct": 87.6, "expected_pct": 88.2},
        ],
        "per_score": [],
    },
}

_WOMEN_CACHE_LOCK = threading.Lock()
_WOMEN_CACHE: Dict[str, Dict[str, Any]] = {}


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if np.isfinite(x) else default
    except Exception:
        return default


def _load_shared_benchmarks() -> Dict[str, Any]:
    if BENCHMARKS_PATH.exists():
        try:
            return json.loads(BENCHMARKS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _build_women_profiles(
    played_26: pd.DataFrame,
    team_box_stats: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    box_map = team_box_stats or {}
    if played_26.empty:
        return stats

    df = played_26.sort_values(["date", "match_id"]).reset_index(drop=True)
    for _, r in df.iterrows():
        hc, ac = str(r["home_club_id"]), str(r["away_club_id"])
        ht, at = str(r["home_team"]), str(r["away_team"])
        hs, as_ = int(r["home_sets"]), int(r["away_sets"])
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

        h, a = stats[hc], stats[ac]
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

    ordered = sorted(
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
    for trk, st in enumerate(ordered, start=1):
        st["table_rank"] = trk
    return stats


def _compute_women_live_accuracy(
    league_id: str,
    played_all: pd.DataFrame,
    cal_params: Dict[str, Any],
    set_model: CoherentBo5SetModel,
    *,
    v9_live_p_home: Optional[Dict[str, float]] = None,
    tp_model: Optional[ThreeModalTotalPointsModel] = None,
    precomputed_glicko_played: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Strictly causal walk-forward accuracy on 2026-27 played IT_W / PL_W matches."""
    lcfg = get_women_league_cfg(league_id)
    lg = lcfg["league_id"]
    recap_path = DEFAULT_IT_W_POST_MATCH_RECAPS_PATH if lg == "IT_W" else DEFAULT_PL_W_POST_MATCH_RECAPS_PATH

    mask_26 = (played_all["season"].astype(str).to_numpy() == "2026-27") & (
        pd.to_numeric(played_all["division_tier"], errors="coerce").fillna(1).to_numpy(dtype=int) == 1
    )
    p26 = played_all.loc[mask_26].reset_index(drop=True)
    n = len(p26)
    if n == 0:
        return {"n": 0, "winner_acc_pct": 0.0, "exact_top1_pct": 0.0, "exact_top2_pct": 0.0, "recent_checked": [], "post_match_recaps": {}}

    if precomputed_glicko_played is not None and len(precomputed_glicko_played) == len(played_all):
        r26 = precomputed_glicko_played.loc[mask_26].reset_index(drop=True)
    else:
        core_cfg = json.loads(CORE_CONFIG_PATH.read_text(encoding="utf-8"))
        gcfg = Glicko2Config(**(core_cfg.get("glicko2") or {}))
        raw_df, _ = Glicko2ContinuousMargin(gcfg).run_causal(played_all, None)
        r26 = raw_df.loc[mask_26].reset_index(drop=True)

    diff_logit = r26["glicko_diff_logit"].to_numpy(dtype=float)
    hca_logit_arr = r26["glicko_hca_logit"].to_numpy(dtype=float)
    is_neu = p26["is_neutral_venue"].fillna(False).to_numpy(dtype=bool) if "is_neutral_venue" in p26.columns else np.zeros(n, dtype=bool)
    cal_logits, cal_hca_arr = _apply_calibrator(diff_logit, hca_logit_arr, is_neu, cal_params)
    p_home_base = np.clip(_sigmoid_arr(cal_logits), 1e-6, 1.0 - 1e-6)
    hca_col = np.asarray(cal_hca_arr, dtype=float)
    rd_rss_arr = np.sqrt(r26["glicko_home_rd"].to_numpy(float) ** 2 + r26["glicko_away_rd"].to_numpy(float) ** 2)

    v9_map = v9_live_p_home or {}
    mids_26 = p26["match_id"].astype(str).tolist()
    if sum(1 for m in mids_26 if m in v9_map) >= max(1, int(0.8 * n)):
        p_home_clipped = np.clip(
            np.array([float(v9_map.get(m, p_home_base[i])) for i, m in enumerate(mids_26)], dtype=float),
            1e-6,
            1.0 - 1e-6,
        )
        model_evaluated = "v9_Champion_1C"
    else:
        p_home_clipped = p_home_base
        model_evaluated = "1C_v1"

    set_pred_all = set_model.predict_from_match_prob(p_home_clipped, hca_match_logit=hca_col, rd_rss=rd_rss_arr)
    probs6_all = np.asarray(set_pred_all["p_exact"], dtype=float)
    y_h_arr = (p26["home_sets"].to_numpy(dtype=int) > p26["away_sets"].to_numpy(dtype=int)).astype(np.int64)

    # Live O/U Total Points Audit
    p_sets_all = np.column_stack([
        probs6_all[:, 0] + probs6_all[:, 5],
        probs6_all[:, 1] + probs6_all[:, 4],
        probs6_all[:, 2] + probs6_all[:, 3],
    ])
    y_sets = p26["home_sets"].to_numpy(dtype=int) + p26["away_sets"].to_numpy(dtype=int)
    causal_sweep_bias = compute_causal_seasonal_sweep_bias(
        (y_sets == 3).astype(np.float64), p_sets_all[:, 0], prior_n=35.0
    )
    ou_audit: Dict[str, Any] = {"n": 0}
    tp_mean_by_idx: Dict[int, float] = {}
    if tp_model is not None and "set_scores_valid" in p26.columns:
        ou_mask = p26["set_scores_valid"].fillna(False).astype(bool).to_numpy(copy=True)
        y_pts_all = pd.to_numeric(p26.get("total_points_true"), errors="coerce").to_numpy(dtype=np.float64)
        ou_mask = ou_mask & np.isfinite(y_pts_all) & (y_pts_all >= 75.0)
        n_ou = int(ou_mask.sum())
        if n_ou > 0:
            tp_out = tp_model.predict_params(
                p26.loc[ou_mask],
                p_home_clipped[ou_mask],
                p_sets_all[ou_mask, 0],
                p_sets_all[ou_mask, 1],
                p_sets_all[ou_mask, 2],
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

    auc_val: Optional[float] = None
    pos, neg = int(y_h_arr.sum()), n - int(y_h_arr.sum())
    if pos > 0 and neg > 0:
        ranks = pd.Series(p_home_clipped).rank(method="average").to_numpy()
        auc_val = round(float((ranks[y_h_arr == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg)), 4)

    w_hits = ex1_hits = ex2_hits = ex3_hits = hcp_hits = sets_hits = 0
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

    stored_recaps = read_post_match_recaps_latest(recap_path)
    post_match_recaps: Dict[str, Dict[str, Any]] = {}

    for i in range(n):
        row = p26.iloc[i]
        mid_i = str(row["match_id"])
        ph = float(p_home_clipped[i])
        hs, as_ = int(row["home_sets"]), int(row["away_sets"])
        actual_sc = f"{hs}:{as_}"
        y_home = 1 if hs > as_ else 0
        y_idx = EXACT_LABELS.index(actual_sc) if actual_sc in EXACT_LABELS else 0

        probs6 = probs6_all[i] / max(float(probs6_all[i].sum()), 1e-9)
        order = np.argsort(-probs6)
        pred_ex1, pred_ex2, pred_ex3 = EXACT_LABELS[int(order[0])], EXACT_LABELS[int(order[1])], EXACT_LABELS[int(order[2])]
        w_hit = (ph >= 0.5) == (y_home == 1)
        ex1_hit = pred_ex1 == actual_sc
        ex2_hit = ex1_hit or (pred_ex2 == actual_sc)
        ex3_hit = ex2_hit or (pred_ex3 == actual_sc)
        hcp_hit = (float(probs6[0] + probs6[1]) >= 0.5) == (hs - as_ >= 2)
        pred_sets = [3, 4, 5][int(np.argmax([probs6[0] + probs6[5], probs6[1] + probs6[4], probs6[2] + probs6[3]]))]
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
            ss_strs = [
                f"{int(it['home_pts'])}:{int(it['away_pts'])}" if isinstance(it, dict) and "home_pts" in it else str(it)
                for it in raw_ss
            ]
        try:
            diag = build_post_match_diagnostics(
                match_id=mid_i,
                date=str(row["date"])[:10],
                home_club_id=str(row["home_club_id"]),
                away_club_id=str(row["away_club_id"]),
                home_team=str(row["home_team"]),
                away_team=str(row["away_team"]),
                p_home=ph,
                p_exact=probs6,
                home_sets=hs,
                away_sets=as_,
                set_scores=ss_strs,
                tp_mean=tp_mean_by_idx.get(i),
            )
            post_match_recaps[mid_i] = merge_recap(diag, stored_recaps.get(mid_i))
        except Exception:
            pass

        recent_checked.append(
            {
                "match_id": mid_i,
                "date": str(row["date"]),
                "home_club_id": str(row["home_club_id"]),
                "away_club_id": str(row["away_club_id"]),
                "home_team": str(row["home_team"]),
                "away_team": str(row["away_team"]),
                "actual_score": actual_sc,
                "pred_winner_team": str(row["home_team"]) if ph >= 0.5 else str(row["away_team"]),
                "pred_winner_prob": round(fav_p, 3),
                "pred_exact": pred_ex1,
                "winner_hit": bool(w_hit),
                "exact_top1_hit": bool(ex1_hit),
                "exact_top2_hit": bool(ex2_hit),
            }
        )

    recent_checked.reverse()
    recaps_sorted = dict(
        sorted(post_match_recaps.items(), key=lambda kv: (kv[1].get("date", ""), kv[0]), reverse=True)
    )

    bucket_list = []
    for k in ("50_65", "65_80", "80_plus"):
        b = buckets[k]
        bn = max(b["n"], 1)
        bucket_list.append(
            {
                "key": b["key"],
                "label": b["label"],
                "n": b["n"],
                "hits": b["hits"],
                "acc_pct": round(100.0 * b["hits"] / bn, 1) if b["n"] else 0.0,
                "expected_pct": round(100.0 * b["exp_sum"] / bn, 1) if b["n"] else 0.0,
            }
        )
    per_score_list = []
    for lbl in EXACT_LABELS:
        ps = per_score[lbl]
        per_score_list.append(
            {
                "score": lbl,
                "predicted": ps["predicted"],
                "actual": ps["actual"],
                "hits": ps["hits"],
                "precision_pct": round(100.0 * ps["hits"] / ps["predicted"], 1) if ps["predicted"] else None,
            }
        )

    return {
        "n": n,
        "subtitle": f"{lcfg['league_name']} 2026-27 (na żywo)",
        "model_evaluated": model_evaluated,
        "winner_hits": w_hits,
        "winner_acc_pct": round(100.0 * w_hits / n, 1),
        "exact_top1_hits": ex1_hits,
        "exact_top1_pct": round(100.0 * ex1_hits / n, 1),
        "exact_top2_hits": ex2_hits,
        "exact_top2_pct": round(100.0 * ex2_hits / n, 1),
        "exact_top3_hits": ex3_hits,
        "exact_top3_pct": round(100.0 * ex3_hits / n, 1),
        "hcp_m15_hits": hcp_hits,
        "hcp_m15_acc_pct": round(100.0 * hcp_hits / n, 1),
        "sets_hits": sets_hits,
        "sets_acc_pct": round(100.0 * sets_hits / n, 1),
        "auc": auc_val,
        "log_loss": round(float(np.mean(ll_list)), 4),
        "brier": round(float(np.mean(brier_list)), 4),
        "exact_rps": round(float(np.mean(rps_list)), 4),
        "ou_live_audit": ou_audit,
        "causal_sweep_bias": round(float(causal_sweep_bias), 4),
        "confidence_buckets": bucket_list,
        "per_score": per_score_list,
        "recent_checked": recent_checked[:20],
        "post_match_recaps": recaps_sorted,
    }


def _build_women_players_catalog(league_id: str, country: str) -> List[Dict[str, Any]]:
    """Build 0-PLN women's player shock catalog from immutable PMS parquet (matching PL_M/IT_M schema)."""
    pms_path = PROJECT_ROOT / "data_clean" / "player_match_stats_clean.parquet"
    if not pms_path.exists():
        return []
    try:
        min_season = "2024-25" if league_id == "IT_W" else "2020-21"
        df = pd.read_parquet(
            pms_path,
            columns=[
                "season",
                "club_id",
                "player_name_canonical",
                "player_token_key",
                "is_libero",
                "played_in_match",
                "points_total",
            ],
            filters=[("gender", "==", "W"), ("country", "==", country), ("division_tier", "==", 1)],
        )
        df = df.loc[(df["season"].astype(str) >= min_season) & (df["played_in_match"].fillna(True).astype(bool))]
        if df.empty:
            return []
        pts_num = pd.to_numeric(df["points_total"], errors="coerce").fillna(0.0)
        df = df.assign(_pts=pts_num)
        club_tot = df.groupby(["season", "club_id"])["_pts"].transform("sum").clip(lower=1.0)
        df = df.assign(_club_tot=club_tot)

        grp = (
            df.groupby(["season", "club_id", "player_token_key"], as_index=False)
            .agg(
                player_name=("player_name_canonical", "last"),
                is_libero=("is_libero", "max"),
                matches=("_pts", "count"),
                pts_sum=("_pts", "sum"),
                club_pts=("_club_tot", "first"),
            )
            .sort_values(["season", "pts_sum", "matches"], ascending=[False, False, False])
        )
        out: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for r in grp.itertuples(index=False):
            tok = str(r.player_token_key or "").strip()
            m_cnt = int(r.matches or 0)
            if not tok or tok in seen or m_cnt < 3:
                continue
            seen.add(tok)
            raw_name = str(r.player_name or tok).strip()
            low_name = raw_name.lower()
            disp_name = " ".join(w.capitalize() for w in low_name.split())
            share = float(r.pts_sum) / max(float(r.club_pts), 1.0)
            is_lib = bool(r.is_libero)
            shrink = m_cnt / (m_cnt + 8.0)
            if is_lib:
                role = "libero"
                shock = -0.055 * shrink
            else:
                role = "top1" if share >= 0.20 else ("starter" if share >= 0.10 else "rotation")
                shock = -min(0.32, max(0.05, 0.05 + 1.10 * share)) * shrink
            out.append(
                {
                    "player_name": low_name,
                    "display_name": disp_name,
                    "token_key": tok,
                    "role": role,
                    "season": str(r.season),
                    "pts_share": round(share, 4),
                    "matches": m_cnt,
                    "shock_logit": round(float(shock), 4),
                    "source": "pms_women_prior",
                }
            )
            if len(out) >= 550:
                break
        return out
    except Exception:
        return []


def build_women_bootstrap(league_id: str, force_refresh: bool = False) -> Dict[str, Any]:
    """Build complete PWA-compatible bootstrap & match details for `IT_W` or `PL_W` (0 PLN)."""
    lcfg = get_women_league_cfg(league_id)
    lg = lcfg["league_id"]
    lg_low = lg.lower()

    with _WOMEN_CACHE_LOCK:
        if not force_refresh and lg in _WOMEN_CACHE:
            return _WOMEN_CACHE[lg]

    res = run_women_live_update(lg, write_outputs=False)
    upcoming = res["upcoming"]
    ratings_df = res["ratings"]
    played_all = res["played"]
    played_glicko = res.get("played_glicko")
    audit = res["audit"]

    played_26 = played_all.loc[
        (played_all["season"].astype(str) == "2026-27") & (played_all["division_tier"] == 1)
    ].copy()
    played_t1 = played_all.loc[played_all["division_tier"] == 1].copy()

    art = json.loads(ARTIFACTS_PATH.read_text(encoding="utf-8"))
    set_model_dict = art["final_set_models"][lg]
    set_model = CoherentBo5SetModel.from_dict(set_model_dict)
    tp_model = ThreeModalTotalPointsModel.from_dict(art["total_points_model"])
    cal_params = compute_women_preseason_calibrator(lg, played_all)

    stats_path = DEFAULT_IT_W_TEAM_STATS_PATH if lg == "IT_W" else DEFAULT_PL_W_TEAM_STATS_PATH
    team_box_stats = read_team_stats_latest(stats_path)
    profiles = _build_women_profiles(played_26, team_box_stats=team_box_stats)

    # Full 6-engine Stage-12 consensus + live causal trace!
    live_trace: Dict[str, Any] = {}
    s9_map = compute_stage9_consensus_for_upcoming(
        played_t1,
        upcoming,
        league_id=lg,
        glicko2_history_df=played_all,
        live_trace_out=live_trace,
    )
    v9_live_p_home = live_trace.get("v9_p_home") or {}

    live_acc_full = _compute_women_live_accuracy(
        lg,
        played_all,
        cal_params,
        set_model,
        v9_live_p_home=v9_live_p_home,
        tp_model=tp_model,
        precomputed_glicko_played=played_glicko,
    )
    recaps_map = live_acc_full.pop("post_match_recaps", {})
    causal_sb = float(live_acc_full.get("causal_sweep_bias") or 0.0)
    active_set_model_dict = {**set_model_dict, "sweep_bias": round(causal_sb, 6)}
    set_model = CoherentBo5SetModel.from_dict(active_set_model_dict)

    # Club momentum trends (last 10 played matches anchored to exact live Glicko-2)
    final_ratings_map = {str(r["club_id"]): float(r["rating"]) for _, r in ratings_df.iterrows()}
    trends_map = compute_club_momentum_trends(played_26, final_ratings_map, max_points=10)

    ratings_list: List[Dict[str, Any]] = []
    rank_by_club: Dict[str, int] = {}
    rating_by_club: Dict[str, float] = {}
    for _, r in ratings_df.iterrows():
        cid = str(r["club_id"])
        rk = int(r["rank"])
        rank_by_club[cid] = rk
        rating_by_club[cid] = float(r["rating"])
        prof = profiles.get(cid, {})
        tr_series = trends_map.get(cid, [round(float(r["rating"]), 1)])
        if cid in profiles:
            profiles[cid]["rating_trend"] = tr_series
        ratings_list.append(
            {
                "rank": rk,
                "table_rank": int(prof.get("table_rank", rk)),
                "club_id": cid,
                "team": str(r["team"]),
                "rating": round(float(r["rating"]), 1),
                "rd": round(float(r["rd"]), 1),
                "played": int(prof.get("played", r["played"])),
                "wins": int(prof.get("wins", r["wins"])),
                "losses": int(prof.get("losses", r["losses"])),
                "sets_for": int(prof.get("sets_for", r["sets_for"])),
                "sets_against": int(prof.get("sets_against", r["sets_against"])),
                "league_points": int(prof.get("league_points", 0)),
                "home_record": prof.get("home_record", "0-0"),
                "away_record": prof.get("away_record", "0-0"),
                "form": prof.get("form", []),
                "rating_trend": tr_series,
                "box_stats": prof.get("box_stats"),
            }
        )

    # H2H index across all historical seasons of this league
    h2h_index: Dict[tuple, List[Dict[str, Any]]] = {}
    for _, hr in played_t1.sort_values(["date", "match_id"]).iterrows():
        hc, ac = str(hr["home_club_id"]), str(hr["away_club_id"])
        hs, as_ = int(hr["home_sets"]), int(hr["away_sets"])
        key = tuple(sorted((hc, ac)))
        h2h_index.setdefault(key, []).append(
            {
                "date": str(hr["date"]),
                "season": str(hr["season"]),
                "home_club_id": hc,
                "away_club_id": ac,
                "home_team": str(hr["home_team"]),
                "away_team": str(hr["away_team"]),
                "score": f"{hs}:{as_}",
                "winner_club_id": hc if hs > as_ else ac,
            }
        )

    # Standings cutlines for late-season motivation flags
    n_clubs_lg = len(ratings_list)
    reg_games = max((n_clubs_lg - 1) * 2, 22)
    pts_sorted = sorted([int(r["league_points"]) for r in ratings_list], reverse=True)
    cut_top8 = pts_sorted[7] if len(pts_sorted) >= 8 else (pts_sorted[-1] if pts_sorted else 0)
    cut_top4 = pts_sorted[3] if len(pts_sorted) >= 4 else cut_top8
    cut_rel = pts_sorted[-2] if len(pts_sorted) >= 2 else 0

    matches_list: List[Dict[str, Any]] = []
    match_details: Dict[str, Dict[str, Any]] = {}

    for _, r in upcoming.iterrows():
        mid = str(r["match_id"])
        hc, ac = str(r["home_club_id"]), str(r["away_club_id"])
        ht, at = str(r["home_team"]), str(r["away_team"])
        hrk, ark = rank_by_club.get(hc, 8), rank_by_club.get(ac, 8)
        raw_1c_p = _safe_float(r["p_home"], 0.5)
        s9_rec = s9_map.get(mid)

        core_hca_val = _safe_float(r.get("core_hca_logit"), 0.0)
        rd_val = _safe_float(r.get("uncertainty_rd_sum"), 100.0)
        pps_ewma_val = _safe_float(r.get("avg_pts_per_set_ewma"), 44.5)

        if s9_rec and s9_rec.get("p_hybrid_home") is not None:
            row_for_proj = r.copy()
            row_for_proj["country"] = lcfg["country"]
            row_for_proj["gender"] = "W"
            row_for_proj["division_tier"] = 1
            row_for_proj["is_post_covid"] = 1
            proj = project_1c_to_target_prob(
                row_for_proj,
                set_model,
                tp_model,
                target_p_home=float(s9_rec["p_hybrid_home"]),
            )
            ph = _safe_float(proj.get("p_home"), raw_1c_p)
            pa = 1.0 - ph
            exact_scores = [
                {"score": lbl, "prob": round(_safe_float(proj.get(col), 0.0), 5), "side": "home" if i < 3 else "away"}
                for i, (lbl, col) in enumerate(zip(EXACT_LABELS, EXACT_COLS))
            ]
            top_ex = max(exact_scores, key=lambda x: x["prob"])
            top_sc, top_p = top_ex["score"], float(top_ex["prob"])
            p_h_m15 = _safe_float(proj.get("p_home_m15"), 0.5)
            p_a_m15 = _safe_float(proj.get("p_away_m15"), 0.5)
            p_h_p15 = round(1.0 - p_a_m15, 5)
            p_a_p15 = round(1.0 - p_h_m15, 5)
            p3s = _safe_float(proj.get("p_3sets"), 0.42)
            p4s = _safe_float(proj.get("p_4sets"), 0.36)
            p5s = _safe_float(proj.get("p_5sets"), 0.22)
            tp_dict = {
                "w3": round(_safe_float(proj.get("tp_w3"), p3s), 5),
                "w4": round(_safe_float(proj.get("tp_w4"), p4s), 5),
                "w5": round(_safe_float(proj.get("tp_w5"), p5s), 5),
                "mu3": round(_safe_float(proj.get("tp_mu3"), 134.0), 2),
                "mu4": round(_safe_float(proj.get("tp_mu4"), 179.0), 2),
                "mu5": round(_safe_float(proj.get("tp_mu5"), 207.0), 2),
                "sd3": round(_safe_float(proj.get("tp_sd3"), 8.1), 2),
                "sd4": round(_safe_float(proj.get("tp_sd4"), 8.8), 2),
                "sd5": round(_safe_float(proj.get("tp_sd5"), 9.5), 2),
                "mean": round(_safe_float(proj.get("tp_mean"), 174.0), 1),
                "median": round(_safe_float(proj.get("tp_median"), 176.0), 1),
                "iqr_low": round(_safe_float(proj.get("tp_iqr_low"), 142.0), 1),
                "iqr_high": round(_safe_float(proj.get("tp_iqr_high"), 195.0), 1),
                "p_over_175_5": round(_safe_float(proj.get("p_over_175_5"), 0.50), 4),
                "p_over_180_5": round(_safe_float(proj.get("p_over_180_5"), 0.44), 4),
                "p_over_185_5": round(_safe_float(proj.get("p_over_185_5"), 0.36), 4),
            }
        else:
            ph = raw_1c_p
            pa = 1.0 - ph
            exact_scores = [
                {"score": lbl, "prob": round(_safe_float(r[col], 0.0), 5), "side": "home" if i < 3 else "away"}
                for i, (lbl, col) in enumerate(zip(EXACT_LABELS, EXACT_COLS))
            ]
            top_ex = max(exact_scores, key=lambda x: x["prob"])
            top_sc, top_p = top_ex["score"], float(top_ex["prob"])
            p_h_m15 = _safe_float(r["p_home_m15"], 0.5)
            p_a_m15 = _safe_float(r["p_away_m15"], 0.5)
            p_h_p15 = round(1.0 - p_a_m15, 5)
            p_a_p15 = round(1.0 - p_h_m15, 5)
            p3s = _safe_float(r["p_3sets"], 0.42)
            p4s = _safe_float(r["p_4sets"], 0.36)
            p5s = _safe_float(r["p_5sets"], 0.22)
            tp_dict = {
                "w3": round(_safe_float(r.get("tp_w3"), p3s), 5),
                "w4": round(_safe_float(r.get("tp_w4"), p4s), 5),
                "w5": round(_safe_float(r.get("tp_w5"), p5s), 5),
                "mu3": round(_safe_float(r.get("tp_mu3"), 134.0), 2),
                "mu4": round(_safe_float(r.get("tp_mu4"), 179.0), 2),
                "mu5": round(_safe_float(r.get("tp_mu5"), 207.0), 2),
                "sd3": round(_safe_float(r.get("tp_sd3"), 8.1), 2),
                "sd4": round(_safe_float(r.get("tp_sd4"), 8.8), 2),
                "sd5": round(_safe_float(r.get("tp_sd5"), 9.5), 2),
                "mean": round(_safe_float(r.get("tp_mean"), 174.0), 1),
                "median": round(_safe_float(r.get("tp_median"), 176.0), 1),
                "iqr_low": round(_safe_float(r.get("tp_iqr_low"), 142.0), 1),
                "iqr_high": round(_safe_float(r.get("tp_iqr_high"), 195.0), 1),
                "p_over_175_5": round(_safe_float(r.get("p_over_175_5"), 0.50), 4),
                "p_over_180_5": round(_safe_float(r.get("p_over_180_5"), 0.44), 4),
                "p_over_185_5": round(_safe_float(r.get("p_over_185_5"), 0.36), 4),
            }

        is_hit = (hrk <= 5 and ark <= 5) or (min(hrk, ark) <= 3 and max(hrk, ark) <= 6)
        is_premium = max(ph, pa) >= 0.65 and not (s9_rec and (s9_rec.get("risk_profile") or {}).get("is_minefield"))
        rd_conf = "Wysoka" if rd_val < 115 else ("Średnia" if rd_val < 155 else "Niska")

        h_prof = dict(profiles.get(hc) or {"club_id": hc, "team": ht, "played": 0, "wins": 0, "losses": 0, "sets_for": 0, "sets_against": 0, "league_points": 0, "home_record": "0-0", "away_record": "0-0", "form": [], "last5": [], "rating_trend": trends_map.get(hc, [1500.0]), "box_stats": team_box_stats.get(hc)})
        a_prof = dict(profiles.get(ac) or {"club_id": ac, "team": at, "played": 0, "wins": 0, "losses": 0, "sets_for": 0, "sets_against": 0, "league_points": 0, "home_record": "0-0", "away_record": "0-0", "form": [], "last5": [], "rating_trend": trends_map.get(ac, [1500.0]), "box_stats": team_box_stats.get(ac)})

        h2h_all = h2h_index.get(tuple(sorted((hc, ac))), [])
        h2h_hw = sum(1 for x in h2h_all if x["winner_club_id"] == hc)
        h2h_aw = len(h2h_all) - h2h_hw

        h2h_recent = list(reversed(h2h_all[-6:]))
        is_po = "_PO_" in mid
        ex_by_lbl = {x["score"]: float(x["prob"]) for x in exact_scores}
        is_ret_leg, clinch_tel = detect_playoff_return_leg(
            is_playoff=is_po,
            match_date_str=str(r["date"]),
            home_club_id=hc,
            h2h_recent=h2h_recent,
            p_3_0=ex_by_lbl.get("3:0", 0.0),
            p_3_1=ex_by_lbl.get("3:1", 0.0),
            p_3_2=ex_by_lbl.get("3:2", 0.0),
            p_2_3=ex_by_lbl.get("2:3", 0.0),
            p_1_3=ex_by_lbl.get("1:3", 0.0),
            p_0_3=ex_by_lbl.get("0:3", 0.0),
        )
        fav_trap = bool(max(ph, pa) >= 0.76 and rd_val > 110.0)

        mot_flags = build_motivation_flags(
            home_profile=h_prof,
            away_profile=a_prof,
            home_fallback_rank=hrk,
            away_fallback_rank=ark,
            cut_top8=cut_top8,
            cut_rel=cut_rel,
            n_clubs=n_clubs_lg,
            regular_season_games=reg_games,
            late_window_games=6,
            is_playoff=is_po,
        )

        item = {
            "match_id": mid,
            "league_id": lg,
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
            "model_mode": "v9_Champion_1C",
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
            "stage9_consensus": s9_rec,
            "context_guards": {
                "playoff_return_leg_guard": bool(is_ret_leg),
                "two_leg_clinch": clinch_tel,
                "favorite_trap_risk": fav_trap,
                "motivation_flags": mot_flags,
            },
            "open_match_exposure_pct": 0.0,
            "home_profile": h_prof,
            "away_profile": a_prof,
            "h2h_summary": {"total": len(h2h_all), "home_wins": h2h_hw, "away_wins": h2h_aw},
            "h2h": {"total": len(h2h_all), "home_wins": h2h_hw, "away_wins": h2h_aw, "recent": h2h_recent},
            "lineup_info": {"venue_name": ""},
            "ai_badge": None,
            "ai_analysis": None,
            "ai_insight": None,
        }
        matches_list.append(item)
        match_details[mid] = item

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

    shared_bench = _load_shared_benchmarks()
    oos_bench = WOMEN_OOS_BENCHMARKS[lg]
    presets = [
        {"key": k, "label": PRESET_LABELS_PL.get(k, k), "shock_logit": float(v)}
        for k, v in SHOCK_PRESETS_LOGIT["W"].items()
    ]

    payload = {
        "league_id": lg,
        "league_name": lcfg["league_name"],
        "season": "2026-27",
        "bundle_generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "health": {
            "status": "ok",
            "storage_backend": "local",
            "live_file_sha256": audit.get("live_file_sha256", ""),
            "played_2026_27": int(audit.get(f"{lg_low}_2026_27_played_total", 0)),
            "upcoming_2026_27": int(audit.get(f"{lg_low}_2026_27_upcoming_total", 0)),
            "ai_insights_count": 0,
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
        "ai_insights": {},
        "post_match_recaps": recaps_map,
        "players": _build_women_players_catalog(lg, lcfg["country"]),
        "model_accuracy": {
            "pl_m_2026_27_live": live_acc_full,
            "pl_m_oos": oos_bench,
            f"{lg_low}_2026_27_live": live_acc_full,
            f"{lg_low}_oos": oos_bench,
            "all_oos": shared_bench.get("all_oos"),
            "holdout": shared_bench.get("holdout"),
        },
        "audit_log": [audit],
        "artifacts": {
            "league_id": lg,
            "country": lcfg["country"],
            "gender": "W",
            "set_model": active_set_model_dict,
            "set_model_pl_m": active_set_model_dict,
            "total_points_model": tp_model.to_dict(),
            "calibrator": cal_params,
        },
    }

    with _WOMEN_CACHE_LOCK:
        _WOMEN_CACHE[lg] = payload
    return payload


def _women_detail_to_row(det: Dict[str, Any], country: str) -> pd.Series:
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
            "country": country,
            "gender": "W",
            "division_tier": 1,
            "is_post_covid": 1,
            "p_home": float(det.get("p_home_exact", det["p_home"])),
            "p_away": 1.0 - float(det.get("p_home_exact", det["p_home"])),
            "p_home_m15": float(det.get("p_home_m15", 0.5)),
            "p_away_m15": float(det.get("p_away_m15", 0.5)),
            "p_3_0": ex_map.get("3:0", 0.22),
            "p_3_1": ex_map.get("3:1", 0.18),
            "p_3_2": ex_map.get("3:2", 0.10),
            "p_2_3": ex_map.get("2:3", 0.10),
            "p_1_3": ex_map.get("1:3", 0.18),
            "p_0_3": ex_map.get("0:3", 0.22),
            "tp_w3": float(tp.get("w3", det.get("p_3sets", 0.44))),
            "tp_w4": float(tp.get("w4", det.get("p_4sets", 0.36))),
            "tp_w5": float(tp.get("w5", det.get("p_5sets", 0.20))),
            "tp_mu3": float(tp.get("mu3", 134.0)),
            "tp_mu4": float(tp.get("mu4", 179.0)),
            "tp_mu5": float(tp.get("mu5", 207.0)),
            "tp_sd3": float(tp.get("sd3", 8.1)),
            "tp_sd4": float(tp.get("sd4", 8.8)),
            "tp_sd5": float(tp.get("sd5", 9.5)),
            "tp_mean": float(tp.get("mean", 174.0)),
            "tp_median": float(tp.get("median", 176.0)),
            "tp_iqr_low": float(tp.get("iqr_low", 142.0)),
            "tp_iqr_high": float(tp.get("iqr_high", 195.0)),
            "p_over_175_5": float(tp.get("p_over_175_5", 0.50)),
            "p_over_180_5": float(tp.get("p_over_180_5", 0.44)),
            "p_over_185_5": float(tp.get("p_over_185_5", 0.36)),
            "core_hca_logit": float(det.get("core_hca_logit", 0.0)),
            "uncertainty_rd_sum": float(det.get("rd_rss_exact", det.get("rd_sum", 100.0))),
            "avg_pts_per_set_ewma": float(det.get("avg_pts_per_set_ewma", 44.5)),
            "model_mode": str(det.get("model_mode", "v9_Champion_1C")),
        }
    )


def _league_from_match_id(match_id: str) -> str:
    if match_id.startswith("IT_W_"):
        return "IT_W"
    if match_id.startswith("PL_W_"):
        return "PL_W"
    raise ValueError(f"Unsupported women match_id prefix: {match_id!r}")


def compute_women_shock(req: Any) -> Dict[str, Any]:
    from app.coherent_overlay import compute_coherent_overlay, serialize_compact_1c_snapshot

    lg = _league_from_match_id(str(req.match_id))
    lcfg = get_women_league_cfg(lg)
    boot = build_women_bootstrap(lg)
    det = (boot.get("match_details") or {}).get(req.match_id)
    if not det:
        raise KeyError(f"Nie znaleziono meczu {lg} {req.match_id!r}.")
    art = boot.get("artifacts") or {}
    set_model = CoherentBo5SetModel.from_dict(art["set_model"])
    tp_model = ThreeModalTotalPointsModel.from_dict(art["total_points_model"])
    row = _women_detail_to_row(det, lcfg["country"])
    snap, meta = compute_coherent_overlay(
        row=row,
        set_model=set_model,
        tp_model=tp_model,
        home_absent=list(req.home_absent),
        away_absent=list(req.away_absent),
        ai_insight=None,
        ai_mode=str(req.ai_mode),
        allow_top1_opposite_stack=bool(req.allow_top1_opposite_stack),
    )
    out = serialize_compact_1c_snapshot(snap, base_p_home=float(row["p_home"]))
    out["match_id"] = req.match_id
    out["league_id"] = lg
    out["has_shock"] = bool(meta.get("has_manual_shock"))
    out["ai_applied"] = False
    out["delta_shock_logit"] = float(meta.get("delta_shock_logit", 0.0))
    out["delta_ai_logit"] = 0.0
    out["delta_total_logit"] = float(meta.get("delta_total_logit", 0.0))
    out["prob_source"] = str(meta.get("prob_source", "raw_1c"))
    out["warnings"] = list(snap.get("warnings") or [])
    out["resolved_tags"] = list(snap.get("resolved_tags") or [])
    out["rd_sum"] = float(out.get("rd_sum_eff", det.get("rd_sum", 100.0)))
    return out


def compute_women_ou(req: Any) -> Dict[str, Any]:
    from app.schemas import ShockRequest
    from src.stage2.metrics import gaussian_mixture_cdf

    sh = compute_women_shock(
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


def compute_women_price(req: Any) -> Dict[str, Any]:
    from app.schemas import ShockRequest

    lg = _league_from_match_id(str(req.match_id))
    boot = build_women_bootstrap(lg)
    det = (boot.get("match_details") or {}).get(req.match_id)
    if not det:
        raise KeyError(f"Nie znaleziono meczu {lg} {req.match_id!r}.")
    sh = compute_women_shock(
        ShockRequest(
            match_id=req.match_id,
            home_absent=req.home_absent,
            away_absent=req.away_absent,
            allow_top1_opposite_stack=req.allow_top1_opposite_stack,
            ou_line=float(req.line or 175.5),
            ai_mode=req.ai_mode,
        )
    )
    mkt = str(req.market).lower()
    if mkt == "ml":
        probs, labels = [sh["p_home"], sh["p_away"]], ["home", "away"]
    elif mkt == "hcp_m15":
        probs, labels = (
            ([sh["p_away_m15"], sh["p_home_p15"]], ["away_m15", "home_p15"])
            if req.side == "away"
            else ([sh["p_home_m15"], sh["p_away_p15"]], ["home_m15", "away_p15"])
        )
    elif mkt == "exact":
        probs = [float(x["prob"]) for x in sh["exact_scores"]]
        labels = [str(x["score"]) for x in sh["exact_scores"]]
    else:
        probs, labels = [sh["p_3sets"], sh["p_4sets"], sh["p_5sets"]], ["3_sets", "4_sets", "5_sets"]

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
        exact_tiebreak_probs=(float(sh["exact_scores"][2]["prob"]), float(sh["exact_scores"][3]["prob"])),
        favorite_trap_risk=False,
        has_live_boxscore=False,
    )
    priced["match_id"] = req.match_id
    priced["league_id"] = lg
    priced["ai_applied"] = False
    return priced
