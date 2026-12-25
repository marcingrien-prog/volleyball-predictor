"""
Fast Stateless Deterministic Live Forecast Updater for IT_M (Italian SuperLega) 2026-27.

Architecture (strictly causal, zero leakage, 100% 1C ML coherence):
  - NEVER mutates `data_clean/` or `outputs/stage2/`.
  - Loads ALL historical IT_M tiers (T1/T2/T3) from immutable `matches_clean.parquet`
    + live 2026-27 results & fixtures from `data_live/live_results_it_m_2026_27.jsonl`.
  - Fits & caches causal pre-season `< 2026-27` IT_M Tier-1 Glicko-2 calibrator
    (`a`, `c`, `tail_alpha`) strictly on `division_tier == 1`, `season < "2026-27"`,
    `is_oos == True` to `data_live/it_m_2026_27_calibrator.json`.
  - Runs full causal `Glicko2ContinuousMargin` over all IT_M played matches + causal
    `avg_pts_per_set_ewma`.
  - Applies IT_M calibrator + `art["final_set_models"]["IT_M"]` + `ThreeModalTotalPointsModel`
    with `country="IT"` (`is_pl = 0`), enforcing 100% 1C coherence (`max_ml_err == 0.0`).
  - Atomically writes live outputs to `outputs/stage3/live/`:
      * `it_m_2026_27_live_predictions.parquet` & `.csv`
      * `it_m_2026_27_live_ratings.parquet` & `it_m_2026_27_team_ratings.csv`
      * `it_m_update_audit_log.jsonl`
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.stage2.core_models import (
    CoreConfig,
    Glicko2ContinuousMargin,
    _apply_calibrator,
    _fit_logistic_calibrator,
    _sigmoid_arr,
    fit_causal_tail_alpha,
)
from src.stage2.it_live_store import (
    DEFAULT_IT_LIVE_RESULTS_PATH,
    load_it_m_with_live_overlay,
)
from src.stage2.live_store import DATA_LIVE_DIR, file_sha256
from src.stage2.live_update import (
    LIVE_OUTPUT_DIR,
    STAGE3_DIR,
    compute_pl_m_causal_pps_ewma,
    load_stage3_production_artifacts,
)
from src.stage2.metrics import check_probabilistic_coherence
from src.stage2.set_model import CoherentBo5SetModel
from src.stage2.total_points_model import ThreeModalTotalPointsModel

IT_M_CALIBRATOR_CACHE_PATH = DATA_LIVE_DIR / "it_m_2026_27_calibrator.json"
DEFAULT_TAIL_THR = 1.3862943611198906  # logit(0.80)


def compute_it_m_preseason_calibrator(
    played_df: pd.DataFrame,
    cfg: Optional[CoreConfig] = None,
    stage3_dir: Path = STAGE3_DIR,
    cache_path: Path = IT_M_CALIBRATOR_CACHE_PATH,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """
    Fit strictly causal pre-season `< 2026-27` IT_M Tier-1 Glicko-2 calibrator (`a`, `c`, `tail_alpha`).

    Procedure (zero leakage):
      1. Run `Glicko2ContinuousMargin` causally over all IT_M matches with `season < "2026-27"`
         (ALL tiers T1/T2/T3 so promoted A2 clubs carry accurate historical ratings).
      2. Restrict calibration fitting STRICTLY to `division_tier == 1`, `season < "2026-27"`,
         and `is_oos == True`.
      3. Fit Platt logistic calibration (`_fit_logistic_calibrator`) using Stage 3 `CoreConfig`.
      4. Fit `tail_alpha` via `fit_causal_tail_alpha` on those calibrated Tier-1 OOS logits.
      5. Cache atomically to `data_live/it_m_2026_27_calibrator.json` (never mutates `outputs/stage2/`).
    """
    if not force_recompute and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if all(k in cached for k in ("a", "c", "tail_alpha")):
            return cached

    if cfg is None:
        cfg, _ = load_stage3_production_artifacts(stage3_dir)

    pre_mask = played_df["season"].astype(str) < "2026-27"
    pre_played = (
        played_df.loc[pre_mask]
        .sort_values(["date", "match_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    if len(pre_played) == 0:
        raise ValueError("No pre-2026-27 IT_M played matches available to fit calibrator.")

    g_engine = Glicko2ContinuousMargin(
        cfg.glicko2,
        segment_overrides=cfg.segment_glicko_overrides,
    )
    g_pre, _ = g_engine.run_causal(pre_played, None)

    cal_mask = (
        (pre_played["division_tier"].to_numpy(dtype=np.int64) == 1)
        & (pre_played["season"].astype(str).to_numpy() < "2026-27")
        & (pre_played["is_oos"].fillna(False).to_numpy(dtype=bool))
    )

    diff_logit = g_pre["glicko_diff_logit"].to_numpy(dtype=np.float64)[cal_mask]
    hca_logit = g_pre["glicko_hca_logit"].to_numpy(dtype=np.float64)[cal_mask]
    is_neu = pre_played["is_neutral_venue"].to_numpy(dtype=bool)[cal_mask]
    y_home = pre_played["y_home"].to_numpy(dtype=np.float64)[cal_mask]

    base_cal = _fit_logistic_calibrator(
        diff_logit,
        hca_logit,
        is_neu,
        y_home,
        mode=cfg.calibration_mode,
        reg=cfg.cal_reg,
        default_slope=cfg.cal_default_slope,
        default_hca_slope=cfg.cal_default_hca_slope,
        min_samples=cfg.cal_min_samples,
        prior_n=cfg.cal_prior_n,
        c_prior=cfg.cal_c_prior,
        c_reg_mult=cfg.cal_c_reg_mult,
    )

    z_base, _ = _apply_calibrator(diff_logit, hca_logit, is_neu, base_cal)
    tail_alpha = fit_causal_tail_alpha(
        z_base,
        y_home,
        tail_thr=DEFAULT_TAIL_THR,
    )

    cal_params: Dict[str, Any] = {
        "a": float(base_cal["a"]),
        "c": float(base_cal["c"]),
        "b": float(base_cal["b"]),
        "n": int(base_cal["n"]),
        "tail_alpha": float(tail_alpha),
        "tail_thr": DEFAULT_TAIL_THR,
        "tail_alpha_method": "causal_tier1_oos_nll_pre_2026_27",
        "segment": "IT_M",
        "division_tier_filter": 1,
        "max_season_exclusive": "2026-27",
        "fitted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(cal_params, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(cache_path)

    return cal_params


def run_it_m_live_update(
    live_path: Path = DEFAULT_IT_LIVE_RESULTS_PATH,
    stage3_dir: Path = STAGE3_DIR,
    output_dir: Path = LIVE_OUTPUT_DIR,
    calibrator_cache_path: Path = IT_M_CALIBRATOR_CACHE_PATH,
    write_outputs: bool = True,
) -> Dict[str, Any]:
    """
    Execute fast stateless deterministic re-run of IT_M (all tiers T1/T2/T3 + live 2026-27)
    using frozen pre-season `< 2026-27` IT_M calibrator, `final_set_models["IT_M"]`, and
    `ThreeModalTotalPointsModel` with `country="IT"` (`is_pl = 0`).

    Guarantees 100% 1C probabilistic coherence (`max_ml_err == 0.0`).
    """
    t0 = time.perf_counter()
    cfg, art = load_stage3_production_artifacts(stage3_dir)
    played, sched, overlay_info = load_it_m_with_live_overlay(live_path)

    # 1. Pre-season `< 2026-27` Tier-1 OOS calibrator (cached in data_live/)
    cal_params = compute_it_m_preseason_calibrator(
        played,
        cfg=cfg,
        stage3_dir=stage3_dir,
        cache_path=calibrator_cache_path,
    )

    # 2. Stateless causal Glicko-2 trajectory over ALL IT_M played matches (T1/T2/T3 + live 2026-27)
    g_engine = Glicko2ContinuousMargin(
        cfg.glicko2,
        segment_overrides=cfg.segment_glicko_overrides,
    )
    g_played, g_sched = g_engine.run_causal(played, sched)

    # 3. Causal avg_pts_per_set_ewma on IT_M
    _, s_pps = compute_pl_m_causal_pps_ewma(played, sched)

    # 4. Frozen IT_M set model & shared ThreeModalTotalPointsModel (with country="IT" -> is_pl=0)
    set_model = CoherentBo5SetModel.from_dict(art["final_set_models"]["IT_M"])
    tp_model = ThreeModalTotalPointsModel.from_dict(art["total_points_model"])

    if g_sched is None or len(sched) == 0:
        upcoming_df = pd.DataFrame()
        coh = {"passed": True, "max_ml_err": 0.0, "max_sum_err": 0.0}
    else:
        sg_d = g_sched["glicko_diff_logit"].to_numpy(dtype=np.float64)
        sg_h = g_sched["glicko_hca_logit"].to_numpy(dtype=np.float64)
        s_neu = sched["is_neutral_venue"].to_numpy(dtype=bool)
        cal_z, cal_h = _apply_calibrator(sg_d, sg_h, s_neu, cal_params)
        p_raw = _sigmoid_arr(cal_z)

        hrd = g_sched["glicko_home_rd"].to_numpy(dtype=np.float64)
        ard = g_sched["glicko_away_rd"].to_numpy(dtype=np.float64)
        rd_rss = np.hypot(hrd, ard) if cfg.use_rd_set_model else None

        rs = set_model.predict_from_match_prob(p_raw, hca_match_logit=cal_h, rd_rss=rd_rss)
        p_ex = rs["p_exact"]
        # Guarantee exact 1C identity: p_home == p_3_0 + p_3_1 + p_3_2 (max_ml_err == 0.0)
        p_h = p_ex[:, 0] + p_ex[:, 1] + p_ex[:, 2]
        p_hm15 = p_ex[:, 0] + p_ex[:, 1]
        p_am15 = p_ex[:, 4] + p_ex[:, 5]

        coh = check_probabilistic_coherence(
            p_ex, p_h, p_hm15, p_am15, tol=1e-9
        )
        if not coh["passed"] or float(coh.get("max_ml_err", 0.0)) != 0.0:
            raise RuntimeError(f"IT_M live forecast coherence check FAILED: {coh}")

        sched_tp_in = sched.copy()
        sched_tp_in["country"] = "IT"  # Explicitly enforce is_pl = 0 in ThreeModalTotalPointsModel
        sched_tp_in["gender"] = "M"
        sched_tp_in["division_tier"] = 1
        sched_tp_in["is_post_covid"] = 1
        sched_tp_in["core_home_rd"] = hrd
        sched_tp_in["core_away_rd"] = ard
        sched_tp_in["box_gate_weight"] = 0.0
        tp_out = tp_model.predict_params(
            sched_tp_in,
            p_h,
            rs["p_3sets"],
            rs["p_4sets"],
            rs["p_5sets"],
            avg_pps=s_pps,
        )

        upcoming_df = pd.DataFrame(
            {
                "match_id": sched["match_id"].values,
                "season": "2026-27",
                "date": sched["date"].astype(str).values,
                "time": sched["time"].fillna("").astype(str).values,
                "round": sched["round"].values,
                "home_club_id": sched["home_club_id"].values,
                "away_club_id": sched["away_club_id"].values,
                "home_team": sched["home_team"].values,
                "away_team": sched["away_team"].values,
                "country": "IT",
                "gender": "M",
                "division_tier": 1,
                "is_post_covid": 1,
                "model_mode": "Core_MatchOnly",
                "box_gate_weight": 0.0,
                "cs_gate_weight": 0.0,
                "l3_abs_gate_weight": 0.0,
                "core_home_rating": g_sched["glicko_home_rating"].to_numpy(dtype=np.float64),
                "core_away_rating": g_sched["glicko_away_rating"].to_numpy(dtype=np.float64),
                "core_home_rd": hrd,
                "core_away_rd": ard,
                "uncertainty_rd_sum": np.hypot(hrd, ard),
                "core_cal_logit": cal_z,
                "core_hca_logit": cal_h,
                "avg_pts_per_set_ewma": s_pps,
                "p_home": p_h,
                "p_away": 1.0 - p_h,
                "fair_odds_home": 1.0 / np.clip(p_h, 1e-6, 1.0),
                "fair_odds_away": 1.0 / np.clip(1.0 - p_h, 1e-6, 1.0),
                "p_home_m15": p_hm15,
                "fair_odds_home_m15": 1.0 / np.clip(p_hm15, 1e-6, 1.0),
                "p_away_m15": p_am15,
                "fair_odds_away_m15": 1.0 / np.clip(p_am15, 1e-6, 1.0),
                "p_3_0": p_ex[:, 0],
                "p_3_1": p_ex[:, 1],
                "p_3_2": p_ex[:, 2],
                "p_2_3": p_ex[:, 3],
                "p_1_3": p_ex[:, 4],
                "p_0_3": p_ex[:, 5],
                "p_3sets": rs["p_3sets"],
                "p_4sets": rs["p_4sets"],
                "p_5sets": rs["p_5sets"],
                **tp_out,
                "tp_iqr_low": tp_out["tp_q25"],
                "tp_iqr_high": tp_out["tp_q75"],
            }
        )

    # 5. Build current IT_M 2026-27 Power Ranking table
    s26_played = played.loc[(played["season"] == "2026-27") & (played["division_tier"] == 1)]
    club_map = overlay_info["club_map"]
    rank_rows = []
    for cid, cname in sorted(club_map.items()):
        st = g_engine.teams.get(("IT_M", cid))
        rating = 1500.0 + st.mu * 173.7178 if st else 1500.0
        rd = st.phi * 173.7178 if st else 160.0
        hm = s26_played.loc[s26_played["home_club_id"] == cid]
        am = s26_played.loc[s26_played["away_club_id"] == cid]
        wins = int((hm["y_home"] == 1).sum() + (am["y_home"] == 0).sum())
        losses = int((hm["y_home"] == 0).sum() + (am["y_home"] == 1).sum())
        sf = int(hm["home_sets"].sum() + am["away_sets"].sum())
        sa = int(hm["away_sets"].sum() + am["home_sets"].sum())
        rank_rows.append(
            {
                "club_id": cid,
                "team": cname,
                "rating": round(rating, 2),
                "rd": round(rd, 2),
                "played": wins + losses,
                "wins": wins,
                "losses": losses,
                "sets_for": sf,
                "sets_against": sa,
            }
        )
    ratings_df = (
        pd.DataFrame(rank_rows)
        .sort_values("rating", ascending=False)
        .reset_index(drop=True)
    )
    ratings_df.insert(0, "rank", np.arange(1, len(ratings_df) + 1))

    elapsed_s = round(time.perf_counter() - t0, 3)
    audit_entry = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "segment": "IT_M",
        "live_file_sha256": file_sha256(live_path),
        "live_records_applied": overlay_info["live_records_applied"],
        "played_added": overlay_info["played_added"],
        "scheduled_added": overlay_info["scheduled_added"],
        "walkovers_excluded": overlay_info["walkovers_excluded"],
        "rescheduled": overlay_info["rescheduled"],
        "it_m_2026_27_played_total": int(len(s26_played)),
        "it_m_2026_27_upcoming_total": int(len(upcoming_df)),
        "latest_played_date": str(s26_played["date"].max()) if len(s26_played) > 0 else None,
        "calibrator": {
            "a": round(float(cal_params["a"]), 6),
            "c": round(float(cal_params["c"]), 6),
            "tail_alpha": round(float(cal_params["tail_alpha"]), 4),
            "n": int(cal_params["n"]),
        },
        "coherence_passed": bool(coh["passed"]),
        "max_ml_err": float(coh.get("max_ml_err", 0.0)),
        "elapsed_s": elapsed_s,
    }

    if write_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
        pq_pred_out = output_dir / "it_m_2026_27_live_predictions.parquet"
        csv_pred_out = output_dir / "it_m_2026_27_live_predictions.csv"
        pq_rat_out = output_dir / "it_m_2026_27_live_ratings.parquet"
        csv_rat_out = output_dir / "it_m_2026_27_team_ratings.csv"
        log_out = output_dir / "it_m_update_audit_log.jsonl"

        tmp_pq_pred = pq_pred_out.with_suffix(".parquet.tmp")
        upcoming_df.to_parquet(tmp_pq_pred, index=False)
        tmp_pq_pred.replace(pq_pred_out)

        tmp_csv_pred = csv_pred_out.with_suffix(".csv.tmp")
        upcoming_df.to_csv(tmp_csv_pred, index=False)
        tmp_csv_pred.replace(csv_pred_out)

        tmp_pq_rat = pq_rat_out.with_suffix(".parquet.tmp")
        ratings_df.to_parquet(tmp_pq_rat, index=False)
        tmp_pq_rat.replace(pq_rat_out)

        tmp_csv_rat = csv_rat_out.with_suffix(".csv.tmp")
        ratings_df.to_csv(tmp_csv_rat, index=False)
        tmp_csv_rat.replace(csv_rat_out)

        with open(log_out, "a", encoding="utf-8") as f:
            f.write(json.dumps(audit_entry, ensure_ascii=False) + "\n")

    return {
        "audit": audit_entry,
        "upcoming": upcoming_df,
        "ratings": ratings_df,
        "played": played,
        "played_glicko": g_played,
    }
