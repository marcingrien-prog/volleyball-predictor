"""
End-to-End Stage 2 Orchestrator:
  - Integrates winning Layer 1 Core (`core_oof_predictions.parquet` + `core_scheduled_predictions.parquet`)
  - Computes strictly causal Layer 2 Boxscore + Markov features & Layer 3 PMS Cold-Start features
  - Runs controlled A/B selection STRICTLY on `OOS Validation` (`split == 'oos_val'`):
      * Overlay variants: Markov, Residual LogReg, Residual LightGBM, Hybrid
      * Pooling: Per-Gender (`IT_M+PL_M`, `IT_W+PL_W`) vs Per-Segment
      * Layer 3 Cold-Start on/off
      * Total Points training source: `set_scores_valid` only vs `+ serve_total_proxy`
  - Evaluates the locked winner on untouched `OOS Final Holdout`, `Full OOS`, and
    **every single season individually** across all 1C markets (1/2, ±1.5, 3:0..0:3, Total Points O/U)
  - Runs paired bootstrap 95% CI & Model-vs-Baseline pseudo-market simulation
  - Generates production forecasts for all 110 upcoming `PL_M 2026-27` matches.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.stage2.boxscore_features import build_causal_boxscore_features
from src.stage2.coldstart_shock import build_causal_coldstart_features
from src.stage2.data_loader import HANDOFF_BENCHMARKS, PROJECT_ROOT, load_matches, load_pms
from src.stage2.metrics import (
    binary_log_loss_per_sample,
    binary_metrics,
    calibration_bins_table,
    check_probabilistic_coherence,
    evaluate_full_markets,
    exact_score_metrics,
    paired_bootstrap_ci,
    pseudo_market_backtest,
    rps_per_sample,
    total_points_metrics,
)
from src.stage2.overlay_models import run_expanding_season_overlay
from src.stage2.total_points_model import (
    STANDARD_OU_LINES,
    run_expanding_season_total_points,
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "stage2"
SEGMENTS = ("IT_M", "IT_W", "PL_M", "PL_W")


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else round(v, 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _segment_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute summary metrics across all 4 segments + A1 tiers + PL_M special seasons."""
    res: Dict[str, Any] = {}
    res["ALL"] = evaluate_full_markets(df)
    for seg in SEGMENTS:
        sub = df.loc[df["segment"] == seg]
        if len(sub) > 0:
            res[seg] = evaluate_full_markets(sub)
    for seg in ("IT_M", "IT_W"):
        sub_a1 = df.loc[(df["segment"] == seg) & (df["division_tier"] == 1)]
        if len(sub_a1) > 0:
            res[f"{seg}_A1"] = evaluate_full_markets(sub_a1)
    for sea, key in (("2024-25", "PL_M_2024_25"), ("2025-26", "PL_M_2025_26"), ("2026-27", "PL_M_2026_27")):
        sub_pl = df.loc[(df["segment"] == "PL_M") & (df["season"] == sea)]
        if len(sub_pl) > 0:
            res[key] = evaluate_full_markets(sub_pl)
    return res


def _season_by_season_table(df: pd.DataFrame) -> Dict[str, List[Dict[str, Any]]]:
    """Per-season out-of-sample evaluation table for every segment."""
    tables: Dict[str, List[Dict[str, Any]]] = {}
    for seg in SEGMENTS:
        rows: List[Dict[str, Any]] = []
        seg_df = df.loc[df["segment"] == seg]
        for season in sorted(seg_df["season"].unique().tolist()):
            sub = seg_df.loc[seg_df["season"] == season]
            ev = evaluate_full_markets(sub)
            ml = ev["moneyline"]
            hm = ev["handicap_home_m15"]
            ex = ev.get("exact_score", {})
            tp = ev.get("total_points_valid_sets", {})
            rows.append(
                {
                    "season": season,
                    "split": str(sub["split"].iloc[0]),
                    "n": ml["n"],
                    "box_pct": round(100.0 * float(sub["boxscore_valid"].mean()), 1),
                    "mean_gate": round(float(sub["box_gate_weight"].mean()), 3),
                    "acc": ml["acc"],
                    "log_loss": ml["log_loss"],
                    "brier": ml["brier"],
                    "auc": ml["auc"],
                    "ece": ml["ece"],
                    "h_m15_ll": hm["log_loss"],
                    "exact_rps": ex.get("rps", float("nan")),
                    "tp_n": tp.get("n", 0),
                    "tp_crps": tp.get("crps", float("nan")),
                    "tp_mae": tp.get("mae", float("nan")),
                }
            )
        tables[seg] = rows
    return tables


def _oos_val_score(df: pd.DataFrame) -> Tuple[float, Dict[str, float]]:
    """
    Objective on OOS Validation (`split == 'oos_val'`):
      0.55 * total_LL + 0.45 * 4-segment macro LL
    """
    val = df.loc[df["split"] == "oos_val"]
    y = val["y_home"].to_numpy(dtype=np.float64)
    p = val["p_home"].to_numpy(dtype=np.float64)
    tot_ll = float(binary_log_loss_per_sample(y, p).mean())
    seg_lls: Dict[str, float] = {}
    for seg in SEGMENTS:
        sm = (val["segment"] == seg).to_numpy()
        if sm.sum() > 0:
            seg_lls[seg] = float(binary_log_loss_per_sample(y[sm], p[sm]).mean())
    macro_ll = float(np.mean(list(seg_lls.values())))
    obj = 0.55 * tot_ll + 0.45 * macro_ll
    seg_lls["total_oos_val_ll"] = tot_ll
    seg_lls["macro_oos_val_ll"] = macro_ll
    seg_lls["objective"] = obj
    return obj, seg_lls


def run_full_stage2() -> None:
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[STAGE2] Loading clean matches, PMS, and Layer 1 Core outputs...")
    played, scheduled = load_matches(flatten_boxscores=True)
    pms = load_pms()

    core_oof = pd.read_parquet(OUTPUT_DIR / "core_oof_predictions.parquet")
    core_sched = pd.read_parquet(OUTPUT_DIR / "core_scheduled_predictions.parquet")

    # Verify exact match_id alignment
    assert (core_oof["match_id"].values == played["match_id"].values).all(), "Core OOF match_id mismatch!"
    assert (core_sched["match_id"].values == scheduled["match_id"].values).all(), "Core sched match_id mismatch!"

    print("[STAGE2] Computing strictly causal Layer 2 Boxscore + Markov features...")
    t_box = time.time()
    box_played, box_sched = build_causal_boxscore_features(played, scheduled)
    print(f"[STAGE2] Boxscore features done in {time.time() - t_box:.2f}s.")

    print("[STAGE2] Computing strictly causal Layer 3 PMS Cold-Start features...")
    t_cs = time.time()
    cs_played, cs_sched = build_causal_coldstart_features(played, pms, scheduled)
    print(f"[STAGE2] Cold-Start features done in {time.time() - t_cs:.2f}s.")

    # Merge strictly pre-match features onto played & scheduled frames
    core_cols = [
        c for c in core_oof.columns
        if c != "match_id" and c not in played.columns
    ]
    merged_played = pd.concat(
        [
            played.reset_index(drop=True),
            core_oof[core_cols].reset_index(drop=True),
            box_played.drop(columns=["match_id"]).reset_index(drop=True),
            cs_played.drop(columns=["match_id"]).reset_index(drop=True),
        ],
        axis=1,
    )
    core_s_cols = [c for c in core_sched.columns if c != "match_id" and c not in scheduled.columns]
    merged_sched = pd.concat(
        [
            scheduled.reset_index(drop=True),
            core_sched[core_s_cols].reset_index(drop=True),
            box_sched.drop(columns=["match_id"]).reset_index(drop=True),
            cs_sched.drop(columns=["match_id"]).reset_index(drop=True),
        ],
        axis=1,
    )

    # Save cached feature matrices for QA perturbation/auditing
    merged_played.to_parquet(OUTPUT_DIR / "stage2_features_played.parquet", index=False)
    merged_sched.to_parquet(OUTPUT_DIR / "stage2_features_scheduled.parquet", index=False)

    # =========================================================================
    # STEP 1: Controlled A/B selection of Layer 2 Overlay & Layer 3 on OOS_VAL
    # =========================================================================
    ab_configs = [
        ("core_only", None, None, False, 0.0),
        ("markov_gender", "markov", "gender", False, 25.0),
        ("logreg_gender_l40", "logreg", "gender", False, 40.0),
        ("logreg_gender_l80", "logreg", "gender", False, 80.0),
        ("logreg_segment_l40", "logreg", "segment", False, 40.0),
        ("lgb_gender", "lgb", "gender", False, 40.0),
        ("hybrid_gender_l40", "hybrid", "gender", False, 40.0),
        ("hybrid_segment_l40", "hybrid", "segment", False, 40.0),
    ]

    ab_results: Dict[str, Any] = {}
    cand_outputs: Dict[str, Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]] = {}

    # Evaluate Core Only baseline first
    core_eval_df = merged_played.copy()
    core_eval_df["p_home"] = core_eval_df["core_p_home"]
    core_eval_df["p_home_m15"] = core_eval_df["core_p_home_m15"]
    core_eval_df["p_away_m15"] = core_eval_df["core_p_away_m15"]
    for c in ("3_0", "3_1", "3_2", "2_3", "1_3", "0_3", "3sets", "4sets", "5sets"):
        core_eval_df[f"p_{c}"] = core_eval_df[f"core_p_{c}"]

    core_val_obj, core_val_det = _oos_val_score(core_eval_df)
    ab_results["core_only"] = {
        "oos_val": core_val_det,
        "oos_val_rps": exact_score_metrics(
            core_eval_df.loc[core_eval_df["split"] == "oos_val", "y_exact_idx"].to_numpy(),
            core_eval_df.loc[core_eval_df["split"] == "oos_val", ["p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3"]].to_numpy(),
        )["rps"],
    }
    print(f"[AB OOS_VAL] core_only         | obj={core_val_obj:.5f} | tot={core_val_det['total_oos_val_ll']:.5f} | PL_M={core_val_det['PL_M']:.5f} | IT_M={core_val_det['IT_M']:.5f} | IT_W={core_val_det['IT_W']:.5f} | PL_W={core_val_det['PL_W']:.5f}")

    best_l2_name = "core_only"
    best_l2_obj = core_val_obj
    best_l2_cfg: Optional[Tuple[str, str, float]] = None

    for name, var, pool, inc_cs, l2_lam in ab_configs[1:]:
        t_c = time.time()
        op, os_, diag = run_expanding_season_overlay(
            merged_played,
            None,
            variant=var,
            pooling=pool,
            include_coldstart=inc_cs,
            l2_lambda=l2_lam,
            fit_set_model=False,
        )
        cand_df = merged_played.copy()
        for col in op.columns:
            if col != "match_id":
                cand_df[col] = op[col].values
        obj, det = _oos_val_score(cand_df)
        val_rps = exact_score_metrics(
            cand_df.loc[cand_df["split"] == "oos_val", "y_exact_idx"].to_numpy(),
            cand_df.loc[cand_df["split"] == "oos_val", ["p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3"]].to_numpy(),
        )["rps"]
        ab_results[name] = {
            "variant": var,
            "pooling": pool,
            "l2_lambda": l2_lam,
            "oos_val": det,
            "oos_val_rps": val_rps,
            "elapsed_s": round(time.time() - t_c, 2),
        }
        print(
            f"[AB OOS_VAL] {name:<18s}| obj={obj:.5f} | tot={det['total_oos_val_ll']:.5f} | "
            f"PL_M={det['PL_M']:.5f} | IT_M={det['IT_M']:.5f} | IT_W={det['IT_W']:.5f} | PL_W={det['PL_W']:.5f} ({time.time()-t_c:.1f}s)"
        )
        # Guardrail: no regression on PL_M (> +0.0010 LL) while improving overall OOS_VAL objective
        if obj < best_l2_obj - 1e-5 and det["PL_M"] <= core_val_det["PL_M"] + 0.0010:
            best_l2_obj = obj
            best_l2_name = name
            best_l2_cfg = (var, pool, l2_lam)

    # Test Layer 3 Cold-Start on top of the best Layer 2 winner on OOS_VAL
    use_l3_coldstart = False
    final_name = best_l2_name
    if best_l2_cfg is not None:
        var_w, pool_w, lam_w = best_l2_cfg
        l3_name = f"{best_l2_name}_plus_l3cs"
        t_c = time.time()
        op3, _, _ = run_expanding_season_overlay(
            merged_played,
            None,
            variant=var_w,
            pooling=pool_w,
            include_coldstart=True,
            l2_lambda=lam_w,
            fit_set_model=False,
        )
        cand_df3 = merged_played.copy()
        for col in op3.columns:
            if col != "match_id":
                cand_df3[col] = op3[col].values
        obj3, det3 = _oos_val_score(cand_df3)
        val_rps3 = exact_score_metrics(
            cand_df3.loc[cand_df3["split"] == "oos_val", "y_exact_idx"].to_numpy(),
            cand_df3.loc[cand_df3["split"] == "oos_val", ["p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3"]].to_numpy(),
        )["rps"]
        ab_results[l3_name] = {
            "variant": var_w,
            "pooling": pool_w,
            "l2_lambda": lam_w,
            "include_coldstart": True,
            "oos_val": det3,
            "oos_val_rps": val_rps3,
            "elapsed_s": round(time.time() - t_c, 2),
        }
        print(
            f"[AB OOS_VAL] {l3_name:<18s}| obj={obj3:.5f} | tot={det3['total_oos_val_ll']:.5f} | "
            f"PL_M={det3['PL_M']:.5f} | IT_M={det3['IT_M']:.5f} | IT_W={det3['IT_W']:.5f} | PL_W={det3['PL_W']:.5f}"
        )
        if obj3 < best_l2_obj - 1e-5 and det3["PL_M"] <= core_val_det["PL_M"] + 0.0010:
            use_l3_coldstart = True
            final_name = l3_name
            best_l2_obj = obj3

    print(f"\n[STAGE2] Selected Stage 2 Winner strictly on OOS_VAL: {final_name} (obj={best_l2_obj:.5f}, L3_CS={use_l3_coldstart})")

    if final_name == "core_only":
        final_played = core_eval_df.copy()
        final_played["delta_l2_logit"] = 0.0
        final_played["delta_l3_logit"] = 0.0
        final_sched = merged_sched.copy()
        final_sched["delta_l2_logit"] = 0.0
        final_sched["delta_l3_logit"] = 0.0
        final_sched["p_home"] = final_sched["core_p_home"]
        final_sched["p_home_m15"] = final_sched["core_p_home_m15"]
        final_sched["p_away_m15"] = final_sched["core_p_away_m15"]
        for c in ("3_0", "3_1", "3_2", "2_3", "1_3", "0_3", "3sets", "4sets", "5sets"):
            final_sched[f"p_{c}"] = final_sched[f"core_p_{c}"]
        winner_diag: Dict[str, Any] = {"variant": "core_only"}
    else:
        assert best_l2_cfg is not None
        var_w, pool_w, lam_w = best_l2_cfg
        print(f"[STAGE2] Running full expanding-season CoherentBo5SetModel refit for winner `{final_name}`...")
        win_op, win_os, winner_diag = run_expanding_season_overlay(
            merged_played,
            merged_sched,
            variant=var_w,
            pooling=pool_w,
            include_coldstart=use_l3_coldstart,
            l2_lambda=lam_w,
            fit_set_model=True,
        )
        final_played = merged_played.copy()
        for col in win_op.columns:
            if col != "match_id":
                final_played[col] = win_op[col].values
        final_sched = merged_sched.copy()
        assert win_os is not None
        for col in win_os.columns:
            if col != "match_id":
                final_sched[col] = win_os[col].values

    # =========================================================================
    # STEP 2: 3-Modal Total Points O/U A/B Test (`set_scores_valid` vs `+ proxy`)
    # =========================================================================
    print("[STAGE2] Running 3-Modal Total Points A/B test on OOS_VAL...")
    tp_valid_only, tp_s_valid_only, tp_mod_valid = run_expanding_season_total_points(
        final_played,
        p_home_col="p_home",
        p3_col="p_3sets",
        p4_col="p_4sets",
        p5_col="p_5sets",
        avg_pps_col="avg_pts_per_set_ewma",
        include_proxy=False,
        scheduled_df=final_sched,
    )
    tp_with_proxy, tp_s_with_proxy, tp_mod_proxy = run_expanding_season_total_points(
        final_played,
        p_home_col="p_home",
        p3_col="p_3sets",
        p4_col="p_4sets",
        p5_col="p_5sets",
        avg_pps_col="avg_pts_per_set_ewma",
        include_proxy=True,
        scheduled_df=final_sched,
    )

    val_tp_mask = (final_played["split"] == "oos_val") & (final_played["set_scores_valid"])
    y_tp_val = final_played.loc[val_tp_mask, "total_points_true"].to_numpy(dtype=np.float64)
    m_tp_valid = total_points_metrics(
        y_tp_val,
        tp_valid_only.loc[val_tp_mask, ["tp_w3", "tp_w4", "tp_w5"]].to_numpy(),
        tp_valid_only.loc[val_tp_mask, ["tp_mu3", "tp_mu4", "tp_mu5"]].to_numpy(),
        tp_valid_only.loc[val_tp_mask, ["tp_sd3", "tp_sd4", "tp_sd5"]].to_numpy(),
    )
    m_tp_proxy = total_points_metrics(
        y_tp_val,
        tp_with_proxy.loc[val_tp_mask, ["tp_w3", "tp_w4", "tp_w5"]].to_numpy(),
        tp_with_proxy.loc[val_tp_mask, ["tp_mu3", "tp_mu4", "tp_mu5"]].to_numpy(),
        tp_with_proxy.loc[val_tp_mask, ["tp_sd3", "tp_sd4", "tp_sd5"]].to_numpy(),
    )
    use_proxy_tp = m_tp_proxy["crps"] < m_tp_valid["crps"]
    print(
        f"[TP AB OOS_VAL] valid_only CRPS={m_tp_valid['crps']:.4f} MAE={m_tp_valid['mae']:.3f} | "
        f"with_proxy CRPS={m_tp_proxy['crps']:.4f} MAE={m_tp_proxy['mae']:.3f} -> winner={'with_proxy' if use_proxy_tp else 'valid_only'}"
    )
    ab_results["total_points_ab"] = {
        "valid_only_oos_val": m_tp_valid,
        "with_proxy_oos_val": m_tp_proxy,
        "selected": "with_proxy" if use_proxy_tp else "valid_only",
    }

    chosen_tp_played = tp_with_proxy if use_proxy_tp else tp_valid_only
    chosen_tp_sched = tp_s_with_proxy if use_proxy_tp else tp_s_valid_only
    chosen_tp_model = tp_mod_proxy if use_proxy_tp else tp_mod_valid

    for col in chosen_tp_played.columns:
        final_played[col] = chosen_tp_played[col].values
    assert chosen_tp_sched is not None
    for col in chosen_tp_sched.columns:
        final_sched[col] = chosen_tp_sched[col].values

    # =========================================================================
    # STEP 3: Full Evaluation across Dev, OOS Val, Final Holdout, Full OOS,
    #         Season-by-Season, Paired Bootstrap 95% CI, Calibration, Pseudo-Market
    # =========================================================================
    splits_eval = {
        "dev": _segment_summary(final_played.loc[final_played["split"] == "dev"]),
        "oos_val": _segment_summary(final_played.loc[final_played["split"] == "oos_val"]),
        "oos_holdout": _segment_summary(final_played.loc[final_played["split"] == "oos_holdout"]),
        "full_oos": _segment_summary(final_played.loc[final_played["is_oos"]]),
    }

    # Paired bootstrap 95% CI: Final Stage 2 vs Layer 1 Core on Full OOS & OOS Holdout
    bootstrap_vs_core: Dict[str, Any] = {}
    pseudo_market: Dict[str, Any] = {}
    for split_label, mask in (
        ("full_oos", final_played["is_oos"].to_numpy()),
        ("oos_val", (final_played["split"] == "oos_val").to_numpy()),
        ("oos_holdout", (final_played["split"] == "oos_holdout").to_numpy()),
    ):
        bootstrap_vs_core[split_label] = {}
        pseudo_market[split_label] = {}
        for scope in ("ALL",) + SEGMENTS + ("IT_M_A1", "IT_W_A1"):
            if scope == "ALL":
                sm = mask
            elif scope == "IT_M_A1":
                sm = mask & (final_played["segment"] == "IT_M").to_numpy() & (final_played["division_tier"] == 1).to_numpy()
            elif scope == "IT_W_A1":
                sm = mask & (final_played["segment"] == "IT_W").to_numpy() & (final_played["division_tier"] == 1).to_numpy()
            else:
                sm = mask & (final_played["segment"] == scope).to_numpy()
            if int(sm.sum()) < 20:
                continue
            y = final_played.loc[sm, "y_home"].to_numpy()
            p_fin = final_played.loc[sm, "p_home"].to_numpy()
            p_cor = final_played.loc[sm, "core_p_home"].to_numpy()
            ll_fin = binary_log_loss_per_sample(y, p_fin)
            ll_cor = binary_log_loss_per_sample(y, p_cor)

            y_ex = final_played.loc[sm, "y_exact_idx"].to_numpy()
            rps_fin = rps_per_sample(
                y_ex, final_played.loc[sm, ["p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3"]].to_numpy()
            )
            rps_cor = rps_per_sample(
                y_ex,
                final_played.loc[sm, ["core_p_3_0", "core_p_3_1", "core_p_3_2", "core_p_2_3", "core_p_1_3", "core_p_0_3"]].to_numpy(),
            )
            bootstrap_vs_core[split_label][scope] = {
                "moneyline_ll_vs_core": paired_bootstrap_ci(ll_fin, ll_cor),
                "exact_rps_vs_core": paired_bootstrap_ci(rps_fin, rps_cor),
            }
            if scope in ("ALL",) + SEGMENTS:
                pseudo_market[split_label][scope] = {
                    "zero_vig_edge3pct": pseudo_market_backtest(y, p_fin, p_cor, edge_threshold=0.03, vig=0.0),
                    "vig4pct_edge3pct": pseudo_market_backtest(y, p_fin, p_cor, edge_threshold=0.03, vig=0.04),
                }

    # Calibration bins on Full OOS
    oos_df = final_played.loc[final_played["is_oos"]]
    cal_bins = {
        "ALL": calibration_bins_table(oos_df["y_home"].to_numpy(), oos_df["p_home"].to_numpy()),
    }
    for seg in SEGMENTS:
        sub = oos_df.loc[oos_df["segment"] == seg]
        cal_bins[seg] = calibration_bins_table(sub["y_home"].to_numpy(), sub["p_home"].to_numpy())

    # Season-by-season table across all 4 segments
    sbs_tables = _season_by_season_table(final_played)

    # =========================================================================
    # STEP 4: Save OOF predictions, Full Metrics JSON, and 110 PL_M 2026-27 Forecasts
    # =========================================================================
    final_played.to_parquet(OUTPUT_DIR / "stage2_oof_predictions.parquet", index=False)

    # Format clean production forecast table for 110 upcoming PL_M 2026-27 matches
    up = pd.DataFrame(
        {
            "match_id": final_sched["match_id"].values,
            "date": final_sched["date"].values,
            "time": final_sched["time"].values,
            "home_club_id": final_sched["home_club_id"].values,
            "home_team": final_sched["home_team_raw"].values,
            "away_club_id": final_sched["away_club_id"].values,
            "away_team": final_sched["away_team_raw"].values,
            "p_home": np.round(final_sched["p_home"].to_numpy(), 4),
            "p_away": np.round(1.0 - final_sched["p_home"].to_numpy(), 4),
            "fair_odds_home": np.round(1.0 / final_sched["p_home"].to_numpy(), 3),
            "fair_odds_away": np.round(1.0 / (1.0 - final_sched["p_home"].to_numpy()), 3),
            "p_home_m15": np.round(final_sched["p_home_m15"].to_numpy(), 4),
            "fair_odds_home_m15": np.round(1.0 / np.clip(final_sched["p_home_m15"].to_numpy(), 1e-4, 1.0), 3),
            "p_away_m15": np.round(final_sched["p_away_m15"].to_numpy(), 4),
            "fair_odds_away_m15": np.round(1.0 / np.clip(final_sched["p_away_m15"].to_numpy(), 1e-4, 1.0), 3),
            "p_3_0": np.round(final_sched["p_3_0"].to_numpy(), 4),
            "p_3_1": np.round(final_sched["p_3_1"].to_numpy(), 4),
            "p_3_2": np.round(final_sched["p_3_2"].to_numpy(), 4),
            "p_2_3": np.round(final_sched["p_2_3"].to_numpy(), 4),
            "p_1_3": np.round(final_sched["p_1_3"].to_numpy(), 4),
            "p_0_3": np.round(final_sched["p_0_3"].to_numpy(), 4),
            "p_3sets": np.round(final_sched["p_3sets"].to_numpy(), 4),
            "p_4sets": np.round(final_sched["p_4sets"].to_numpy(), 4),
            "p_5sets": np.round(final_sched["p_5sets"].to_numpy(), 4),
            "tp_mean": np.round(final_sched["tp_mean"].to_numpy(), 2),
            "tp_median": np.round(final_sched["tp_median"].to_numpy(), 2),
            "tp_iqr_low": np.round(final_sched["tp_q25"].to_numpy(), 2),
            "tp_iqr_high": np.round(final_sched["tp_q75"].to_numpy(), 2),
            "p_over_145_5": np.round(final_sched["p_over_145_5"].to_numpy(), 4),
            "p_over_175_5": np.round(final_sched["p_over_175_5"].to_numpy(), 4),
            "p_over_180_5": np.round(final_sched["p_over_180_5"].to_numpy(), 4),
            "p_over_185_5": np.round(final_sched["p_over_185_5"].to_numpy(), 4),
            "core_home_rating": np.round(final_sched["core_home_rating"].to_numpy(), 1),
            "core_away_rating": np.round(final_sched["core_away_rating"].to_numpy(), 1),
            "core_hca_logit": np.round(final_sched["core_hca_logit"].to_numpy(), 4),
            "uncertainty_rd_sum": np.round(
                np.sqrt(final_sched["core_home_rd"].to_numpy() ** 2 + final_sched["core_away_rd"].to_numpy() ** 2),
                1,
            ),
            "box_gate_weight": np.round(final_sched["box_gate_weight"].to_numpy(), 4),
            "cs_gate_weight": np.round(final_sched["cs_gate_weight"].to_numpy(), 4),
            "model_mode": np.where(final_sched["box_gate_weight"].to_numpy() > 0.01, "Full_L1_L2", "Core_MatchOnly"),
            "tp_mu3": np.round(final_sched["tp_mu3"].to_numpy(), 2),
            "tp_mu4": np.round(final_sched["tp_mu4"].to_numpy(), 2),
            "tp_mu5": np.round(final_sched["tp_mu5"].to_numpy(), 2),
            "tp_sd3": np.round(final_sched["tp_sd3"].to_numpy(), 2),
            "tp_sd4": np.round(final_sched["tp_sd4"].to_numpy(), 2),
            "tp_sd5": np.round(final_sched["tp_sd5"].to_numpy(), 2),
        }
    )

    up.to_parquet(OUTPUT_DIR / "pl_m_2026_27_upcoming_predictions.parquet", index=False)
    up.to_csv(OUTPUT_DIR / "pl_m_2026_27_upcoming_predictions.csv", index=False, encoding="utf-8-sig")

    # Save production parameters for CLI (`predict_upcoming.py`)
    prod_artifacts = {
        "selected_model": final_name,
        "use_l3_coldstart": use_l3_coldstart,
        "total_points_source": "with_proxy" if use_proxy_tp else "valid_only",
        "final_set_models": winner_diag.get("final_set_models", {}),
        "tp_stds": {f"{g}_{k}": round(v, 4) for (g, k), v in chosen_tp_model.stds.items()},
    }
    (OUTPUT_DIR / "production_artifacts.json").write_text(
        json.dumps(_clean_json(prod_artifacts), indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "stage2_ab_results.json").write_text(
        json.dumps(_clean_json(ab_results), indent=2), encoding="utf-8"
    )

    full_metrics = {
        "selected_model": final_name,
        "use_l3_coldstart": use_l3_coldstart,
        "total_points_source": "with_proxy" if use_proxy_tp else "valid_only",
        "handoff_benchmarks": HANDOFF_BENCHMARKS,
        "splits": splits_eval,
        "bootstrap_vs_core": bootstrap_vs_core,
        "pseudo_market_vs_core": pseudo_market,
        "calibration_bins_full_oos": cal_bins,
        "season_by_season": sbs_tables,
        "upcoming_summary": {
            "n_matches": int(len(up)),
            "date_min": str(up["date"].min()),
            "date_max": str(up["date"].max()),
            "max_box_gate": float(up["box_gate_weight"].max()),
            "max_cs_gate": float(up["cs_gate_weight"].max()),
            "coherence_check": check_probabilistic_coherence(
                final_sched[["p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3"]].to_numpy(),
                final_sched["p_home"].to_numpy(),
                final_sched["p_home_m15"].to_numpy(),
                final_sched["p_away_m15"].to_numpy(),
            ),
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUTPUT_DIR / "stage2_full_metrics.json").write_text(
        json.dumps(_clean_json(full_metrics), indent=2), encoding="utf-8"
    )

    print("\n================ STAGE 2 FULL OOS SUMMARY ================")
    for seg_k in ("IT_M", "IT_M_A1", "IT_W", "IT_W_A1", "PL_M", "PL_M_2024_25", "PL_M_2026_27", "PL_W"):
        m = splits_eval["full_oos"].get(seg_k, {})
        ml = m.get("moneyline", {})
        hm = m.get("handicap_home_m15", {})
        ex = m.get("exact_score", {})
        tp = m.get("total_points_valid_sets", {})
        bm = HANDOFF_BENCHMARKS.get(seg_k, {})
        bm_ll = bm.get("log_loss", float("nan"))
        delta = ml.get("log_loss", float("nan")) - bm_ll if np.isfinite(bm_ll) else float("nan")
        print(
            f"{seg_k:<13s} | n={ml.get('n',0):4d} | Acc={100*ml.get('acc',0):5.1f}% | "
            f"LL={ml.get('log_loss',0):.4f} (vs BM {bm_ll:.4f}, {delta:+.4f}) | "
            f"AUC={ml.get('auc',0):.4f} | ECE={ml.get('ece',0):.4f} | "
            f"H-1.5 LL={hm.get('log_loss',0):.4f} | RPS={ex.get('rps',0):.4f} | "
            f"TP CRPS={tp.get('crps', float('nan')):.2f}"
        )
    print(f"[STAGE2] All outputs saved to {OUTPUT_DIR} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    run_full_stage2()
