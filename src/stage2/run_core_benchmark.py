r"""
Stage 2 Layer 1 (`Core Match-Only`) Dev-Only Tuning, Strict Leakage Audit & Full OOS Benchmark.

Usage:
  1. Tune strictly on Dev (`split == 'dev'`):
       .venv\Scripts\python.exe -m src.stage2.run_core_benchmark --tune-dev
  2. Run full A/B benchmark (Elo vs Glicko-2 vs CoreEnsemble), select best Core on `oos_val`,
     evaluate on `oos_holdout` & `full_oos`, and save artifacts:
       .venv\Scripts\python.exe -m src.stage2.run_core_benchmark --benchmark
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.stage2.core_models import (
    CoreConfig,
    CoreEnsemble,
    EloConfig,
    Glicko2Config,
    Glicko2ContinuousMargin,
    HybridMarginElo,
    generate_core_for_played_and_scheduled,
    run_walkforward_calibration_and_sets,
)
from src.stage2.data_loader import HANDOFF_BENCHMARKS, PROJECT_ROOT, load_matches
from src.stage2.metrics import (
    binary_log_loss_per_sample,
    binary_metrics,
    calibration_bins_table,
    check_probabilistic_coherence,
    exact_score_metrics,
    paired_bootstrap_ci,
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "stage2"
TUNED_CONFIG_PATH = OUTPUT_DIR / "core_tuned_config.json"
BENCHMARK_JSON_PATH = OUTPUT_DIR / "core_benchmark.json"
OOF_PARQUET_PATH = OUTPUT_DIR / "core_oof_predictions.parquet"
SCHED_PARQUET_PATH = OUTPUT_DIR / "core_scheduled_predictions.parquet"

SEGMENTS = ("IT_M", "IT_W", "PL_M", "PL_W")


def _dev_warm_mask(df: pd.DataFrame) -> np.ndarray:
    """Return boolean mask for warm Dev seasons (strictly `split == 'dev'` and season > first season)."""
    first_sea = df.groupby("segment")["season"].min().to_dict()
    is_dev = (df["split"] == "dev").to_numpy(dtype=bool)
    is_warm = np.array(
        [str(sea) > first_sea[seg] for seg, sea in zip(df["segment"].tolist(), df["season"].tolist())],
        dtype=bool,
    )
    return is_dev & is_warm


def _score_dev_objective(df_dev: pd.DataFrame, p_col: str, warm_mask: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """
    Strictly Dev-only objective combining total warm-Dev Log-Loss (60%) and
    4-segment macro-average warm-Dev Log-Loss (40%) so smaller segments (PL_M, PL_W)
    are not drowned out by IT_M/IT_W.
    """
    sub = df_dev.loc[warm_mask]
    y = sub["y_home"].to_numpy(dtype=np.float64)
    p = sub[p_col].to_numpy(dtype=np.float64)
    total_ll = float(binary_log_loss_per_sample(y, p).mean())
    seg_lls: Dict[str, float] = {}
    for seg in SEGMENTS:
        sm = (sub["segment"] == seg).to_numpy(dtype=bool)
        if sm.sum() > 0:
            seg_lls[seg] = float(binary_log_loss_per_sample(y[sm], p[sm]).mean())
    macro_ll = float(np.mean(list(seg_lls.values())))
    obj = 0.60 * total_ll + 0.40 * macro_ll
    seg_lls["total_warm_dev"] = total_ll
    seg_lls["macro_warm_dev"] = macro_ll
    seg_lls["objective"] = obj
    return obj, seg_lls


def tune_hyperparameters_on_dev(played_all: pd.DataFrame) -> CoreConfig:
    """
    Coordinate-descent hyperparameter tuning STRICTLY on `played_all[split == 'dev']`.
    OOS validation and holdout rows are physically dropped before tuning begins!
    """
    dev_df = played_all.loc[played_all["split"] == "dev"].reset_index(drop=True)
    warm_mask = _dev_warm_mask(dev_df)
    print(f"[TUNE-DEV] Tuning strictly on Dev rows={len(dev_df)} (warm_dev={int(warm_mask.sum())}). OOS rows excluded.")

    cfg = CoreConfig()
    # Dummy glicko output used while tuning Elo independently (for speed)
    dummy_glicko = Glicko2ContinuousMargin(cfg.glicko2).run_causal(dev_df, None)[0]

    def eval_elo(ecfg: EloConfig, c_cfg: CoreConfig) -> Tuple[float, Dict[str, float]]:
        ep, _ = HybridMarginElo(ecfg).run_causal(dev_df, None)
        tmp_cfg = copy.copy(c_cfg)
        tmp_cfg.elo = ecfg
        tmp_cfg.active_model = "elo"
        pred, _, _ = run_walkforward_calibration_and_sets(
            dev_df, ep, dummy_glicko, tmp_cfg, fit_set_model=False
        )
        return _score_dev_objective(pred, "elo_p_home", warm_mask)

    best_elo = copy.deepcopy(cfg.elo)
    best_elo_obj, best_elo_det = eval_elo(best_elo, cfg)
    print(f"[TUNE-DEV] Initial Elo obj={best_elo_obj:.5f} (tot={best_elo_det['total_warm_dev']:.5f}, macro={best_elo_det['macro_warm_dev']:.5f})")

    elo_grids: List[Tuple[str, List[Any]]] = [
        ("w_pt", [0.0, 0.35, 0.50, 0.65, 0.80, 0.90, 1.0]),
        ("pt_logit_scale", [18.0, 24.0, 30.0, 36.0, 44.0]),
        ("tb_atten", [0.25, 0.50, 0.70, 0.85, 1.0]),
        ("w_win", [0.0, 0.08, 0.15, 0.25]),
        ("k_base", [20.0, 28.0, 36.0, 44.0, 54.0, 64.0]),
        ("early_boost", [0.0, 0.40, 0.75, 1.15, 1.60]),
        ("early_tau", [3.0, 5.0, 8.0, 12.0]),
        ("tb_k_mult", [0.65, 0.80, 0.90, 1.0]),
        ("shrink", [0.55, 0.65, 0.72, 0.78, 0.84, 0.90]),
        ("tier2_gap", [60.0, 90.0, 120.0, 150.0, 185.0]),
        ("newcomer_pen_t1", [0.0, 30.0, 55.0, 80.0, 110.0]),
        ("newcomer_pen_t2", [0.0, 15.0, 30.0, 50.0]),
        ("return_gap_pen_t1", [0.0, 25.0, 50.0, 80.0]),
        ("newcomer_k_boost", [0.0, 0.25, 0.50, 0.85]),
        ("hca_init", [32.0, 44.0, 56.0, 68.0]),
        ("hca_lr", [0.0, 1.5, 3.0, 5.0, 8.0]),
    ]

    for round_idx in range(2):
        improved = False
        for param, vals in elo_grids:
            for v in vals:
                cand = copy.deepcopy(best_elo)
                setattr(cand, param, v)
                if param == "tier2_gap":
                    cand.tier3_gap = round(1.9 * float(v), 1)
                obj, det = eval_elo(cand, cfg)
                if obj < best_elo_obj - 1e-6:
                    best_elo_obj = obj
                    best_elo_det = det
                    best_elo = cand
                    improved = True
        print(
            f"[TUNE-DEV] Elo round {round_idx+1}: obj={best_elo_obj:.5f} "
            f"(tot={best_elo_det['total_warm_dev']:.5f}, macro={best_elo_det['macro_warm_dev']:.5f}) "
            f"IT_M={best_elo_det['IT_M']:.4f} IT_W={best_elo_det['IT_W']:.4f} "
            f"PL_M={best_elo_det['PL_M']:.4f} PL_W={best_elo_det['PL_W']:.4f}"
        )
        if not improved:
            break

    # Now tune Glicko-2 independently on Dev
    best_elo_played, _ = HybridMarginElo(best_elo).run_causal(dev_df, None)

    def eval_glicko(gcfg: Glicko2Config, c_cfg: CoreConfig) -> Tuple[float, Dict[str, float]]:
        gp, _ = Glicko2ContinuousMargin(gcfg).run_causal(dev_df, None)
        tmp_cfg = copy.copy(c_cfg)
        tmp_cfg.glicko2 = gcfg
        tmp_cfg.active_model = "glicko2"
        pred, _, _ = run_walkforward_calibration_and_sets(
            dev_df, best_elo_played, gp, tmp_cfg, fit_set_model=False
        )
        return _score_dev_objective(pred, "glicko_p_home", warm_mask)

    best_glicko = copy.deepcopy(cfg.glicko2)
    # Seed shared target/prior params from tuned Elo
    best_glicko.w_pt = best_elo.w_pt
    best_glicko.pt_logit_scale = best_elo.pt_logit_scale
    best_glicko.tb_atten = best_elo.tb_atten
    best_glicko.w_win = best_elo.w_win
    best_glicko.tier2_gap = best_elo.tier2_gap
    best_glicko.tier3_gap = best_elo.tier3_gap
    best_glicko.newcomer_pen_t1 = best_elo.newcomer_pen_t1
    best_glicko.newcomer_pen_t2 = best_elo.newcomer_pen_t2
    best_glicko.return_gap_pen_t1 = best_elo.return_gap_pen_t1
    best_glicko.shrink = best_elo.shrink
    best_glicko.hca_init = best_elo.hca_init
    best_glicko.hca_lr = best_elo.hca_lr

    best_g_obj, best_g_det = eval_glicko(best_glicko, cfg)
    print(f"[TUNE-DEV] Initial Glicko2 obj={best_g_obj:.5f} (tot={best_g_det['total_warm_dev']:.5f}, macro={best_g_det['macro_warm_dev']:.5f})")

    glicko_grids: List[Tuple[str, List[Any]]] = [
        ("margin_var_scale", [0.25, 0.40, 0.55, 0.75, 1.0, 1.35]),
        ("min_rd", [30.0, 45.0, 60.0, 75.0, 90.0]),
        ("offseason_rd_add", [40.0, 65.0, 90.0, 120.0, 155.0]),
        ("init_rd", [120.0, 160.0, 200.0, 240.0]),
        ("newcomer_rd", [140.0, 180.0, 220.0, 260.0]),
        ("tau", [0.25, 0.40, 0.60, 0.85, 1.10]),
        ("tb_weight", [0.60, 0.80, 1.0]),
        ("shrink", [0.58, 0.68, 0.75, 0.82, 0.88]),
        ("tier2_gap", [70.0, 100.0, 130.0, 165.0]),
        ("newcomer_pen_t1", [20.0, 45.0, 70.0, 95.0]),
        ("hca_lr", [0.0, 2.0, 4.0, 7.0]),
        ("w_pt", [0.50, 0.65, 0.80, 0.90, 1.0]),
        ("pt_logit_scale", [20.0, 28.0, 36.0, 44.0]),
    ]

    for round_idx in range(2):
        improved = False
        for param, vals in glicko_grids:
            for v in vals:
                cand = copy.deepcopy(best_glicko)
                setattr(cand, param, v)
                if param == "tier2_gap":
                    cand.tier3_gap = round(1.9 * float(v), 1)
                if cand.max_rd < max(cand.init_rd, cand.newcomer_rd):
                    cand.max_rd = max(cand.init_rd, cand.newcomer_rd) + 20.0
                obj, det = eval_glicko(cand, cfg)
                if obj < best_g_obj - 1e-6:
                    best_g_obj = obj
                    best_g_det = det
                    best_glicko = cand
                    improved = True
        print(
            f"[TUNE-DEV] Glicko2 round {round_idx+1}: obj={best_g_obj:.5f} "
            f"(tot={best_g_det['total_warm_dev']:.5f}, macro={best_g_det['macro_warm_dev']:.5f}) "
            f"IT_M={best_g_det['IT_M']:.4f} IT_W={best_g_det['IT_W']:.4f} "
            f"PL_M={best_g_det['PL_M']:.4f} PL_W={best_g_det['PL_W']:.4f}"
        )
        if not improved:
            break

    # Tune calibration mode & ensemble weight strictly on Dev
    best_ep, _ = HybridMarginElo(best_elo).run_causal(dev_df, None)
    best_gp, _ = Glicko2ContinuousMargin(best_glicko).run_causal(dev_df, None)

    best_cfg = CoreConfig(elo=best_elo, glicko2=best_glicko, active_model="ensemble")
    best_ens_obj = 999.0
    best_ens_det: Dict[str, float] = {}

    for cal_mode in ("temp", "platt_sym", "platt_full"):
        for cal_reg in (0.002, 0.01, 0.03):
            for cal_win in (None, 5, 8):
                for w_elo in (0.0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0, None):
                    cand_cfg = CoreConfig(
                        elo=best_elo,
                        glicko2=best_glicko,
                        active_model="ensemble",
                        ensemble_w_elo=w_elo,
                        calibration_mode=cal_mode,
                        cal_reg=cal_reg,
                        cal_window_seasons=cal_win,
                    )
                    pred, _, _ = run_walkforward_calibration_and_sets(
                        dev_df, best_ep, best_gp, cand_cfg, fit_set_model=False
                    )
                    obj, det = _score_dev_objective(pred, "ensemble_p_home", warm_mask)
                    if obj < best_ens_obj - 1e-6:
                        best_ens_obj = obj
                        best_ens_det = det
                        best_cfg = cand_cfg

    print(
        f"[TUNE-DEV] Best CoreEnsemble on Dev: mode={best_cfg.calibration_mode}, "
        f"reg={best_cfg.cal_reg}, win={best_cfg.cal_window_seasons}, w_elo={best_cfg.ensemble_w_elo} -> "
        f"obj={best_ens_obj:.5f} (tot={best_ens_det['total_warm_dev']:.5f}, macro={best_ens_det['macro_warm_dev']:.5f}) "
        f"IT_M={best_ens_det['IT_M']:.4f} IT_W={best_ens_det['IT_W']:.4f} "
        f"PL_M={best_ens_det['PL_M']:.4f} PL_W={best_ens_det['PL_W']:.4f}"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(TUNED_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(best_cfg.to_dict(), f, indent=2)
    print(f"[TUNE-DEV] Saved Dev-tuned config -> {TUNED_CONFIG_PATH}")
    return best_cfg


def load_tuned_config(path: Path = TUNED_CONFIG_PATH) -> CoreConfig:
    if not path.exists():
        return CoreConfig()
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    elo_cfg = EloConfig(**d.pop("elo"))
    glicko_cfg = Glicko2Config(**d.pop("glicko2"))
    return CoreConfig(elo=elo_cfg, glicko2=glicko_cfg, **d)


def run_strict_leakage_audit(played_df: pd.DataFrame, cfg: CoreConfig) -> Dict[str, Any]:
    """Verify 0-bit future leakage and 0-bit same-day leakage."""
    base_pred, _ = generate_core_for_played_and_scheduled(played_df, None, cfg, fit_set_model=False)

    # 1. Future leakage test (corrupt everything >= 2020-01-01)
    corrupt = played_df.copy()
    fut = corrupt["date"] >= "2020-01-01"
    corrupt.loc[fut, "home_sets"] = 3 - corrupt.loc[fut, "home_sets"].clip(0, 3)
    corrupt.loc[fut, "away_sets"] = 3 - corrupt.loc[fut, "away_sets"].clip(0, 3)
    corrupt.loc[fut, "y_home"] = 1.0 - corrupt.loc[fut, "y_home"]
    corrupt.loc[fut, "home_point_share"] = 1.0 - corrupt.loc[fut, "home_point_share"]
    fut_pred, _ = generate_core_for_played_and_scheduled(corrupt, None, cfg, fit_set_model=False)

    past = played_df["date"] < "2020-01-01"
    max_fut_diff = 0.0
    for col in ("core_p_home", "elo_p_home", "glicko_p_home", "core_home_rating", "core_home_rd"):
        diff = float(np.max(np.abs(base_pred.loc[past, col].to_numpy() - fut_pred.loc[past, col].to_numpy())))
        max_fut_diff = max(max_fut_diff, diff)

    # 2. Same-day causal barrier test (corrupt outcomes on a busy day 2020-01-05)
    same_day = played_df["date"] == "2020-01-05"
    sd_df = played_df.copy()
    sd_df.loc[same_day, "home_sets"] = 0
    sd_df.loc[same_day, "away_sets"] = 3
    sd_df.loc[same_day, "y_home"] = 0.0
    sd_df.loc[same_day, "home_point_share"] = 0.40
    sd_pred, _ = generate_core_for_played_and_scheduled(sd_df, None, cfg, fit_set_model=False)

    max_sd_diff = 0.0
    for col in ("core_p_home", "elo_p_home", "glicko_p_home"):
        diff = float(np.max(np.abs(base_pred.loc[same_day, col].to_numpy() - sd_pred.loc[same_day, col].to_numpy())))
        max_sd_diff = max(max_sd_diff, diff)

    passed = (max_fut_diff == 0.0) and (max_sd_diff == 0.0)
    assert passed, f"Leakage audit failed! max_fut_diff={max_fut_diff}, max_sd_diff={max_sd_diff}"
    return {
        "passed": passed,
        "future_barrier_max_abs_diff": max_fut_diff,
        "same_day_barrier_max_abs_diff": max_sd_diff,
    }


def _evaluate_slice(df: pd.DataFrame, p_col: str, include_sets: bool = False) -> Dict[str, Any]:
    out = binary_metrics(df["y_home"].to_numpy(), df[p_col].to_numpy())
    if include_sets and "core_p_3_0" in df.columns:
        out["handicap_home_m15_ll"] = binary_metrics(
            df["y_home_m15"].to_numpy(), df["core_p_home_m15"].to_numpy()
        )["log_loss"]
        out["handicap_away_m15_ll"] = binary_metrics(
            df["y_away_m15"].to_numpy(), df["core_p_away_m15"].to_numpy()
        )["log_loss"]
        ex_cols = ["core_p_3_0", "core_p_3_1", "core_p_3_2", "core_p_2_3", "core_p_1_3", "core_p_0_3"]
        ex = exact_score_metrics(df["y_exact_idx"].to_numpy(), df[ex_cols].to_numpy(dtype=np.float64))
        out["exact_rps"] = ex["rps"]
        out["exact_multiclass_ll"] = ex["multiclass_ll"]
        out["exact_acc"] = ex["exact_acc"]
    return out


def run_full_benchmark(cfg: CoreConfig) -> Dict[str, Any]:
    t0 = time.time()
    played, sched = load_matches(flatten_boxscores=False)

    print("[BENCHMARK] Running strict 0-bit leakage audit...")
    leak_res = run_strict_leakage_audit(played, cfg)
    print(f"[BENCHMARK] Leakage audit PASSED: {leak_res}")

    # Step 1: Fast pass without set model to compare Elo vs Glicko-2 vs Ensemble on `oos_val`
    print("[BENCHMARK] Running A/B comparison (Elo vs Glicko-2 vs CoreEnsemble)...")
    ab_df, _ = generate_core_for_played_and_scheduled(played, None, cfg, fit_set_model=False)

    val_df = ab_df[ab_df["split"] == "oos_val"]
    model_cols = {
        "elo": "elo_p_home",
        "glicko2": "glicko_p_home",
        "ensemble": "ensemble_p_home",
    }

    val_summary: Dict[str, Dict[str, Any]] = {}
    for m_name, p_col in model_cols.items():
        val_summary[m_name] = {
            "ALL": _evaluate_slice(val_df, p_col),
            **{seg: _evaluate_slice(val_df[val_df["segment"] == seg], p_col) for seg in SEGMENTS},
        }

    # Select winning Core architecture strictly on `oos_val` overall Log-Loss
    best_model_name = min(model_cols.keys(), key=lambda m: val_summary[m]["ALL"]["log_loss"])
    best_per_seg_val = {
        seg: min(model_cols.keys(), key=lambda m: val_summary[m][seg]["log_loss"])
        for seg in SEGMENTS
    }
    print(
        f"[BENCHMARK] OOS Val overall LL -> Elo={val_summary['elo']['ALL']['log_loss']:.4f}, "
        f"Glicko2={val_summary['glicko2']['ALL']['log_loss']:.4f}, "
        f"Ensemble={val_summary['ensemble']['ALL']['log_loss']:.4f} | Winner: {best_model_name}"
    )

    # Step 2: Run winning Core architecture with CoherentBo5SetModel on all played + scheduled matches
    final_cfg = copy.deepcopy(cfg)
    final_cfg.active_model = best_model_name
    print(f"[BENCHMARK] Fitting winning Core (`{best_model_name}`) + CoherentBo5SetModel on 25,073 played + 110 scheduled...")
    t_fit = time.time()
    core_engine = CoreEnsemble(config=final_cfg)
    oof_df, sched_df = core_engine.run(played, sched, fit_set_model=True)
    print(f"[BENCHMARK] Full run with CoherentBo5SetModel finished in {time.time() - t_fit:.2f}s")

    # Step 3: Verify probabilistic coherence on 100% of played and scheduled rows
    ex_cols = ["core_p_3_0", "core_p_3_1", "core_p_3_2", "core_p_2_3", "core_p_1_3", "core_p_0_3"]
    coh_played = check_probabilistic_coherence(
        oof_df[ex_cols].to_numpy(),
        oof_df["core_p_home"].to_numpy(),
        oof_df["core_p_home_m15"].to_numpy(),
        oof_df["core_p_away_m15"].to_numpy(),
    )
    coh_sched = check_probabilistic_coherence(
        sched_df[ex_cols].to_numpy(),
        sched_df["core_p_home"].to_numpy(),
        sched_df["core_p_home_m15"].to_numpy(),
        sched_df["core_p_away_m15"].to_numpy(),
    )
    assert coh_played["passed"] and coh_sched["passed"], f"Coherence failed: {coh_played}, {coh_sched}"
    print(f"[BENCHMARK] Coherence PASSED (played max_ml_err={coh_played['max_ml_err']:.2e}, sched={coh_sched['max_ml_err']:.2e})")

    # Step 4: Compile complete A/B metrics across splits & segments
    splits_def = {
        "dev": oof_df["split"] == "dev",
        "oos_val": oof_df["split"] == "oos_val",
        "oos_holdout": oof_df["split"] == "oos_holdout",
        "full_oos": oof_df["is_oos"].astype(bool),
    }

    ab_results: Dict[str, Any] = {}
    for sp_name, sp_mask in splits_def.items():
        sp_df = oof_df.loc[sp_mask]
        ab_results[sp_name] = {}
        for m_name, p_col in [("elo", "elo_p_home"), ("glicko2", "glicko_p_home"), ("ensemble", "ensemble_p_home"), ("best_core", "core_p_home")]:
            inc_sets = m_name == "best_core"
            ab_results[sp_name][m_name] = {
                "ALL": _evaluate_slice(sp_df, p_col, include_sets=inc_sets),
                **{
                    seg: _evaluate_slice(sp_df[sp_df["segment"] == seg], p_col, include_sets=inc_sets)
                    for seg in SEGMENTS
                },
            }

    # Step 5: Exact HANDOFF_STAGE2.md benchmark slice comparison
    oos_df = oof_df.loc[oof_df["is_oos"].astype(bool)]
    handoff_slices = {
        "IT_M": oos_df[oos_df["segment"] == "IT_M"],
        "IT_M_A1": oos_df[(oos_df["segment"] == "IT_M") & (oos_df["division_tier"] == 1)],
        "IT_W": oos_df[oos_df["segment"] == "IT_W"],
        "IT_W_A1": oos_df[(oos_df["segment"] == "IT_W") & (oos_df["division_tier"] == 1)],
        "PL_M": oos_df[oos_df["segment"] == "PL_M"],
        "PL_M_2024_25": oof_df[(oof_df["segment"] == "PL_M") & (oof_df["season"] == "2024-25")],
        "PL_M_2026_27": oof_df[(oof_df["segment"] == "PL_M") & (oof_df["season"] == "2026-27")],
        "PL_W": oos_df[oos_df["segment"] == "PL_W"],
    }
    handoff_comparison: Dict[str, Any] = {}
    for sl_name, sl_df in handoff_slices.items():
        cur_m = _evaluate_slice(sl_df, "core_p_home", include_sets=True)
        elo_m = _evaluate_slice(sl_df, "elo_p_home", include_sets=False)
        gli_m = _evaluate_slice(sl_df, "glicko_p_home", include_sets=False)
        ref = HANDOFF_BENCHMARKS[sl_name]
        handoff_comparison[sl_name] = {
            "best_core": cur_m,
            "elo_ll": elo_m["log_loss"],
            "glicko2_ll": gli_m["log_loss"],
            "handoff_ref": ref,
            "delta_ll_vs_handoff": round(cur_m["log_loss"] - ref["log_loss"], 5),
            "delta_auc_vs_handoff": round(cur_m["auc"] - ref["auc"], 5),
            "beats_handoff_ll": bool(cur_m["log_loss"] <= ref["log_loss"]),
        }

    # Step 6: Paired bootstrap 95% CIs (Full OOS, OOS Val, OOS Holdout)
    bootstrap_tests: Dict[str, Any] = {}
    for sp_name in ("oos_val", "oos_holdout", "full_oos"):
        sp_df = oof_df.loc[splits_def[sp_name]]
        y_sp = sp_df["y_home"].to_numpy()
        ll_core = binary_log_loss_per_sample(y_sp, sp_df["core_p_home"].to_numpy())
        ll_elo = binary_log_loss_per_sample(y_sp, sp_df["elo_p_home"].to_numpy())
        ll_gli = binary_log_loss_per_sample(y_sp, sp_df["glicko_p_home"].to_numpy())
        bootstrap_tests[sp_name] = {
            "best_core_vs_elo_ALL": paired_bootstrap_ci(ll_core, ll_elo, n_boot=2000, seed=42),
            "best_core_vs_glicko2_ALL": paired_bootstrap_ci(ll_core, ll_gli, n_boot=2000, seed=42),
            "glicko2_vs_elo_ALL": paired_bootstrap_ci(ll_gli, ll_elo, n_boot=2000, seed=42),
            "by_segment": {},
        }
        for seg in SEGMENTS:
            sm = (sp_df["segment"] == seg).to_numpy(dtype=bool)
            bootstrap_tests[sp_name]["by_segment"][seg] = {
                "best_core_vs_elo": paired_bootstrap_ci(ll_core[sm], ll_elo[sm], n_boot=2000, seed=42),
                "best_core_vs_glicko2": paired_bootstrap_ci(ll_core[sm], ll_gli[sm], n_boot=2000, seed=42),
            }

    # Step 7: Per-season OOS breakdown & reliability table
    per_season: Dict[str, Dict[str, Any]] = {}
    for seg in SEGMENTS:
        per_season[seg] = {}
        seg_oos = oof_df[(oof_df["segment"] == seg) & (oof_df["is_oos"])]
        for sea, g in seg_oos.groupby("season", sort=True):
            m_core = _evaluate_slice(g, "core_p_home", include_sets=True)
            m_elo = _evaluate_slice(g, "elo_p_home")
            m_gli = _evaluate_slice(g, "glicko_p_home")
            per_season[seg][str(sea)] = {
                "split": str(g["split"].iloc[0]),
                "n": int(len(g)),
                "core_ll": round(m_core["log_loss"], 4),
                "core_auc": round(m_core["auc"], 4),
                "core_acc": round(m_core["acc"], 4),
                "core_rps": round(m_core["exact_rps"], 4),
                "core_hm15_ll": round(m_core["handicap_home_m15_ll"], 4),
                "elo_ll": round(m_elo["log_loss"], 4),
                "glicko2_ll": round(m_gli["log_loss"], 4),
            }

    reliability_full_oos = calibration_bins_table(
        oos_df["y_home"].to_numpy(), oos_df["core_p_home"].to_numpy()
    )

    # Step 8: Save artifacts
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(OOF_PARQUET_PATH, index=False)
    sched_df.to_parquet(SCHED_PARQUET_PATH, index=False)

    report: Dict[str, Any] = {
        "chosen_core_model": best_model_name,
        "best_per_segment_on_oos_val": best_per_seg_val,
        "config": final_cfg.to_dict(),
        "leakage_audit": leak_res,
        "coherence": {"played": coh_played, "scheduled": coh_sched},
        "ab_metrics_by_split": ab_results,
        "handoff_benchmark_comparison": handoff_comparison,
        "paired_bootstrap_95ci": bootstrap_tests,
        "per_season_oos": per_season,
        "reliability_bins_full_oos": reliability_full_oos,
        "final_pre_season_2026_27_pl_m_calibration": core_engine.calibration_log.get("PL_M", {}).get("2026-27", {}),
        "scheduled_summary": {
            "n_matches": int(len(sched_df)),
            "date_min": str(sched_df["date"].min()),
            "date_max": str(sched_df["date"].max()),
            "mean_p_home": round(float(sched_df["core_p_home"].mean()), 4),
            "min_p_home": round(float(sched_df["core_p_home"].min()), 4),
            "max_p_home": round(float(sched_df["core_p_home"].max()), 4),
        },
        "runtime_seconds": round(time.time() - t0, 2),
    }

    with open(BENCHMARK_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n[BENCHMARK] Saved artifacts:")
    print(f"  - {BENCHMARK_JSON_PATH}")
    print(f"  - {OOF_PARQUET_PATH} ({oof_df.shape})")
    print(f"  - {SCHED_PARQUET_PATH} ({sched_df.shape})")

    # Print clean summary table
    print("\n=== HANDOFF_STAGE2.MD BENCHMARK COMPARISON (FULL OOS) ===")
    print(f"{'Slice':14s} | {'n':>5s} | {'Core LL':>7s} | {'Ref LL':>7s} | {'Delta':>8s} | {'Elo LL':>7s} | {'Gli LL':>7s} | {'AUC':>6s} | {'ECE':>6s} | {'H-1.5':>6s} | {'RPS':>6s}")
    print("-" * 112)
    for sl_name, row in handoff_comparison.items():
        bc = row["best_core"]
        ref = row["handoff_ref"]
        print(
            f"{sl_name:14s} | {bc['n']:5d} | {bc['log_loss']:7.4f} | {ref['log_loss']:7.4f} | "
            f"{row['delta_ll_vs_handoff']:+8.4f} | {row['elo_ll']:7.4f} | {row['glicko2_ll']:7.4f} | "
            f"{bc['auc']:6.4f} | {bc['ece']:6.4f} | {bc['handicap_home_m15_ll']:6.4f} | {bc['exact_rps']:6.4f}"
        )

    print("\n=== SPLIT BREAKDOWN (ALL SEGMENTS COMBINED) ===")
    for sp_name in ("dev", "oos_val", "oos_holdout", "full_oos"):
        bc = ab_results[sp_name]["best_core"]["ALL"]
        el = ab_results[sp_name]["elo"]["ALL"]
        gl = ab_results[sp_name]["glicko2"]["ALL"]
        en = ab_results[sp_name]["ensemble"]["ALL"]
        print(
            f"{sp_name:12s} (n={bc['n']:5d}): Core={bc['log_loss']:.4f} (AUC={bc['auc']:.4f}, Acc={bc['acc']*100:.2f}%, ECE={bc['ece']:.4f}, H-1.5={bc['handicap_home_m15_ll']:.4f}, RPS={bc['exact_rps']:.4f}) | "
            f"Elo={el['log_loss']:.4f} | Gli={gl['log_loss']:.4f} | Ens={en['log_loss']:.4f}"
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Layer 1 Core Match-Only Benchmark")
    parser.add_argument("--tune-dev", action="store_true", help="Tune hyperparameters strictly on Dev split")
    parser.add_argument("--benchmark", action="store_true", help="Run full A/B benchmark and save outputs")
    args = parser.parse_args()

    if not args.tune_dev and not args.benchmark:
        args.benchmark = True

    if args.tune_dev:
        played, _ = load_matches(flatten_boxscores=False)
        cfg = tune_hyperparameters_on_dev(played)
    else:
        cfg = load_tuned_config()

    if args.benchmark:
        run_full_benchmark(cfg)


if __name__ == "__main__":
    main()
