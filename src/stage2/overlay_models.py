"""
Layer 2 (Rich Boxscore Overlay + Missingness-Aware Gating) and Layer 3 (Causal Cold-Start)
in a strict Expanding-Season Walk-Forward framework.

Mathematical guarantee on missing-boxscore seasons (`PL_M 2024-25`, `PL_M 2026-27`):
  Every Layer 2 residual operates in logit space with explicit Core offset:
      final_logit = core_logit + gate_box * delta_box(x) + gate_cs * delta_cs(x_cs)
  Whenever `gate_box == 0.0` and `gate_cs == 0.0`, `final_logit == core_logit` bit-for-bit,
  guaranteeing ZERO degradation on match-only seasons!

Supports A/B testing of:
  - M1: Mechanistic Markov Gated Residual
  - M2: L2-Regularized Offset Residual Logistic Regression (Markov + Causal Z-Boxscores)
  - M3: Shallow Regularized Offset Residual LightGBM (Markov + Causal Z-Boxscores)
  - M4: Hybrid Causal Blend (M2 + M3)
  - Pooling strategy: Per-Gender (`M` = IT_M+PL_M, `W` = IT_W+PL_W) vs Per-Segment
  - Layer 3 Cold-Start gated residual (rounds 2-8 strictly from prior-season PMS)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.stage2.set_model import CoherentBo5SetModel

# Causally standardized boxscore + Markov features for Layer 2 Overlay
OVERLAY_FEATURE_COLS: Tuple[str, ...] = (
    "markov_logit",
    "diff_so_rate",
    "diff_bp_rate",
    "diff_z_attack_eff_pct",
    "diff_z_attack_pct",
    "diff_z_serve_eff_pct",
    "diff_z_aces_per_serve",
    "diff_z_reception_pos_pct",
    "diff_z_reception_perf_pct",
    "diff_z_blocks_per_set",
    "diff_z_rec_err_rate",
    "diff_z_earned_pts_per_set",
    "diff_z_unforced_err_diff_per_set",
    "diff_opp_adj_attack_z",
    "diff_opp_adj_rec_z",
    "diff_serve_dom",
    "diff_rec_block_dom",
    "diff_offense_dom",
)

MARKOV_ONLY_COLS: Tuple[str, ...] = (
    "markov_logit",
    "diff_so_rate",
    "diff_bp_rate",
)

COLDSTART_FEATURE_COLS: Tuple[str, ...] = (
    "cs_diff_lineup_prior",
    "cs_diff_continuity",
    "cs_cont_x_core_logit",
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _fit_offset_logistic(
    X: np.ndarray,
    y: np.ndarray,
    offset_logit: np.ndarray,
    gate: np.ndarray,
    l2_lambda: float = 15.0,
    sample_weight: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit L2-regularized logistic regression with explicit offset and per-row gate:
        p_i = sigmoid(offset_logit_i + gate_i * (X_std_i @ w))
    Note: No intercept is added inside the gated residual because HCA & baseline
    intercept are already calibrated inside `offset_logit` (Core).
    Returns `(weights, col_mean, col_std)` fitted strictly on training rows.
    """
    n, d = X.shape
    X_clean = np.where(np.isfinite(X), X, 0.0)
    mask = gate > 1e-4
    if int(mask.sum()) < 80:
        return np.zeros(d, dtype=np.float64), np.zeros(d, dtype=np.float64), np.ones(d, dtype=np.float64)

    mu = X_clean[mask].mean(axis=0)
    sd = X_clean[mask].std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xs = np.clip((X_clean - mu) / sd, -5.0, 5.0)
    # Pre-multiply by gate so gradient & Hessian respect Missingness-Aware Gating
    G_X = Xs * gate[:, None]

    sw = (
        np.ones(n, dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )
    sw = sw / np.maximum(sw.mean(), 1e-12)

    def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(offset_logit + G_X @ w, -25.0, 25.0)
        # Numerically stable binary cross-entropy: log(1 + exp(z)) - y*z
        nll = np.logaddexp(0.0, z) - y * z
        loss = float(np.mean(sw * nll)) + 0.5 * (l2_lambda / max(n, 1)) * float(np.dot(w, w))
        p = _sigmoid(z)
        err = sw * (p - y) / n
        grad = G_X.T @ err + (l2_lambda / max(n, 1)) * w
        return loss, grad

    res = minimize(
        loss_and_grad,
        x0=np.zeros(d, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 100, "ftol": 1e-8},
    )
    w_hat = res.x if np.all(np.isfinite(res.x)) else np.zeros(d, dtype=np.float64)
    return w_hat, mu, sd


def _predict_offset_logistic(
    X: np.ndarray,
    gate: np.ndarray,
    w: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
) -> np.ndarray:
    X_clean = np.where(np.isfinite(X), X, 0.0)
    Xs = np.clip((X_clean - mu) / sd, -5.0, 5.0)
    return gate * (Xs @ w)


def _fit_predict_residual_lgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    offset_train: np.ndarray,
    gate_train: np.ndarray,
    X_val: Optional[np.ndarray],
    y_val: Optional[np.ndarray],
    offset_val: Optional[np.ndarray],
    gate_val: Optional[np.ndarray],
    X_test: np.ndarray,
    gate_test: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """
    Fit shallow, heavily regularized LightGBM residual booster on top of `offset_logit`
    using ONLY rows with valid boxscore history (`gate > 0.10`), then gate test deltas
    smoothly by `gate_test`.
    Returns `(gated_delta_test, shrink_alpha)`.
    """
    tr_mask = gate_train > 0.10
    if int(tr_mask.sum()) < 300:
        return np.zeros(len(X_test), dtype=np.float64), 0.0

    X_tr = np.where(np.isfinite(X_train[tr_mask]), X_train[tr_mask], np.nan)
    y_tr = y_train[tr_mask]
    off_tr = offset_train[tr_mask]
    w_tr = gate_train[tr_mask]

    dtrain = lgb.Dataset(X_tr, label=y_tr, init_score=off_tr, weight=w_tr, free_raw_data=False)

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.025,
        "num_leaves": 7,
        "max_depth": 3,
        "min_child_samples": 120,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.70,
        "reg_alpha": 2.0,
        "reg_lambda": 25.0,
        "min_gain_to_split": 0.05,
        "verbose": -1,
        "n_jobs": 4,
        "seed": seed,
        "deterministic": True,
    }

    valid_sets = [dtrain]
    num_rounds = 120
    callbacks = []
    use_val = (
        X_val is not None
        and y_val is not None
        and offset_val is not None
        and gate_val is not None
        and int((gate_val > 0.10).sum()) >= 120
    )
    if use_val:
        vm = gate_val > 0.10
        dval = lgb.Dataset(
            np.where(np.isfinite(X_val[vm]), X_val[vm], np.nan),
            label=y_val[vm],
            init_score=offset_val[vm],
            weight=gate_val[vm],
            reference=dtrain,
            free_raw_data=False,
        )
        valid_sets = [dval]
        num_rounds = 250
        callbacks = [lgb.early_stopping(stopping_rounds=25, verbose=False)]

    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=num_rounds,
        valid_sets=valid_sets,
        callbacks=callbacks,
    )

    best_it = booster.best_iteration if (use_val and booster.best_iteration and booster.best_iteration > 0) else min(80, num_rounds)
    if use_val and best_it <= 1:
        # Early stopping found no improvement over Core on validation season
        return np.zeros(len(X_test), dtype=np.float64), 0.0

    # Calibrate scalar damping alpha in [0, 1] on validation season if available
    alpha = 0.65
    if use_val:
        vm = gate_val > 0.10
        raw_val_delta = booster.predict(
            np.where(np.isfinite(X_val[vm]), X_val[vm], np.nan),
            raw_score=True,
            num_iteration=best_it,
        )
        yv = y_val[vm]
        ov = offset_val[vm]
        gv = gate_val[vm]

        def val_nll(a_arr: np.ndarray) -> float:
            a = float(a_arr[0])
            z = np.clip(ov + a * gv * raw_val_delta, -25.0, 25.0)
            return float(np.mean(np.logaddexp(0.0, z) - yv * z)) + 0.0005 * (a ** 2)

        res = minimize(val_nll, x0=np.array([0.5]), bounds=[(0.0, 1.0)], method="L-BFGS-B")
        alpha = float(res.x[0]) if res.success else 0.5

    raw_test_delta = booster.predict(
        np.where(np.isfinite(X_test), X_test, np.nan),
        raw_score=True,
        num_iteration=best_it,
    )
    return alpha * gate_test * raw_test_delta, alpha


def _prepare_combined_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Add interaction & normalized context features strictly from pre-match columns."""
    out = df.copy()
    core_l = _safe_logit(out["core_p_home"].to_numpy(dtype=np.float64))
    out["core_cal_logit"] = core_l
    out["markov_minus_core"] = out["markov_logit"].to_numpy(dtype=np.float64) - (
        core_l - out["core_hca_logit"].to_numpy(dtype=np.float64)
    )
    out["cs_cont_x_core_logit"] = (
        out["cs_diff_continuity"].to_numpy(dtype=np.float64) * np.clip(core_l, -3.0, 3.0)
    )
    out["is_pl_ind"] = (out["country"].astype(str) == "PL").astype("float64")
    out["is_tier1_ind"] = (out["division_tier"] == 1).astype("float64")
    out["core_rd_diff"] = (
        out["core_home_rd"].to_numpy(dtype=np.float64)
        - out["core_away_rd"].to_numpy(dtype=np.float64)
    )
    return out


def run_expanding_season_overlay(
    merged_played: pd.DataFrame,
    merged_scheduled: Optional[pd.DataFrame],
    variant: str = "hybrid",
    pooling: str = "gender",
    include_coldstart: bool = True,
    l2_lambda: float = 40.0,
    fit_set_model: bool = True,
    use_step2_cal: bool = False,
    use_rd_set_model: bool = True,
    set_model_pooling: str = "gender",
    pre_season_cutoff: Optional[str] = None,
    custom_l2_cols: Optional[Dict[str, Sequence[str]]] = None,
    l2_lambda_by_group: Optional[Dict[str, float]] = None,
    l3_cs_cols: Optional[Sequence[str]] = None,
    l3_cs_lambda: float = 60.0,
    include_l3_absence: bool = False,
    l3_abs_cols: Optional[Sequence[str]] = None,
    l3_abs_lambda: float = 60.0,
    order: str = "l2_then_l3",
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, object]]:
    """
    Execute strict expanding-season walk-forward Layer 2 (+ optional Layer 3) overlay.

    Parameters
    ----------
    variant : {'none', 'markov', 'logreg', 'lgb', 'hybrid'}
    pooling : {'gender', 'segment'}
    include_coldstart : bool
        If True, add Layer 3a strictly causal PMS Cold-Start / RAPM residual (`cs_gate_weight`).
    include_l3_absence : bool
        If True, add Layer 3b strictly causal in-season lag-1 absence residual (`l3_abs_gate_weight`).
    use_step2_cal : bool
        Legacy Stage 2 post-calibration (default False — Auditor Fix 2A removes it).
    set_model_pooling : {'gender', 'segment'}
        Pool `CoherentBo5SetModel` fit per gender (recommended by Auditor) or per segment.
    order : {'l2_then_l3', 'l3_then_l2'}
        Fitting order of residuals (`l3_then_l2` fits L3b -> L3a -> L2 as required by Auditor).
    """
    df = _prepare_combined_matrix(merged_played)
    sched = _prepare_combined_matrix(merged_scheduled) if merged_scheduled is not None and len(merged_scheduled) > 0 else None

    default_feat_cols = list(MARKOV_ONLY_COLS) if variant == "markov" else list(OVERLAY_FEATURE_COLS) + ["markov_minus_core"]
    lgb_cols = list(OVERLAY_FEATURE_COLS) + [
        "markov_minus_core",
        "core_cal_logit",
        "is_pl_ind",
        "is_tier1_ind",
        "min_box_eff_n",
    ]
    cs_cols = list(l3_cs_cols) if l3_cs_cols is not None else list(COLDSTART_FEATURE_COLS)
    abs_cols = list(l3_abs_cols) if l3_abs_cols is not None else ["l3_diff_miss_sets_top7", "l3_diff_miss_pts_gw"]

    def _get_l2_cols(grp_name: str) -> List[str]:
        if custom_l2_cols is not None and grp_name in custom_l2_cols:
            return list(custom_l2_cols[grp_name])
        if custom_l2_cols is not None and "ALL" in custom_l2_cols:
            return list(custom_l2_cols["ALL"])
        return default_feat_cols

    def _get_l2_lam(grp_name: str) -> float:
        if l2_lambda_by_group is not None and grp_name in l2_lambda_by_group:
            return float(l2_lambda_by_group[grp_name])
        return float(l2_lambda)

    group_col = "gender" if pooling == "gender" else "segment"
    groups = sorted(df[group_col].unique().tolist())

    n = len(df)
    delta_l2_all = np.zeros(n, dtype=np.float64)
    delta_l3_cs_all = np.zeros(n, dtype=np.float64)
    delta_l3_abs_all = np.zeros(n, dtype=np.float64)
    delta_l3_all = np.zeros(n, dtype=np.float64)
    p_home_final = df["core_p_home"].to_numpy(dtype=np.float64).copy()
    p_exact_final = np.zeros((n, 6), dtype=np.float64)
    p_hm15_final = np.zeros(n, dtype=np.float64)
    p_am15_final = np.zeros(n, dtype=np.float64)
    p_3s_final = np.zeros(n, dtype=np.float64)
    p_4s_final = np.zeros(n, dtype=np.float64)
    p_5s_final = np.zeros(n, dtype=np.float64)

    # Also track per-season fitted models for diagnostics
    diagnostics: Dict[str, object] = {
        "variant": variant,
        "pooling": pooling,
        "include_coldstart": include_coldstart,
        "include_l3_absence": include_l3_absence,
        "order": order,
        "l2_lambda": l2_lambda,
        "use_step2_cal": use_step2_cal,
        "set_model_pooling": set_model_pooling,
        "use_rd_set_model": use_rd_set_model,
        "lgb_alphas": [],
    }

    # Step 1: Expanding-season walk-forward for Layer 2 + Layer 3 residuals
    for grp in groups:
        g_mask = (df[group_col] == grp).to_numpy()
        g_seasons = sorted(df.loc[g_mask, "season"].unique().tolist())
        feat_cols = _get_l2_cols(grp)
        lam_grp = _get_l2_lam(grp)

        # Keep track of causal OOF deltas for blend weight / stacking strictly on < S
        oof_delta_lr = np.zeros(n, dtype=np.float64)
        oof_delta_lgb = np.zeros(n, dtype=np.float64)

        for s_idx, season in enumerate(g_seasons):
            cur_mask = g_mask & (df["season"] == season).to_numpy()
            hist_mask = g_mask & (df["season"] < season).to_numpy()

            n_hist = int(hist_mask.sum())
            if n_hist < 300:
                continue

            y_h = df.loc[hist_mask, "y_home"].to_numpy(dtype=np.float64)
            off_core_h = df.loc[hist_mask, "core_cal_logit"].to_numpy(dtype=np.float64)

            def _run_l2(offset_hist: np.ndarray) -> np.ndarray:
                if variant == "none" or not feat_cols:
                    return np.zeros(int(cur_mask.sum()), dtype=np.float64)
                X_h = df.loc[hist_mask, feat_cols].to_numpy(dtype=np.float64)
                g_h = df.loc[hist_mask, "box_gate_weight"].to_numpy(dtype=np.float64)
                X_c = df.loc[cur_mask, feat_cols].to_numpy(dtype=np.float64)
                g_c = df.loc[cur_mask, "box_gate_weight"].to_numpy(dtype=np.float64)

                d_lr = np.zeros(int(cur_mask.sum()), dtype=np.float64)
                if variant in ("markov", "logreg", "hybrid"):
                    w_lr, mu_lr, sd_lr = _fit_offset_logistic(
                        X_h, y_h, offset_hist, g_h, l2_lambda=lam_grp
                    )
                    d_lr = _predict_offset_logistic(X_c, g_c, w_lr, mu_lr, sd_lr)
                    oof_delta_lr[cur_mask] = d_lr

                d_lgb = np.zeros(int(cur_mask.sum()), dtype=np.float64)
                if variant in ("lgb", "hybrid") and s_idx >= 3:
                    val_season = g_seasons[s_idx - 1]
                    tr_mask = g_mask & (df["season"] < val_season).to_numpy()
                    va_mask = g_mask & (df["season"] == val_season).to_numpy()
                    tr_off = df.loc[tr_mask, "core_cal_logit"].to_numpy(dtype=np.float64) + (
                        delta_l3_all[tr_mask] if order == "l3_then_l2" else 0.0
                    )
                    va_off = df.loc[va_mask, "core_cal_logit"].to_numpy(dtype=np.float64) + (
                        delta_l3_all[va_mask] if order == "l3_then_l2" else 0.0
                    )
                    d_lgb, alpha_lgb = _fit_predict_residual_lgb(
                        df.loc[tr_mask, lgb_cols].to_numpy(dtype=np.float64),
                        df.loc[tr_mask, "y_home"].to_numpy(dtype=np.float64),
                        tr_off,
                        df.loc[tr_mask, "box_gate_weight"].to_numpy(dtype=np.float64),
                        df.loc[va_mask, lgb_cols].to_numpy(dtype=np.float64),
                        df.loc[va_mask, "y_home"].to_numpy(dtype=np.float64),
                        va_off,
                        df.loc[va_mask, "box_gate_weight"].to_numpy(dtype=np.float64),
                        df.loc[cur_mask, lgb_cols].to_numpy(dtype=np.float64),
                        g_c,
                        seed=42 + s_idx,
                    )
                    oof_delta_lgb[cur_mask] = d_lgb
                    diagnostics["lgb_alphas"].append((grp, season, round(alpha_lgb, 3)))

                if variant in ("markov", "logreg"):
                    return d_lr
                if variant == "lgb":
                    return d_lgb
                prev_oof_mask = g_mask & (df["season"] < season).to_numpy() & (
                    (np.abs(oof_delta_lr) > 1e-8) | (np.abs(oof_delta_lgb) > 1e-8)
                )
                if int(prev_oof_mask.sum()) >= 300:
                    yp = df.loc[prev_oof_mask, "y_home"].to_numpy(dtype=np.float64)
                    op = df.loc[prev_oof_mask, "core_cal_logit"].to_numpy(dtype=np.float64) + (
                        delta_l3_all[prev_oof_mask] if order == "l3_then_l2" else 0.0
                    )
                    dlr_p = oof_delta_lr[prev_oof_mask]
                    dlg_p = oof_delta_lgb[prev_oof_mask]

                    def blend_nll(wb: np.ndarray) -> float:
                        z = np.clip(op + wb[0] * dlr_p + wb[1] * dlg_p, -25.0, 25.0)
                        return float(np.mean(np.logaddexp(0.0, z) - yp * z)) + (0.5 / max(len(yp), 50)) * (
                            (wb[0] - 0.7) ** 2 + (wb[1] - 0.3) ** 2
                        )

                    res_b = minimize(
                        blend_nll,
                        x0=np.array([0.7, 0.3]),
                        bounds=[(0.0, 1.0), (0.0, 1.0)],
                        method="L-BFGS-B",
                    )
                    w1, w2 = (float(res_b.x[0]), float(res_b.x[1])) if res_b.success else (0.7, 0.3)
                else:
                    w1, w2 = 0.75, 0.25
                return w1 * d_lr + w2 * d_lgb

            def _run_l3_abs(offset_hist: np.ndarray) -> np.ndarray:
                if not include_l3_absence or "l3_abs_gate_weight" not in df.columns:
                    return np.zeros(int(cur_mask.sum()), dtype=np.float64)
                X_ah = df.loc[hist_mask, abs_cols].to_numpy(dtype=np.float64)
                g_ah = df.loc[hist_mask, "l3_abs_gate_weight"].to_numpy(dtype=np.float64)
                X_ac = df.loc[cur_mask, abs_cols].to_numpy(dtype=np.float64)
                g_ac = df.loc[cur_mask, "l3_abs_gate_weight"].to_numpy(dtype=np.float64)
                w_a, mu_a, sd_a = _fit_offset_logistic(
                    X_ah, y_h, offset_hist, g_ah, l2_lambda=l3_abs_lambda
                )
                return _predict_offset_logistic(X_ac, g_ac, w_a, mu_a, sd_a)

            def _run_l3_cs(offset_hist: np.ndarray) -> np.ndarray:
                if not include_coldstart:
                    return np.zeros(int(cur_mask.sum()), dtype=np.float64)
                X_cs_h = df.loc[hist_mask, cs_cols].to_numpy(dtype=np.float64)
                g_cs_h = df.loc[hist_mask, "cs_gate_weight"].to_numpy(dtype=np.float64)
                X_cs_c = df.loc[cur_mask, cs_cols].to_numpy(dtype=np.float64)
                g_cs_c = df.loc[cur_mask, "cs_gate_weight"].to_numpy(dtype=np.float64)
                w_cs, mu_cs, sd_cs = _fit_offset_logistic(
                    X_cs_h, y_h, offset_hist, g_cs_h, l2_lambda=l3_cs_lambda
                )
                return _predict_offset_logistic(X_cs_c, g_cs_c, w_cs, mu_cs, sd_cs)

            if order == "l3_then_l2":
                # Auditor-mandated order: L3b (absence) -> L3a (cold-start/RAPM) -> L2 (boxscore)
                d_abs = _run_l3_abs(off_core_h)
                delta_l3_abs_all[cur_mask] = d_abs
                d_cs = _run_l3_cs(off_core_h + delta_l3_abs_all[hist_mask])
                delta_l3_cs_all[cur_mask] = d_cs
                delta_l3_all[cur_mask] = d_abs + d_cs
                d_l2 = _run_l2(off_core_h + delta_l3_all[hist_mask])
                delta_l2_all[cur_mask] = d_l2
            else:
                d_l2 = _run_l2(off_core_h)
                delta_l2_all[cur_mask] = d_l2
                d_abs = _run_l3_abs(off_core_h + delta_l2_all[hist_mask])
                delta_l3_abs_all[cur_mask] = d_abs
                d_cs = _run_l3_cs(off_core_h + delta_l2_all[hist_mask] + delta_l3_abs_all[hist_mask])
                delta_l3_cs_all[cur_mask] = d_cs
                delta_l3_all[cur_mask] = d_abs + d_cs

    raw_final_logit = df["core_cal_logit"].to_numpy(dtype=np.float64) + delta_l2_all + delta_l3_all

    # Step 2: Expanding-season coherent Bo5 set-model projection (Auditor Fix 2A: NO Step 2
    # post-calibration by default; Fix 3A: RD-aware CoherentBo5SetModel with gender pooling)
    df_rd_rss = np.hypot(
        df["core_home_rd"].to_numpy(dtype=np.float64),
        df["core_away_rd"].to_numpy(dtype=np.float64),
    )
    sm_col = "gender" if set_model_pooling == "gender" else "segment"
    sm_groups = sorted(df[sm_col].unique().tolist())
    segments = sorted(df["segment"].unique().tolist())
    final_set_models: Dict[str, CoherentBo5SetModel] = {}

    if use_step2_cal:
        # Legacy Stage 2 path (preserved only for A/B reproducibility)
        for seg in segments:
            s_mask = (df["segment"] == seg).to_numpy()
            s_seasons = sorted(df.loc[s_mask, "season"].unique().tolist())
            for season in s_seasons:
                cur_mask = s_mask & (df["season"] == season).to_numpy()
                hist_mask = s_mask & (df["season"] < season).to_numpy()
                cur_logit = raw_final_logit[cur_mask]
                if int(hist_mask.sum()) >= 300:
                    yh = df.loc[hist_mask, "y_home"].to_numpy(dtype=np.float64)
                    lh = raw_final_logit[hist_mask]
                    has_ov = (np.abs(delta_l2_all[hist_mask]) + np.abs(delta_l3_all[hist_mask])) > 1e-6
                    if int(has_ov.sum()) >= 200:
                        def cal_nll(ab: np.ndarray) -> float:
                            z = np.clip(ab[0] * lh + ab[1], -25.0, 25.0)
                            return float(np.mean(np.logaddexp(0.0, z) - yh * z)) + 0.01 * (
                                (ab[0] - 1.0) ** 2 + ab[1] ** 2
                            )
                        res_c = minimize(
                            cal_nll,
                            x0=np.array([1.0, 0.0]),
                            bounds=[(0.80, 1.25), (-0.15, 0.15)],
                            method="L-BFGS-B",
                        )
                        a_cal, b_cal = (float(res_c.x[0]), float(res_c.x[1])) if res_c.success else (1.0, 0.0)
                    else:
                        a_cal, b_cal = 1.0, 0.0
                    cur_ov_active = (
                        (df.loc[cur_mask, "box_gate_weight"].to_numpy(dtype=np.float64) > 1e-6)
                        | (df.loc[cur_mask, "cs_gate_weight"].to_numpy(dtype=np.float64) > 1e-6)
                    )
                    cal_logit = np.where(cur_ov_active, a_cal * cur_logit + b_cal, cur_logit)
                else:
                    cal_logit = cur_logit
                p_home_final[cur_mask] = _sigmoid(cal_logit)
    else:
        p_home_final = _sigmoid(raw_final_logit)

    for sm_grp in sm_groups:
        g_mask = (df[sm_col] == sm_grp).to_numpy()
        g_seasons = sorted(df.loc[g_mask, "season"].unique().tolist())
        for season in g_seasons:
            cur_mask = g_mask & (df["season"] == season).to_numpy()
            hist_mask = g_mask & (df["season"] < season).to_numpy()

            set_model = CoherentBo5SetModel()
            if fit_set_model and int(hist_mask.sum()) >= 300:
                set_model.fit(
                    p_home_final[hist_mask],
                    df.loc[hist_mask, "y_exact_idx"].to_numpy(dtype=np.int64),
                    hca_match_logit=df.loc[hist_mask, "core_hca_logit"].to_numpy(dtype=np.float64),
                    rd_rss=df_rd_rss[hist_mask] if use_rd_set_model else None,
                    max_samples=None,
                    fit_c_rd=use_rd_set_model,
                )
            res_set = set_model.predict_from_match_prob(
                p_home_final[cur_mask],
                hca_match_logit=df.loc[cur_mask, "core_hca_logit"].to_numpy(dtype=np.float64),
                rd_rss=df_rd_rss[cur_mask] if use_rd_set_model else None,
            )
            p_home_final[cur_mask] = res_set["p_home"]
            p_exact_final[cur_mask] = res_set["p_exact"]
            p_hm15_final[cur_mask] = res_set["p_home_m15"]
            p_am15_final[cur_mask] = res_set["p_away_m15"]
            p_3s_final[cur_mask] = res_set["p_3sets"]
            p_4s_final[cur_mask] = res_set["p_4sets"]
            p_5s_final[cur_mask] = res_set["p_5sets"]

    # Fit final production set models (strictly < pre_season_cutoff if specified for live invariance)
    for seg in segments:
        seg_gender = "M" if seg.endswith("_M") else "W"
        fit_mask = (df["gender"] == seg_gender).to_numpy() if set_model_pooling == "gender" else (df["segment"] == seg).to_numpy()
        if pre_season_cutoff is not None:
            fit_mask = fit_mask & (df["season"] < pre_season_cutoff).to_numpy()
        prod_set = CoherentBo5SetModel()
        if fit_set_model and int(fit_mask.sum()) >= 300:
            prod_set.fit(
                p_home_final[fit_mask],
                df.loc[fit_mask, "y_exact_idx"].to_numpy(dtype=np.int64),
                hca_match_logit=df.loc[fit_mask, "core_hca_logit"].to_numpy(dtype=np.float64),
                rd_rss=df_rd_rss[fit_mask] if use_rd_set_model else None,
                max_samples=None,
                fit_c_rd=use_rd_set_model,
            )
        final_set_models[seg] = prod_set

    out_played = pd.DataFrame(
        {
            "match_id": df["match_id"].values,
            "delta_l2_logit": delta_l2_all,
            "delta_l3_logit": delta_l3_all,
            "delta_l3_cs_logit": delta_l3_cs_all,
            "delta_l3_abs_logit": delta_l3_abs_all,
            "p_home": p_home_final,
            "p_home_m15": p_hm15_final,
            "p_away_m15": p_am15_final,
            "p_3_0": p_exact_final[:, 0],
            "p_3_1": p_exact_final[:, 1],
            "p_3_2": p_exact_final[:, 2],
            "p_2_3": p_exact_final[:, 3],
            "p_1_3": p_exact_final[:, 4],
            "p_0_3": p_exact_final[:, 5],
            "p_3sets": p_3s_final,
            "p_4sets": p_4s_final,
            "p_5sets": p_5s_final,
        },
        index=df.index,
    )

    out_sched: Optional[pd.DataFrame] = None
    if sched is not None and len(sched) > 0:
        ns = len(sched)
        s_delta_l2 = np.zeros(ns, dtype=np.float64)
        s_delta_l3_cs = np.zeros(ns, dtype=np.float64)
        s_delta_l3_abs = np.zeros(ns, dtype=np.float64)
        s_delta_l3 = np.zeros(ns, dtype=np.float64)

        for grp in sorted(sched[group_col].unique().tolist()):
            sm = (sched[group_col] == grp).to_numpy()
            hm = (df[group_col] == grp).to_numpy()
            if pre_season_cutoff is not None:
                hm = hm & (df["season"] < pre_season_cutoff).to_numpy()
            feat_cols = _get_l2_cols(grp)
            lam_grp = _get_l2_lam(grp)
            g_s = sched.loc[sm, "box_gate_weight"].to_numpy(dtype=np.float64)
            g_cs_s = sched.loc[sm, "cs_gate_weight"].to_numpy(dtype=np.float64)
            g_abs_s = (
                sched.loc[sm, "l3_abs_gate_weight"].to_numpy(dtype=np.float64)
                if "l3_abs_gate_weight" in sched.columns
                else np.zeros(int(sm.sum()), dtype=np.float64)
            )
            y_hm = df.loc[hm, "y_home"].to_numpy(dtype=np.float64)
            off_core_hm = df.loc[hm, "core_cal_logit"].to_numpy(dtype=np.float64)

            if order == "l3_then_l2":
                if include_l3_absence and float(np.max(g_abs_s)) > 1e-6 and "l3_abs_gate_weight" in df.columns:
                    w_a, mu_a, sd_a = _fit_offset_logistic(
                        df.loc[hm, abs_cols].to_numpy(dtype=np.float64),
                        y_hm, off_core_hm,
                        df.loc[hm, "l3_abs_gate_weight"].to_numpy(dtype=np.float64),
                        l2_lambda=l3_abs_lambda,
                    )
                    s_delta_l3_abs[sm] = _predict_offset_logistic(
                        sched.loc[sm, abs_cols].to_numpy(dtype=np.float64), g_abs_s, w_a, mu_a, sd_a
                    )
                if include_coldstart and float(np.max(g_cs_s)) > 1e-6:
                    w_cs, mu_cs, sd_cs = _fit_offset_logistic(
                        df.loc[hm, cs_cols].to_numpy(dtype=np.float64),
                        y_hm, off_core_hm + delta_l3_abs_all[hm],
                        df.loc[hm, "cs_gate_weight"].to_numpy(dtype=np.float64),
                        l2_lambda=l3_cs_lambda,
                    )
                    s_delta_l3_cs[sm] = _predict_offset_logistic(
                        sched.loc[sm, cs_cols].to_numpy(dtype=np.float64), g_cs_s, w_cs, mu_cs, sd_cs
                    )
                s_delta_l3[sm] = s_delta_l3_abs[sm] + s_delta_l3_cs[sm]
                if variant != "none" and feat_cols and float(np.max(g_s)) > 1e-6:
                    w_lr, mu_lr, sd_lr = _fit_offset_logistic(
                        df.loc[hm, feat_cols].to_numpy(dtype=np.float64),
                        y_hm, off_core_hm + delta_l3_all[hm],
                        df.loc[hm, "box_gate_weight"].to_numpy(dtype=np.float64),
                        l2_lambda=lam_grp,
                    )
                    s_delta_l2[sm] = _predict_offset_logistic(
                        sched.loc[sm, feat_cols].to_numpy(dtype=np.float64), g_s, w_lr, mu_lr, sd_lr
                    )
            else:
                if variant != "none" and feat_cols and float(np.max(g_s)) > 1e-6:
                    w_lr, mu_lr, sd_lr = _fit_offset_logistic(
                        df.loc[hm, feat_cols].to_numpy(dtype=np.float64),
                        y_hm, off_core_hm,
                        df.loc[hm, "box_gate_weight"].to_numpy(dtype=np.float64),
                        l2_lambda=lam_grp,
                    )
                    s_delta_l2[sm] = _predict_offset_logistic(
                        sched.loc[sm, feat_cols].to_numpy(dtype=np.float64), g_s, w_lr, mu_lr, sd_lr
                    )
                if include_l3_absence and float(np.max(g_abs_s)) > 1e-6 and "l3_abs_gate_weight" in df.columns:
                    w_a, mu_a, sd_a = _fit_offset_logistic(
                        df.loc[hm, abs_cols].to_numpy(dtype=np.float64),
                        y_hm, off_core_hm + delta_l2_all[hm],
                        df.loc[hm, "l3_abs_gate_weight"].to_numpy(dtype=np.float64),
                        l2_lambda=l3_abs_lambda,
                    )
                    s_delta_l3_abs[sm] = _predict_offset_logistic(
                        sched.loc[sm, abs_cols].to_numpy(dtype=np.float64), g_abs_s, w_a, mu_a, sd_a
                    )
                if include_coldstart and float(np.max(g_cs_s)) > 1e-6:
                    w_cs, mu_cs, sd_cs = _fit_offset_logistic(
                        df.loc[hm, cs_cols].to_numpy(dtype=np.float64),
                        y_hm, off_core_hm + delta_l2_all[hm] + delta_l3_abs_all[hm],
                        df.loc[hm, "cs_gate_weight"].to_numpy(dtype=np.float64),
                        l2_lambda=l3_cs_lambda,
                    )
                    s_delta_l3_cs[sm] = _predict_offset_logistic(
                        sched.loc[sm, cs_cols].to_numpy(dtype=np.float64), g_cs_s, w_cs, mu_cs, sd_cs
                    )
                s_delta_l3[sm] = s_delta_l3_abs[sm] + s_delta_l3_cs[sm]

        s_logit = sched["core_cal_logit"].to_numpy(dtype=np.float64) + s_delta_l2 + s_delta_l3
        s_p_h = _sigmoid(s_logit)
        s_rd_rss = np.hypot(
            sched["core_home_rd"].to_numpy(dtype=np.float64),
            sched["core_away_rd"].to_numpy(dtype=np.float64),
        )
        s_exact = np.zeros((ns, 6), dtype=np.float64)
        s_hm15 = np.zeros(ns, dtype=np.float64)
        s_am15 = np.zeros(ns, dtype=np.float64)
        s_3s = np.zeros(ns, dtype=np.float64)
        s_4s = np.zeros(ns, dtype=np.float64)
        s_5s = np.zeros(ns, dtype=np.float64)
        s_p_out = np.zeros(ns, dtype=np.float64)

        for seg in sorted(sched["segment"].unique().tolist()):
            sm = (sched["segment"] == seg).to_numpy()
            prod_sm = final_set_models.get(seg, CoherentBo5SetModel())
            rs = prod_sm.predict_from_match_prob(
                s_p_h[sm],
                hca_match_logit=sched.loc[sm, "core_hca_logit"].to_numpy(dtype=np.float64),
                rd_rss=s_rd_rss[sm] if use_rd_set_model else None,
            )
            s_p_out[sm] = rs["p_home"]
            s_exact[sm] = rs["p_exact"]
            s_hm15[sm] = rs["p_home_m15"]
            s_am15[sm] = rs["p_away_m15"]
            s_3s[sm] = rs["p_3sets"]
            s_4s[sm] = rs["p_4sets"]
            s_5s[sm] = rs["p_5sets"]

        out_sched = pd.DataFrame(
            {
                "match_id": sched["match_id"].values,
                "delta_l2_logit": s_delta_l2,
                "delta_l3_logit": s_delta_l3,
                "delta_l3_cs_logit": s_delta_l3_cs,
                "delta_l3_abs_logit": s_delta_l3_abs,
                "p_home": s_p_out,
                "p_home_m15": s_hm15,
                "p_away_m15": s_am15,
                "p_3_0": s_exact[:, 0],
                "p_3_1": s_exact[:, 1],
                "p_3_2": s_exact[:, 2],
                "p_2_3": s_exact[:, 3],
                "p_1_3": s_exact[:, 4],
                "p_0_3": s_exact[:, 5],
                "p_3sets": s_3s,
                "p_4sets": s_4s,
                "p_5sets": s_5s,
            },
            index=sched.index,
        )

    diagnostics["final_set_models"] = {
        seg: m.to_dict() for seg, m in final_set_models.items()
    }
    return out_played, out_sched, diagnostics
