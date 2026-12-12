"""
Evaluation metrics, probabilistic coherence checks, 3-modal Gaussian mixture CRPS,
paired bootstrap 95% CI testing, and pseudo-market backtest utilities for Stage 2.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import erf
from sklearn.metrics import roc_auc_score

# Canonical ordered exact set score outcomes (strongest home win -> strongest away win)
EXACT_SCORE_LABELS: Tuple[str, ...] = ("3:0", "3:1", "3:2", "2:3", "1:3", "0:3")
EXACT_SCORE_TO_IDX: Dict[Tuple[int, int], int] = {
    (3, 0): 0,
    (3, 1): 1,
    (3, 2): 2,
    (2, 3): 3,
    (1, 3): 4,
    (0, 3): 5,
}
EPS = 1e-6
INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z * INV_SQRT2))


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return INV_SQRT2PI * np.exp(-0.5 * z * z)


def binary_log_loss_per_sample(y_true: np.ndarray, p_pred: np.ndarray) -> np.ndarray:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), EPS, 1.0 - EPS)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def binary_brier_per_sample(y_true: np.ndarray, p_pred: np.ndarray) -> np.ndarray:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(p_pred, dtype=np.float64)
    return (p - y) ** 2


def expected_calibration_error(
    y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10
) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def binary_metrics(y_true: np.ndarray, p_pred: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(p_pred, dtype=np.float64)
    valid = np.isfinite(y) & np.isfinite(p)
    y = y[valid]
    p = np.clip(p[valid], EPS, 1.0 - EPS)
    n = len(y)
    if n == 0:
        return {
            "n": 0,
            "acc": float("nan"),
            "log_loss": float("nan"),
            "brier": float("nan"),
            "auc": float("nan"),
            "ece": float("nan"),
        }
    ll = float(binary_log_loss_per_sample(y, p).mean())
    brier = float(binary_brier_per_sample(y, p).mean())
    acc = float(((p >= 0.5).astype(np.float64) == y).mean())
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    ece = expected_calibration_error(y, p, n_bins=10)
    return {
        "n": int(n),
        "acc": acc,
        "log_loss": ll,
        "brier": brier,
        "auc": auc,
        "ece": ece,
    }


def rps_per_sample(y_idx: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """
    Ranked Probability Score for K=6 ordered outcomes (3:0, 3:1, 3:2, 2:3, 1:3, 0:3).
    Lower is better; range [0, 1].
    """
    y = np.asarray(y_idx, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n, k = p.shape
    cdf_pred = np.cumsum(p, axis=1)[:, :-1]
    cdf_true = (np.arange(k - 1)[None, :] >= y[:, None]).astype(np.float64)
    return np.mean((cdf_pred - cdf_true) ** 2, axis=1)


def multiclass_log_loss_per_sample(y_idx: np.ndarray, probs: np.ndarray) -> np.ndarray:
    y = np.asarray(y_idx, dtype=np.int64)
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return -np.log(p[np.arange(len(y)), y])


def exact_score_metrics(y_idx: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y_idx, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    valid = (y >= 0) & (y < 6) & np.all(np.isfinite(p), axis=1)
    y = y[valid]
    p = p[valid]
    if len(y) == 0:
        return {
            "n": 0,
            "rps": float("nan"),
            "multiclass_ll": float("nan"),
            "exact_acc": float("nan"),
        }
    return {
        "n": int(len(y)),
        "rps": float(rps_per_sample(y, p).mean()),
        "multiclass_ll": float(multiclass_log_loss_per_sample(y, p).mean()),
        "exact_acc": float((np.argmax(p, axis=1) == y).mean()),
    }


def _crps_A(mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Helper A(mu, var) = mu*(2*Phi(mu/sigma)-1) + 2*sigma*phi(mu/sigma) (Grimit et al. 2006)."""
    sigma = np.sqrt(np.maximum(var, 1e-12))
    z = mu / sigma
    return mu * (2.0 * _norm_cdf(z) - 1.0) + 2.0 * sigma * _norm_pdf(z)


def gaussian_mixture_crps_per_sample(
    y_true: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    """
    Exact closed-form CRPS for an M-component Gaussian mixture per sample.
    Parameters have shape: y_true (N,), weights/means/stds (N, M).
    """
    y = np.asarray(y_true, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    mu = np.asarray(means, dtype=np.float64)
    var = np.maximum(np.asarray(stds, dtype=np.float64), 1e-3) ** 2
    m = w.shape[1]

    term1 = np.zeros(len(y), dtype=np.float64)
    for i in range(m):
        term1 += w[:, i] * _crps_A(y - mu[:, i], var[:, i])

    term2 = np.zeros(len(y), dtype=np.float64)
    for i in range(m):
        for j in range(m):
            term2 += w[:, i] * w[:, j] * _crps_A(mu[:, i] - mu[:, j], var[:, i] + var[:, j])

    return term1 - 0.5 * term2


def gaussian_mixture_cdf(
    x: np.ndarray, weights: np.ndarray, means: np.ndarray, stds: np.ndarray
) -> np.ndarray:
    """Evaluate mixture CDF P(Y <= x) for scalar or vector x (shape (N,))."""
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim == 0:
        x_arr = np.full(weights.shape[0], float(x_arr), dtype=np.float64)
    z = (x_arr[:, None] - means) / np.maximum(stds, 1e-3)
    return np.sum(weights * _norm_cdf(z), axis=1)


def gaussian_mixture_quantile(
    q: float, weights: np.ndarray, means: np.ndarray, stds: np.ndarray, n_iter: int = 32
) -> np.ndarray:
    """Vectorized bisection quantile for M-component Gaussian mixture."""
    lo = np.min(means - 5.0 * stds, axis=1)
    hi = np.max(means + 5.0 * stds, axis=1)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        cdf = gaussian_mixture_cdf(mid, weights, means, stds)
        lo = np.where(cdf < q, mid, lo)
        hi = np.where(cdf < q, hi, mid)
    return 0.5 * (lo + hi)


def total_points_metrics(
    y_true: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    ou_lines: Sequence[float] = (145.5, 165.5, 175.5, 180.5, 185.5),
) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.float64)
    valid = (
        np.isfinite(y)
        & np.all(np.isfinite(weights), axis=1)
        & np.all(np.isfinite(means), axis=1)
        & np.all(np.isfinite(stds), axis=1)
    )
    y = y[valid]
    w = weights[valid]
    mu = means[valid]
    sd = stds[valid]
    if len(y) == 0:
        return {"n": 0, "crps": float("nan"), "mae": float("nan"), "rmse": float("nan")}

    crps = gaussian_mixture_crps_per_sample(y, w, mu, sd)
    pred_mean = np.sum(w * mu, axis=1)
    pred_med = gaussian_mixture_quantile(0.5, w, mu, sd)
    mae = float(np.mean(np.abs(y - pred_mean)))
    mae_med = float(np.mean(np.abs(y - pred_med)))
    rmse = float(np.sqrt(np.mean((y - pred_mean) ** 2)))

    ou_ll: Dict[str, float] = {}
    for line in ou_lines:
        p_over = 1.0 - gaussian_mixture_cdf(np.full(len(y), line), w, mu, sd)
        y_over = (y > line).astype(np.float64)
        ou_ll[f"ou_{line:.1f}_ll"] = float(binary_log_loss_per_sample(y_over, p_over).mean())

    return {
        "n": int(len(y)),
        "crps": float(np.mean(crps)),
        "mae": mae,
        "mae_median": mae_med,
        "rmse": rmse,
        "ou_log_loss": ou_ll,
    }


def paired_bootstrap_ci(
    loss_candidate: np.ndarray,
    loss_baseline: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Paired bootstrap 95% CI on `delta = mean(loss_candidate - loss_baseline)`.
    Negative delta means candidate improves (lower loss) over baseline.
    """
    c = np.asarray(loss_candidate, dtype=np.float64)
    b = np.asarray(loss_baseline, dtype=np.float64)
    valid = np.isfinite(c) & np.isfinite(b)
    diff = c[valid] - b[valid]
    n = len(diff)
    if n == 0:
        return {
            "n": 0,
            "delta": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "significant_better": False,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    delta = float(diff.mean())
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided bootstrap p-value around 0
    p_pos = float(np.mean(boot_means >= 0.0))
    p_neg = float(np.mean(boot_means <= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "n": int(n),
        "delta": delta,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_val,
        "significant_better": bool(ci_high < 0.0),
    }


def calibration_bins_table(
    y_true: np.ndarray, p_pred: np.ndarray
) -> List[Dict[str, Any]]:
    """Evaluate reliability across probability / implied fair-odds buckets."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(p_pred, dtype=np.float64)
    valid = np.isfinite(y) & np.isfinite(p)
    y, p = y[valid], p[valid]
    # Use favorite probability side so every match maps to [0.5, 1.0]
    fav_p = np.where(p >= 0.5, p, 1.0 - p)
    fav_won = np.where(p >= 0.5, y, 1.0 - y)
    buckets = [
        ("Toss-up (50-56% | Fair 1.79-2.00)", 0.50, 0.56),
        ("Slight Fav (56-65% | Fair 1.54-1.79)", 0.56, 0.65),
        ("Clear Fav (65-75% | Fair 1.33-1.54)", 0.65, 0.75),
        ("Strong Fav (75-85% | Fair 1.18-1.33)", 0.75, 0.85),
        ("Heavy Fav (85-100% | Fair 1.00-1.18)", 0.85, 1.0001),
    ]
    rows: List[Dict[str, Any]] = []
    for label, lo, hi in buckets:
        m = (fav_p >= lo) & (fav_p < hi)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        mean_p = float(fav_p[m].mean())
        emp_win = float(fav_won[m].mean())
        rows.append(
            {
                "bucket": label,
                "n": cnt,
                "pred_prob": round(mean_p, 4),
                "empirical_win_rate": round(emp_win, 4),
                "calibration_gap": round(emp_win - mean_p, 4),
                "mean_fair_odds": round(1.0 / mean_p, 3),
            }
        )
    return rows


def pseudo_market_backtest(
    y_true: np.ndarray,
    p_model: np.ndarray,
    p_baseline: np.ndarray,
    edge_threshold: float = 0.03,
    vig: float = 0.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Pseudo-market simulation: compares candidate model against fair (or vigged)
    odds implied by the Core baseline (`odds = (1 - vig) / p_baseline`).
    Places 1u flat bet on the side with EV > edge_threshold.
    """
    y = np.asarray(y_true, dtype=np.float64)
    pm = np.clip(np.asarray(p_model, dtype=np.float64), EPS, 1.0 - EPS)
    pb = np.clip(np.asarray(p_baseline, dtype=np.float64), EPS, 1.0 - EPS)
    valid = np.isfinite(y) & np.isfinite(pm) & np.isfinite(pb)
    y, pm, pb = y[valid], pm[valid], pb[valid]

    odds_h = (1.0 - vig) / pb
    odds_a = (1.0 - vig) / (1.0 - pb)
    ev_h = pm * odds_h - 1.0
    ev_a = (1.0 - pm) * odds_a - 1.0

    bet_h = (ev_h > edge_threshold) & (ev_h >= ev_a)
    bet_a = (ev_a > edge_threshold) & (ev_a > ev_h)
    bet_mask = bet_h | bet_a
    n_bets = int(bet_mask.sum())
    if n_bets == 0:
        return {"n_bets": 0, "roi_pct": 0.0, "hit_rate": float("nan"), "ci_low_pct": 0.0, "ci_high_pct": 0.0}

    pnl = np.where(
        bet_h[bet_mask],
        np.where(y[bet_mask] == 1.0, odds_h[bet_mask] - 1.0, -1.0),
        np.where(y[bet_mask] == 0.0, odds_a[bet_mask] - 1.0, -1.0),
    )
    wins = pnl > 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_bets, size=(2000, n_bets))
    boot_roi = pnl[idx].mean(axis=1) * 100.0
    ci_lo, ci_hi = np.percentile(boot_roi, [2.5, 97.5])
    return {
        "n_bets": n_bets,
        "bet_rate_pct": round(100.0 * n_bets / len(y), 2),
        "hit_rate": round(float(wins.mean()), 4),
        "total_profit_u": round(float(pnl.sum()), 2),
        "roi_pct": round(float(pnl.mean() * 100.0), 2),
        "ci_low_pct": round(float(ci_lo), 2),
        "ci_high_pct": round(float(ci_hi), 2),
        "vig": vig,
        "edge_threshold": edge_threshold,
    }


def check_probabilistic_coherence(
    p_exact: np.ndarray,
    p_home: np.ndarray,
    p_home_m15: np.ndarray,
    p_away_m15: np.ndarray,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """Assert strict probabilistic coherence across 1/2, ±1.5, and 3:0..0:3 markets."""
    p_ex = np.asarray(p_exact, dtype=np.float64)
    p_h = np.asarray(p_home, dtype=np.float64)
    p_hm15 = np.asarray(p_home_m15, dtype=np.float64)
    p_am15 = np.asarray(p_away_m15, dtype=np.float64)

    all_finite = bool(
        np.all(np.isfinite(p_ex))
        and np.all(np.isfinite(p_h))
        and np.all(np.isfinite(p_hm15))
        and np.all(np.isfinite(p_am15))
    )
    in_bounds = bool(
        np.all((p_ex >= 0.0) & (p_ex <= 1.0))
        and np.all((p_h > 0.0) & (p_h < 1.0))
        and np.all((p_hm15 >= 0.0) & (p_hm15 <= 1.0))
        and np.all((p_am15 >= 0.0) & (p_am15 <= 1.0))
    )
    max_sum_err = float(np.max(np.abs(p_ex.sum(axis=1) - 1.0))) if len(p_ex) else 0.0
    max_ml_err = float(np.max(np.abs(p_ex[:, :3].sum(axis=1) - p_h))) if len(p_ex) else 0.0
    max_hm15_err = float(np.max(np.abs(p_ex[:, :2].sum(axis=1) - p_hm15))) if len(p_ex) else 0.0
    max_am15_err = float(np.max(np.abs(p_ex[:, 4:].sum(axis=1) - p_am15))) if len(p_ex) else 0.0

    passed = (
        all_finite
        and in_bounds
        and max_sum_err <= tol
        and max_ml_err <= tol
        and max_hm15_err <= tol
        and max_am15_err <= tol
    )
    return {
        "passed": passed,
        "all_finite": all_finite,
        "in_bounds": in_bounds,
        "max_sum_err": max_sum_err,
        "max_ml_err": max_ml_err,
        "max_hm15_err": max_hm15_err,
        "max_am15_err": max_am15_err,
    }


def evaluate_full_markets(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute complete 1C metrics on a prediction DataFrame containing:
      y_home, p_home, y_home_m15, p_home_m15, y_away_m15, p_away_m15,
      y_exact_idx, p_3_0..p_0_3, and optionally total_points_true + tp_w*/tp_mu*/tp_sd*.
    """
    out: Dict[str, Any] = {}
    out["moneyline"] = binary_metrics(df["y_home"].to_numpy(), df["p_home"].to_numpy())
    out["handicap_home_m15"] = binary_metrics(
        df["y_home_m15"].to_numpy(), df["p_home_m15"].to_numpy()
    )
    out["handicap_away_m15"] = binary_metrics(
        df["y_away_m15"].to_numpy(), df["p_away_m15"].to_numpy()
    )
    exact_cols = ["p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3"]
    if all(c in df.columns for c in exact_cols):
        p_ex = df[exact_cols].to_numpy(dtype=np.float64)
        out["exact_score"] = exact_score_metrics(df["y_exact_idx"].to_numpy(), p_ex)
        out["coherence"] = check_probabilistic_coherence(
            p_ex,
            df["p_home"].to_numpy(),
            df["p_home_m15"].to_numpy(),
            df["p_away_m15"].to_numpy(),
        )
    tp_cols = [
        "tp_w3", "tp_w4", "tp_w5",
        "tp_mu3", "tp_mu4", "tp_mu5",
        "tp_sd3", "tp_sd4", "tp_sd5",
    ]
    if "total_points_true" in df.columns and all(c in df.columns for c in tp_cols):
        mask_valid = df["set_scores_valid"].fillna(False).to_numpy(dtype=bool)
        sub = df.loc[mask_valid]
        out["total_points_valid_sets"] = total_points_metrics(
            sub["total_points_true"].to_numpy(),
            sub[["tp_w3", "tp_w4", "tp_w5"]].to_numpy(),
            sub[["tp_mu3", "tp_mu4", "tp_mu5"]].to_numpy(),
            sub[["tp_sd3", "tp_sd4", "tp_sd5"]].to_numpy(),
        )
    return out
