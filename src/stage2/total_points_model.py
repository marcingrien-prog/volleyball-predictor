"""
3-Modal Conditional Total Points (O/U) Distribution Model for Best-of-5 Volleyball.

Models total small points `Y = home_points_est + away_points_est` as a 3-component
Gaussian mixture conditioned on match length `k in {3, 4, 5}` sets:

    P(Y <= y) = sum_{k=3..5} w_k * Phi((y - mu_k(x)) / sigma_k(gender))

Stage 3 upgrades (Phase 0 & Phase 2 hooks):
  - Exponential season recency weighting (`season_decay`, default 0.88) in Ridge fit
    and weighted residual std estimation (eliminates pre-COVID overdispersion bias).
  - Full serialization (`to_dict()` / `from_dict()`) of Ridge coefficients, intercepts,
    and stds for 23 ms stateless live inference and accurate `tp_mu` recalculation after
    pre-match star-absence shocks.
  - Optional parsimonious extra feature modes (`rd_z`, gated boxscore pace/sideout).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.stage2.metrics import (
    gaussian_mixture_cdf,
    gaussian_mixture_quantile,
)

# Default volleyball point priors per (gender, total_sets) before sufficient history
DEFAULT_MU: Dict[Tuple[str, int], float] = {
    ("M", 3): 136.0,
    ("M", 4): 184.0,
    ("M", 5): 212.5,
    ("W", 3): 133.3,
    ("W", 4): 181.0,
    ("W", 5): 209.3,
}
DEFAULT_SD: Dict[Tuple[str, int], float] = {
    ("M", 3): 8.2,
    ("M", 4): 8.8,
    ("M", 5): 10.0,
    ("W", 3): 8.1,
    ("W", 4): 8.8,
    ("W", 5): 9.5,
}
STANDARD_OU_LINES: Tuple[float, ...] = (135.5, 145.5, 165.5, 175.5, 180.5, 185.5, 195.5)


def build_tp_design_matrix(
    df: pd.DataFrame,
    p_home: np.ndarray,
    avg_pps: Optional[np.ndarray] = None,
    extra_mode: str = "none",
) -> np.ndarray:
    """Build strictly pre-match features predicting conditional points within 3/4/5 sets."""
    p_clip = np.clip(np.asarray(p_home, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    abs_logit = np.abs(np.log(p_clip / (1.0 - p_clip)))
    abs_logit_cap = np.minimum(abs_logit, 3.0)
    is_men = (df["gender"].astype(str) == "M").to_numpy(dtype=np.float64)
    is_pl = (df["country"].astype(str) == "PL").to_numpy(dtype=np.float64)
    tier = df["division_tier"].to_numpy(dtype=np.float64)
    is_tier2 = (tier == 2).astype(np.float64)
    is_tier3 = (tier == 3).astype(np.float64)
    is_post_covid = (
        df["is_post_covid"].to_numpy(dtype=np.float64)
        if "is_post_covid" in df.columns
        else np.zeros(len(df), dtype=np.float64)
    )

    if avg_pps is None:
        pps_centered = np.zeros(len(df), dtype=np.float64)
    else:
        baseline = np.where(is_men > 0.5, 45.2, 44.3)
        pps_arr = np.asarray(avg_pps, dtype=np.float64)
        pps_centered = np.where(np.isfinite(pps_arr), np.clip(pps_arr - baseline, -4.0, 4.0), 0.0)

    cols = [
        is_men,
        is_pl,
        is_tier2,
        is_tier3,
        is_post_covid,
        abs_logit_cap,
        abs_logit_cap ** 2,
        is_men * abs_logit_cap,
        pps_centered,
    ]

    if extra_mode in ("rd_only", "rd_and_box"):
        if "core_home_rd" in df.columns and "core_away_rd" in df.columns:
            rd_rss = np.hypot(
                pd.to_numeric(df["core_home_rd"], errors="coerce").fillna(89.4).to_numpy(dtype=np.float64),
                pd.to_numeric(df["core_away_rd"], errors="coerce").fillna(89.4).to_numpy(dtype=np.float64),
            )
            rd_z = np.clip((rd_rss - 95.0) / 30.0, -2.5, 3.5)
        else:
            rd_z = np.zeros(len(df), dtype=np.float64)
        cols.append(rd_z)

    if extra_mode == "rd_and_box":
        gate = (
            pd.to_numeric(df["box_gate_weight"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if "box_gate_weight" in df.columns
            else np.zeros(len(df), dtype=np.float64)
        )
        for cname in ("sum_z_sideout_rate", "sum_z_attack_eff_pct", "sum_z_rec_err_rate"):
            if cname in df.columns:
                vals = pd.to_numeric(df[cname], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                cols.append(gate * np.clip(vals, -5.0, 5.0))
            else:
                cols.append(np.zeros(len(df), dtype=np.float64))

    return np.column_stack(cols)


# Backward-compatible private alias
_build_tp_design_matrix = build_tp_design_matrix


@dataclass
class ThreeModalTotalPointsModel:
    """3-modal Gaussian mixture model for volleyball total small points."""

    ridge_alpha: float = 25.0
    include_proxy: bool = False
    season_decay: float = 0.88
    extra_mode: str = "none"
    models: Dict[int, Optional[Ridge]] = field(default_factory=lambda: {3: None, 4: None, 5: None})
    stds: Dict[Tuple[str, int], float] = field(default_factory=lambda: dict(DEFAULT_SD))
    proxy_offsets: Dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        reg_dict: Dict[str, Any] = {}
        for k in (3, 4, 5):
            reg = self.models.get(k)
            if reg is not None:
                reg_dict[str(k)] = {
                    "coef": [round(float(c), 8) for c in reg.coef_.tolist()],
                    "intercept": round(float(reg.intercept_), 8),
                }
            else:
                reg_dict[str(k)] = None
        return {
            "ridge_alpha": float(self.ridge_alpha),
            "include_proxy": bool(self.include_proxy),
            "season_decay": float(self.season_decay),
            "extra_mode": str(self.extra_mode),
            "models": reg_dict,
            "stds": {f"{g}_{k}": round(float(v), 6) for (g, k), v in self.stds.items()},
            "proxy_offsets": {str(k): round(float(v), 6) for k, v in self.proxy_offsets.items()},
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ThreeModalTotalPointsModel":
        mdl = cls(
            ridge_alpha=float(d.get("ridge_alpha", 25.0)),
            include_proxy=bool(d.get("include_proxy", False)),
            season_decay=float(d.get("season_decay", 0.88)),
            extra_mode=str(d.get("extra_mode", "none")),
        )
        reg_raw = d.get("models", {}) or {}
        for k in (3, 4, 5):
            entry = reg_raw.get(str(k))
            if entry is not None and "coef" in entry:
                reg = Ridge(alpha=mdl.ridge_alpha)
                reg.coef_ = np.asarray(entry["coef"], dtype=np.float64)
                reg.intercept_ = float(entry["intercept"])
                mdl.models[k] = reg
            else:
                mdl.models[k] = None
        stds_raw = d.get("stds", {}) or {}
        for g in ("M", "W"):
            for k in (3, 4, 5):
                key = f"{g}_{k}"
                if key in stds_raw:
                    mdl.stds[(g, k)] = float(stds_raw[key])
        return mdl

    def fit(
        self,
        df: pd.DataFrame,
        p_home: np.ndarray,
        avg_pps: Optional[np.ndarray] = None,
    ) -> "ThreeModalTotalPointsModel":
        """Fit conditional mean & std models strictly on historical data `< season S`."""
        if self.include_proxy:
            pts_ok = df["points_source"].isin(["set_scores", "serve_total_proxy"])
        else:
            pts_ok = df["set_scores_valid"].fillna(False).astype(bool)

        y_pts = pd.to_numeric(df["total_points_true"], errors="coerce").to_numpy(dtype=np.float64)
        tot_sets = pd.to_numeric(df["total_sets"], errors="coerce").to_numpy(dtype=np.float64)
        genders = df["gender"].astype(str).to_numpy()
        X_all = build_tp_design_matrix(df, p_home, avg_pps=avg_pps, extra_mode=self.extra_mode)
        is_proxy_col = (
            (df["points_source"].astype(str) == "serve_total_proxy").to_numpy(dtype=np.float64)
            if (self.include_proxy and "points_source" in df.columns)
            else None
        )
        n_base_cols = X_all.shape[1]

        base_mask = pts_ok.to_numpy(dtype=bool) & np.isfinite(y_pts) & (y_pts >= 75.0) & (y_pts <= 280.0)

        # Causal exponential recency weighting across prior seasons
        if self.season_decay < 1.0 - 1e-9 and "season_start_year" in df.columns and np.any(base_mask):
            yrs = pd.to_numeric(df["season_start_year"], errors="coerce").fillna(2000).to_numpy(dtype=np.float64)
            max_yr = float(np.max(yrs[base_mask]))
            sw_all = np.power(self.season_decay, np.maximum(0.0, max_yr - yrs))
        else:
            sw_all = np.ones(len(df), dtype=np.float64)

        for k in (3, 4, 5):
            mk = base_mask & (tot_sets == k)
            n_k = int(mk.sum())
            if n_k < 60:
                self.models[k] = None
                continue
            Xk = X_all[mk]
            yk = y_pts[mk]
            wk = sw_all[mk]
            wk_norm = wk / max(float(np.mean(wk)), 1e-12)
            if is_proxy_col is not None and np.any(is_proxy_col[mk] > 0.5):
                # Absorb serve_total_proxy offset during fit while keeping exact 9 inference features (is_proxy=0)
                Xk_fit = np.column_stack([Xk, is_proxy_col[mk]])
                reg_fit = Ridge(alpha=self.ridge_alpha)
                reg_fit.fit(Xk_fit, yk, sample_weight=wk_norm)
                resid = yk - reg_fit.predict(Xk_fit)
                self.proxy_offsets[k] = float(reg_fit.coef_[-1])
                reg = Ridge(alpha=self.ridge_alpha)
                reg.coef_ = np.asarray(reg_fit.coef_[:n_base_cols], dtype=np.float64)
                reg.intercept_ = float(reg_fit.intercept_)
                self.models[k] = reg
            else:
                reg = Ridge(alpha=self.ridge_alpha)
                reg.fit(Xk, yk, sample_weight=wk_norm)
                self.models[k] = reg
                resid = yk - reg.predict(Xk)
            # Weighted degrees-of-freedom adjusted std per gender
            for g in ("M", "W"):
                mg = genders[mk] == g
                ng = int(mg.sum())
                if ng >= 30:
                    wg = wk[mg]
                    w_sum = float(np.sum(wg))
                    w_sq_sum = float(np.sum(wg * wg))
                    n_eff = (w_sum * w_sum) / max(w_sq_sum, 1e-12)
                    dof_scale = max(n_eff / max(n_eff - Xk.shape[1] - 1.0, 1.0), 1.0)
                    var_w = float(np.sum(wg * (resid[mg] ** 2)) / max(w_sum, 1e-12)) * dof_scale
                    sd = float(np.sqrt(max(var_w, 1e-6)))
                    self.stds[(g, k)] = float(np.clip(sd, 5.0, 15.0))
                else:
                    self.stds[(g, k)] = DEFAULT_SD[(g, k)]
        return self

    def predict_mu_sd(
        self,
        df: pd.DataFrame,
        p_home: np.ndarray,
        avg_pps: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(means, stds)` each of shape `(N, 3)` for `k in {3, 4, 5}`."""
        n = len(df)
        X = build_tp_design_matrix(df, p_home, avg_pps=avg_pps, extra_mode=self.extra_mode)
        genders = df["gender"].astype(str).to_numpy()

        means = np.zeros((n, 3), dtype=np.float64)
        stds = np.zeros((n, 3), dtype=np.float64)
        for idx, k in enumerate((3, 4, 5)):
            reg = self.models.get(k)
            if reg is not None:
                mu_k = reg.predict(X)
            else:
                mu_k = np.where(genders == "M", DEFAULT_MU[("M", k)], DEFAULT_MU[("W", k)])
            lo_b = {3: 105.0, 4: 155.0, 5: 185.0}[k]
            hi_b = {3: 160.0, 4: 210.0, 5: 240.0}[k]
            means[:, idx] = np.clip(mu_k, lo_b, hi_b)
            stds[:, idx] = np.where(
                genders == "M", self.stds[("M", k)], self.stds[("W", k)]
            )
        # Enforce strict physical ordering mu3 < mu4 < mu5
        means[:, 1] = np.maximum(means[:, 1], means[:, 0] + 20.0)
        means[:, 2] = np.maximum(means[:, 2], means[:, 1] + 10.0)
        return means, stds

    def predict_params(
        self,
        df: pd.DataFrame,
        p_home: np.ndarray,
        p_3sets: np.ndarray,
        p_4sets: np.ndarray,
        p_5sets: np.ndarray,
        avg_pps: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Predict 3-modal Gaussian mixture parameters, mean, median, quantiles, and O/U probs."""
        n = len(df)
        means, stds = self.predict_mu_sd(df, p_home, avg_pps=avg_pps)

        w = np.column_stack([p_3sets, p_4sets, p_5sets]).astype(np.float64)
        w = np.clip(w, 1e-6, 1.0)
        w = w / w.sum(axis=1, keepdims=True)

        pred_mean = np.sum(w * means, axis=1)
        pred_med = gaussian_mixture_quantile(0.50, w, means, stds)
        pred_q25 = gaussian_mixture_quantile(0.25, w, means, stds)
        pred_q75 = gaussian_mixture_quantile(0.75, w, means, stds)

        out: Dict[str, np.ndarray] = {
            "tp_w3": w[:, 0],
            "tp_w4": w[:, 1],
            "tp_w5": w[:, 2],
            "tp_mu3": means[:, 0],
            "tp_mu4": means[:, 1],
            "tp_mu5": means[:, 2],
            "tp_sd3": stds[:, 0],
            "tp_sd4": stds[:, 1],
            "tp_sd5": stds[:, 2],
            "tp_mean": pred_mean,
            "tp_median": pred_med,
            "tp_q25": pred_q25,
            "tp_q75": pred_q75,
        }
        for line in STANDARD_OU_LINES:
            p_over = 1.0 - gaussian_mixture_cdf(np.full(n, line), w, means, stds)
            out[f"p_over_{line:.1f}".replace(".", "_")] = np.clip(p_over, 1e-6, 1.0 - 1e-6)
        return out


def run_expanding_season_total_points(
    df: pd.DataFrame,
    p_home_col: str,
    p3_col: str,
    p4_col: str,
    p5_col: str,
    avg_pps_col: Optional[str] = None,
    include_proxy: bool = False,
    season_decay: float = 0.88,
    extra_mode: str = "none",
    scheduled_df: Optional[pd.DataFrame] = None,
    pre_season_cutoff: Optional[str] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], ThreeModalTotalPointsModel]:
    """
    Strictly causal expanding-season walk-forward for 3-modal Total Points.
    Before each season S, fits conditional mean/std models ONLY on seasons `< S`,
    then predicts all matches in season S.

    If `pre_season_cutoff` is provided (e.g. "2026-27"), `final_model` is fitted
    strictly on seasons `< pre_season_cutoff` so live re-runs during that season
    are 100% invariant and bit-exact with pre-season calibration.
    """
    seasons_sorted = sorted(df["season"].unique().tolist())
    pred_chunks: List[pd.DataFrame] = []

    for season in seasons_sorted:
        cur_mask = df["season"] == season
        hist_mask = df["season"] < season
        cur_df = df.loc[cur_mask]
        hist_df = df.loc[hist_mask]

        model = ThreeModalTotalPointsModel(
            include_proxy=include_proxy,
            season_decay=season_decay,
            extra_mode=extra_mode,
        )
        if len(hist_df) >= 200:
            model.fit(
                hist_df,
                hist_df[p_home_col].to_numpy(dtype=np.float64),
                avg_pps=hist_df[avg_pps_col].to_numpy(dtype=np.float64)
                if avg_pps_col and avg_pps_col in hist_df.columns
                else None,
            )

        preds = model.predict_params(
            cur_df,
            cur_df[p_home_col].to_numpy(dtype=np.float64),
            cur_df[p3_col].to_numpy(dtype=np.float64),
            cur_df[p4_col].to_numpy(dtype=np.float64),
            cur_df[p5_col].to_numpy(dtype=np.float64),
            avg_pps=cur_df[avg_pps_col].to_numpy(dtype=np.float64)
            if avg_pps_col and avg_pps_col in cur_df.columns
            else None,
        )
        chunk = pd.DataFrame(preds, index=cur_df.index)
        pred_chunks.append(chunk)

    all_preds = pd.concat(pred_chunks).loc[df.index]

    # Fit final production model strictly on prior seasons (< pre_season_cutoff if provided)
    final_df = df.loc[df["season"] < pre_season_cutoff] if pre_season_cutoff else df
    final_model = ThreeModalTotalPointsModel(
        include_proxy=include_proxy,
        season_decay=season_decay,
        extra_mode=extra_mode,
    )
    final_model.fit(
        final_df,
        final_df[p_home_col].to_numpy(dtype=np.float64),
        avg_pps=final_df[avg_pps_col].to_numpy(dtype=np.float64)
        if avg_pps_col and avg_pps_col in final_df.columns
        else None,
    )

    sched_preds: Optional[pd.DataFrame] = None
    if scheduled_df is not None and len(scheduled_df) > 0:
        sp = final_model.predict_params(
            scheduled_df,
            scheduled_df[p_home_col].to_numpy(dtype=np.float64),
            scheduled_df[p3_col].to_numpy(dtype=np.float64),
            scheduled_df[p4_col].to_numpy(dtype=np.float64),
            scheduled_df[p5_col].to_numpy(dtype=np.float64),
            avg_pps=scheduled_df[avg_pps_col].to_numpy(dtype=np.float64)
            if avg_pps_col and avg_pps_col in scheduled_df.columns
            else None,
        )
        sched_preds = pd.DataFrame(sp, index=scheduled_df.index)

    return all_preds, sched_preds, final_model
