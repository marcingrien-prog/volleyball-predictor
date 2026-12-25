"""
Coherent Generative Best-of-5 Volleyball Set-Score Distribution Model.

Models exact set outcomes {3:0, 3:1, 3:2, 2:3, 1:3, 0:3} using a 15-point Gauss-Hermite
random-effects Best-of-5 model with:
  1. Match-day shared form variance (sigma_u >= 0) + optional Bayesian epistemic rating
     uncertainty term `c_rd >= 0`:
         sigma_eff(x) = sqrt(sigma_u^2 + c_rd * max(0, (rd_rss / 100)^2 - 0.80))
     capturing empirical 3:0/0:3 overdispersion both generally and under high rating RD.
  2. 5th-set (tie-break to 15) attenuation (tau_5 in [0, 1]) and reduced 5th-set HCA
     (hca_5_mult in [0, 1]), directly encoding the domain finding that tie-breaks
     approach a coin flip with near-zero HCA.
  3. Exact monotonic inversion (smooth 6-iter damped Newton-Raphson in fit() for noise-free
     L-BFGS-B gradients + exact bisection polish in prediction) so that given any calibrated
     match win probability `p_home`, the derived 6-class distribution satisfies:
       P(3:0) + P(3:1) + P(3:2) == p_home   (to < 1e-10)
       P(Home -1.5) == P(3:0) + P(3:1)
       P(Away -1.5) == P(0:3) + P(1:3)
       sum(P(3:0..0:3)) == 1.0
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from scipy.optimize import minimize

# 15-point Gauss-Hermite quadrature for N(0, 1) expectations (accurate even for sigma_u ~ 1.0)
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(15)
_NORM_NODES = (_GH_X * math.sqrt(2.0)).astype(np.float64)  # shape (15,)
_NORM_WEIGHTS = (_GH_W / math.sqrt(math.pi)).astype(np.float64)  # shape (15,)
_RD_REF_SQ = 0.80  # (rd_rss / 100)^2 reference baseline (~89.4 combined RD)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


@dataclass
class CoherentBo5SetModel:
    """
    Generative random-effects Best-of-5 set distribution model.

    Parameters
    ----------
    sigma_u : float
        Baseline match-day shared form std dev in set-logit space (>= 0).
    tau_5 : float
        Attenuation factor for non-HCA team strength difference in 5th set (to 15).
    hca_5_mult : float
        Multiplier for HCA in 5th set (0.0 means HCA vanishes in tie-breaks).
    set4_bias : float
        Optional tiny log-odds adjustment between 4-set and 3-set sweeps (default 0.0).
    c_rd : float
        Bayesian epistemic uncertainty variance coefficient (>= 0) scaling excess
        `(rd_rss / 100)^2 - 0.80` into `sigma_eff(x)^2`.
    """

    sigma_u: float = 0.65
    tau_5: float = 0.72
    hca_5_mult: float = 0.10
    set4_bias: float = 0.0
    c_rd: float = 0.0
    sweep_bias: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        out = {
            "sigma_u": round(float(self.sigma_u), 6),
            "tau_5": round(float(self.tau_5), 6),
            "hca_5_mult": round(float(self.hca_5_mult), 6),
            "set4_bias": round(float(self.set4_bias), 6),
            "c_rd": round(float(self.c_rd), 6),
        }
        if abs(self.sweep_bias) > 1e-9:
            out["sweep_bias"] = round(float(self.sweep_bias), 6)
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CoherentBo5SetModel":
        return cls(
            sigma_u=float(d.get("sigma_u", 0.65)),
            tau_5=float(d.get("tau_5", 0.72)),
            hca_5_mult=float(d.get("hca_5_mult", 0.10)),
            set4_bias=float(d.get("set4_bias", 0.0)),
            c_rd=float(d.get("c_rd", 0.0)),
            sweep_bias=float(d.get("sweep_bias", 0.0)),
        )

    def _effective_sigma(self, n: int, rd_rss: Optional[np.ndarray]) -> np.ndarray:
        base_var = self.sigma_u * self.sigma_u
        if rd_rss is None or self.c_rd <= 1e-12:
            return np.full(n, self.sigma_u, dtype=np.float64)
        rd_arr = np.asarray(rd_rss, dtype=np.float64)
        rd_sq = np.where(np.isfinite(rd_arr), (rd_arr / 100.0) ** 2, _RD_REF_SQ)
        excess = np.maximum(0.0, rd_sq - _RD_REF_SQ)
        return np.sqrt(np.maximum(base_var + self.c_rd * excess, 0.0))

    def probs_from_set_logit(
        self,
        eta: np.ndarray,
        hca_set_logit: Optional[np.ndarray] = None,
        rd_rss: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute exact 6-class probabilities (N, 6) for (3:0, 3:1, 3:2, 2:3, 1:3, 0:3)
        given normal-set logit `eta`, optional HCA component `hca_set_logit`,
        and optional combined rating RD `rd_rss = sqrt(rd_h^2 + rd_a^2)`.
        """
        eta_arr = np.asarray(eta, dtype=np.float64)
        n = len(eta_arr)
        if hca_set_logit is None:
            hca_arr = np.zeros(n, dtype=np.float64)
        else:
            hca_arr = np.asarray(hca_set_logit, dtype=np.float64)

        sig = self._effective_sigma(n, rd_rss)
        u = sig[:, None] * _NORM_NODES[None, :]
        q = _sigmoid(eta_arr[:, None] + u)
        omq = 1.0 - q

        # 5th set: attenuate team strength diff and HCA
        eta_no_hca = eta_arr - hca_arr
        eta_5 = self.tau_5 * (eta_no_hca[:, None] + u) + (self.hca_5_mult * hca_arr)[:, None]
        q5 = _sigmoid(eta_5)

        q2 = q * q
        q3 = q2 * q
        omq2 = omq * omq
        omq3 = omq2 * omq
        p22 = 6.0 * q2 * omq2

        w = _NORM_WEIGHTS[None, :]
        p_30 = np.sum(w * q3, axis=1)
        p_31 = np.sum(w * (3.0 * q3 * omq), axis=1)
        p_32 = np.sum(w * (p22 * q5), axis=1)
        p_23 = np.sum(w * (p22 * (1.0 - q5)), axis=1)
        p_13 = np.sum(w * (3.0 * q * omq3), axis=1)
        p_03 = np.sum(w * omq3, axis=1)

        probs = np.column_stack([p_30, p_31, p_32, p_23, p_13, p_03])
        if abs(self.set4_bias) > 1e-9:
            # Multiplicative adjustment on 4-set outcomes preserving exact home/away win prob
            mult = math.exp(self.set4_bias)
            p_home = probs[:, 0] + probs[:, 1] + probs[:, 2]
            p_away = probs[:, 3] + probs[:, 4] + probs[:, 5]
            h_raw = np.column_stack([probs[:, 0], probs[:, 1] * mult, probs[:, 2]])
            h_raw = h_raw / np.maximum(h_raw.sum(axis=1, keepdims=True), 1e-12) * p_home[:, None]
            a_raw = np.column_stack([probs[:, 3], probs[:, 4] * mult, probs[:, 5]])
            a_raw = a_raw / np.maximum(a_raw.sum(axis=1, keepdims=True), 1e-12) * p_away[:, None]
            probs = np.hstack([h_raw, a_raw])

        if abs(self.sweep_bias) > 1e-9:
            # Multiplicative adjustment on 3-set sweeps (3:0 / 0:3) preserving exact p_home & p_away
            smult = math.exp(self.sweep_bias)
            p_home = probs[:, 0] + probs[:, 1] + probs[:, 2]
            p_away = probs[:, 3] + probs[:, 4] + probs[:, 5]
            h_raw = np.column_stack([probs[:, 0] * smult, probs[:, 1], probs[:, 2]])
            h_raw = h_raw / np.maximum(h_raw.sum(axis=1, keepdims=True), 1e-12) * p_home[:, None]
            a_raw = np.column_stack([probs[:, 3], probs[:, 4], probs[:, 5] * smult])
            a_raw = a_raw / np.maximum(a_raw.sum(axis=1, keepdims=True), 1e-12) * p_away[:, None]
            probs = np.hstack([h_raw, a_raw])

        probs = np.clip(probs, 1e-12, 1.0)
        probs = probs / probs.sum(axis=1, keepdims=True)
        return probs

    def _win_prob_and_deriv(
        self,
        eta: np.ndarray,
        hca_arr: np.ndarray,
        u: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact analytical P(Home wins match) and dP/d(eta) across GH quadrature nodes."""
        q = _sigmoid(eta[:, None] + u)
        omq = 1.0 - q
        dq = q * omq

        eta_no_hca = eta - hca_arr
        eta_5 = self.tau_5 * (eta_no_hca[:, None] + u) + (self.hca_5_mult * hca_arr)[:, None]
        q5 = _sigmoid(eta_5)
        dq5 = self.tau_5 * q5 * (1.0 - q5)

        q2 = q * q
        q3 = q2 * q
        omq2 = omq * omq

        # P(win | u) = q^3 + 3 q^3 (1-q) + 6 q^2 (1-q)^2 q5 = q^3 (4 - 3q) + 6 q^2 (1-q)^2 q5
        p_win_u = q3 * (4.0 - 3.0 * q) + 6.0 * q2 * omq2 * q5

        # d/dq [q^3 (4 - 3q)] = 12 q^2 (1 - q)
        # d/dq [6 q^2 (1-q)^2] = 12 q (1 - q) (1 - 2q)
        dp_dq = 12.0 * q2 * omq + 12.0 * q * omq * (1.0 - 2.0 * q) * q5
        dp_deta_u = dp_dq * dq + 6.0 * q2 * omq2 * dq5

        w = _NORM_WEIGHTS[None, :]
        return np.sum(w * p_win_u, axis=1), np.sum(w * dp_deta_u, axis=1)

    def invert_match_prob_newton(
        self,
        p_home: np.ndarray,
        hca_set_logit: Optional[np.ndarray] = None,
        rd_rss: Optional[np.ndarray] = None,
        n_iter: int = 8,
    ) -> np.ndarray:
        """
        Smooth, exact vectorized damped Newton-Raphson inversion finding `eta` such that
        P(3:0) + P(3:1) + P(3:2) == p_home to ~1e-15 precision (noise-free for L-BFGS-B).
        """
        target = np.clip(np.asarray(p_home, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        n = len(target)
        hca_arr = (
            np.zeros(n, dtype=np.float64)
            if hca_set_logit is None
            else np.asarray(hca_set_logit, dtype=np.float64)
        )
        sig = self._effective_sigma(n, rd_rss)
        u = sig[:, None] * _NORM_NODES[None, :]

        # Good initial guess scaled by variance inflation
        eta = 0.62 * _logit(target) * np.sqrt(1.0 + 0.35 * sig * sig)
        eta = np.clip(eta, -10.0, 10.0)

        # Fixed iteration count (no cross-row batch early-break) guarantees bit-exact row independence
        for _ in range(n_iter):
            p_win, dp = self._win_prob_and_deriv(eta, hca_arr, u)
            err = p_win - target
            step = np.clip(err / np.maximum(dp, 1e-9), -2.0, 2.0)
            eta = np.clip(eta - step, -12.0, 12.0)
        return eta

    def invert_match_prob_to_set_logit(
        self,
        p_home: np.ndarray,
        hca_set_logit: Optional[np.ndarray] = None,
        rd_rss: Optional[np.ndarray] = None,
        n_iter: int = 36,
    ) -> np.ndarray:
        """
        Strictly monotonic vectorized inversion finding `eta` such that
        P(3:0) + P(3:1) + P(3:2) == p_home to < 1e-12 precision.
        Uses fast damped Newton-Raphson with automatic bisection fallback for any edge rows.
        """
        target = np.clip(np.asarray(p_home, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        eta = self.invert_match_prob_newton(
            target, hca_set_logit=hca_set_logit, rd_rss=rd_rss, n_iter=10
        )
        probs = self.probs_from_set_logit(eta, hca_set_logit=hca_set_logit, rd_rss=rd_rss)
        err = np.abs((probs[:, 0] + probs[:, 1] + probs[:, 2]) - target)
        bad = err > 1e-10
        if np.any(bad):
            # Guaranteed monotonic bisection fallback on any extreme tail rows
            t_b = target[bad]
            h_b = None if hca_set_logit is None else np.asarray(hca_set_logit, dtype=np.float64)[bad]
            r_b = None if rd_rss is None else np.asarray(rd_rss, dtype=np.float64)[bad]
            lo = np.full(len(t_b), -12.0, dtype=np.float64)
            hi = np.full(len(t_b), 12.0, dtype=np.float64)
            for _ in range(n_iter):
                mid = 0.5 * (lo + hi)
                pr = self.probs_from_set_logit(mid, hca_set_logit=h_b, rd_rss=r_b)
                pw = pr[:, 0] + pr[:, 1] + pr[:, 2]
                lo = np.where(pw < t_b, mid, lo)
                hi = np.where(pw < t_b, hi, mid)
            eta[bad] = 0.5 * (lo + hi)
        return eta

    def predict_from_match_prob(
        self,
        p_home: np.ndarray,
        hca_match_logit: Optional[np.ndarray] = None,
        rd_rss: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Given calibrated match win probability `p_home` (and optional match-level HCA
        logit scaled ~0.62 to set-logit space, plus optional `rd_rss = sqrt(rd_h^2 + rd_a^2)`),
        return coherent predictions for:
          - p_exact: (N, 6) for (3:0, 3:1, 3:2, 2:3, 1:3, 0:3)
          - p_home: exact match win prob (guaranteed == sum(p_exact[:, :3]))
          - p_home_m15: P(3:0) + P(3:1)
          - p_away_m15: P(1:3) + P(0:3)
          - p_3sets, p_4sets, p_5sets: set count weights for 3-modal Total Points
          - eta_set: inferred per-set latent logit
        """
        p_h = np.clip(np.asarray(p_home, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        hca_set = (
            0.62 * np.asarray(hca_match_logit, dtype=np.float64)
            if hca_match_logit is not None
            else None
        )
        eta = self.invert_match_prob_to_set_logit(p_h, hca_set_logit=hca_set, rd_rss=rd_rss)
        p_exact = self.probs_from_set_logit(eta, hca_set_logit=hca_set, rd_rss=rd_rss)

        # Ensure exact numerical identity after any clipping
        p_home_out = p_exact[:, 0] + p_exact[:, 1] + p_exact[:, 2]
        p_home_m15 = p_exact[:, 0] + p_exact[:, 1]
        p_away_m15 = p_exact[:, 4] + p_exact[:, 5]
        p_3sets = p_exact[:, 0] + p_exact[:, 5]
        p_4sets = p_exact[:, 1] + p_exact[:, 4]
        p_5sets = p_exact[:, 2] + p_exact[:, 3]
        return {
            "p_exact": p_exact,
            "p_home": p_home_out,
            "p_home_m15": p_home_m15,
            "p_away_m15": p_away_m15,
            "p_3sets": p_3sets,
            "p_4sets": p_4sets,
            "p_5sets": p_5sets,
            "eta_set": eta,
        }

    def fit(
        self,
        p_home: np.ndarray,
        y_exact_idx: np.ndarray,
        hca_match_logit: Optional[np.ndarray] = None,
        rd_rss: Optional[np.ndarray] = None,
        max_samples: Optional[int] = None,
        fit_c_rd: bool = True,
        prior_n: float = 4.0,
    ) -> "CoherentBo5SetModel":
        """
        Fit shape parameters (sigma_u, tau_5, hca_5_mult, set4_bias[, c_rd]) strictly on
        historical OOF match probabilities `< season S` minimizing 6-class NLL with
        asymptotically vanishing 1/n Bayesian L2 regularization toward domain priors.
        """
        p_h = np.clip(np.asarray(p_home, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        y = np.asarray(y_exact_idx, dtype=np.int64)
        valid = np.isfinite(p_h) & (y >= 0) & (y < 6)
        p_h = p_h[valid]
        y = y[valid]
        hca_set = (
            0.62 * np.asarray(hca_match_logit, dtype=np.float64)[valid]
            if hca_match_logit is not None
            else None
        )
        rd_v = (
            np.asarray(rd_rss, dtype=np.float64)[valid]
            if rd_rss is not None
            else None
        )
        if len(y) < 100:
            return self
        if max_samples and len(y) > max_samples:
            p_h = p_h[-max_samples:]
            y = y[-max_samples:]
            if hca_set is not None:
                hca_set = hca_set[-max_samples:]
            if rd_v is not None:
                rd_v = rd_v[-max_samples:]

        n_obs = len(y)
        reg_scale = prior_n / max(float(n_obs), 50.0)
        row_idx = np.arange(n_obs)
        use_rd = bool(fit_c_rd and rd_v is not None and np.any(np.isfinite(rd_v)))

        if use_rd:
            def objective(params: np.ndarray) -> float:
                s_u, t5, h5, s4b, crd = params
                tmp = CoherentBo5SetModel(
                    sigma_u=float(s_u),
                    tau_5=float(t5),
                    hca_5_mult=float(h5),
                    set4_bias=float(s4b),
                    c_rd=float(crd),
                )
                eta = tmp.invert_match_prob_newton(p_h, hca_set_logit=hca_set, rd_rss=rd_v, n_iter=5)
                probs = tmp.probs_from_set_logit(eta, hca_set_logit=hca_set, rd_rss=rd_v)
                nll = -float(np.mean(np.log(np.clip(probs[row_idx, y], 1e-9, 1.0))))
                reg = reg_scale * (
                    0.5 * (s_u - 0.65) ** 2
                    + 0.5 * (t5 - 0.72) ** 2
                    + 1.0 * (h5 - 0.10) ** 2
                    + 1.0 * (s4b) ** 2
                    + 0.5 * (crd - 0.15) ** 2
                )
                return nll + reg

            res = minimize(
                objective,
                x0=np.array([0.65, 0.72, 0.10, 0.0, 0.15], dtype=np.float64),
                bounds=[(0.05, 1.5), (0.25, 1.0), (0.0, 1.0), (-0.4, 0.4), (0.0, 1.5)],
                method="L-BFGS-B",
                options={"maxiter": 16, "ftol": 1e-5},
            )
            if res.success or np.all(np.isfinite(res.x)):
                self.sigma_u = float(res.x[0])
                self.tau_5 = float(res.x[1])
                self.hca_5_mult = float(res.x[2])
                self.set4_bias = float(res.x[3])
                self.c_rd = float(res.x[4])
        else:
            def objective4(params: np.ndarray) -> float:
                s_u, t5, h5, s4b = params
                tmp = CoherentBo5SetModel(
                    sigma_u=float(s_u),
                    tau_5=float(t5),
                    hca_5_mult=float(h5),
                    set4_bias=float(s4b),
                    c_rd=0.0,
                )
                eta = tmp.invert_match_prob_newton(p_h, hca_set_logit=hca_set, rd_rss=None, n_iter=5)
                probs = tmp.probs_from_set_logit(eta, hca_set_logit=hca_set, rd_rss=None)
                nll = -float(np.mean(np.log(np.clip(probs[row_idx, y], 1e-9, 1.0))))
                reg = reg_scale * (
                    0.5 * (s_u - 0.65) ** 2
                    + 0.5 * (t5 - 0.72) ** 2
                    + 1.0 * (h5 - 0.10) ** 2
                    + 1.0 * (s4b) ** 2
                )
                return nll + reg

            res = minimize(
                objective4,
                x0=np.array([0.65, 0.72, 0.10, 0.0], dtype=np.float64),
                bounds=[(0.05, 1.5), (0.25, 1.0), (0.0, 1.0), (-0.4, 0.4)],
                method="L-BFGS-B",
                options={"maxiter": 16, "ftol": 1e-5},
            )
            if res.success or np.all(np.isfinite(res.x)):
                self.sigma_u = float(res.x[0])
                self.tau_5 = float(res.x[1])
                self.hca_5_mult = float(res.x[2])
                self.set4_bias = float(res.x[3])
                self.c_rd = 0.0
        return self


def compute_causal_seasonal_sweep_bias(
    obs_3sets: np.ndarray,
    pred_3sets: np.ndarray,
    *,
    prior_n: float = 45.0,
    min_matches: int = 8,
    max_abs: float = 0.45,
) -> float:
    """
    Strictly causal Empirical-Bayes seasonal 3-set sweep-rate log-odds bias.
    Shrinks observed in-season 3-set frequency toward model expectations (`prior_n=45`) so normal
    seasons stay unchanged while major league-wide regime shifts (e.g. SuperLega 2026-27 56% sweeps)
    self-correct smoothly without violating 1C coherence (`max_ml_err == 0.0`).
    """
    obs = np.asarray(obs_3sets, dtype=np.float64)
    prd = np.asarray(pred_3sets, dtype=np.float64)
    n = int(min(len(obs), len(prd)))
    if n < min_matches:
        return 0.0
    p_prd = float(np.clip(np.mean(prd[:n]), 0.08, 0.92))
    p_obs = float(np.clip((float(np.sum(obs[:n])) + prior_n * p_prd) / (n + prior_n), 0.08, 0.92))
    delta = math.log(p_obs / (1.0 - p_obs)) - math.log(p_prd / (1.0 - p_prd))
    return float(np.clip(delta, -max_abs, max_abs))
