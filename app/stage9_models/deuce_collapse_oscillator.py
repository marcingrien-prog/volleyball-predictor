"""
DeuceCollapseOscillator (Stage 9 Wave 3) — Non-Markovian Psychological Set-Trajectory
& Collapse/Comeback Physics Engine.

100% Original Volleyball-Native Mathematics (ZERO Elo, ZERO Glicko, ZERO Bradley-Terry,
ZERO Poisson, ZERO sklearn/ML, ZERO data leakage):

Directly targets the #1 error source in Best-of-5 volleyball: 5-set tie-breaks and
momentum-driven collapses/comebacks after close or deuce sets.

1. Causal Dual-Timescale Rally Potential & Epistemic Precision Filter:
   - Structural core mu_slow + decaying short-term form wave mu_fast(t) (tau = 26d)
   - Per-club epistemic variance V_c (intra-season idle drift, offseason roster-turnover
     entropy jump, precision-sharing adaptive Kalman-physics gain against opponent V_opp)
   - Per-club residual volatility EWMA v_vol + bio-logistic fatigue reservoir E_c(t^-)
     with asymmetric 5-set recovery (tau_5s = 4.2d vs tau_norm = 3.1d) and exact short-rest
     detection (rest <= 3 days).

2. Three Orthogonal Within-Match Psychological Invariants (learned strictly causally
   from prior set-by-set trajectories via `extract_set_scores_list(match)` when present,
   with exact structural 3:0/3:1/3:2 fallback for all matches):
   - Killer-Instinct Closing Index (kappa_close):
       Ability to close out a match when ahead at 2:0 or 2:1, measured orthogonally
       against baseline set-win expectation p_25^exp (prevents confounding with raw strength).
   - Bounce-Back / Anti-Collapse Resilience (rho_res):
       Ability to avoid mental unraveling immediately after losing a set — with amplified
       weight (1.45x) after tight deuce heartbreakers (>= 26:24) — vs fragile collapse.
   - Tie-Break Nerve Oscillator (tau_tb):
       Dedicated Set-5 performance relative to expected 15-pt Absorbing Rally Markov Chain
       probability (plus 0.35x micro-signal from tight deuce sets >= 26:24), modulated
       pre-match by away-venue cauldron pressure, Set-5 fatigue differential, and short rest.

3. Exact Non-Markovian 10-State Trajectory Set-Tree `(s_H, s_A, last_winner)`:
   - Replaces i.i.d. set probabilities with an exact unrolled path-dependent Bo5 tree
     integrated over 5-point Gauss-Hermite match-day form dispersion:
       * Set 1 (0, 0, 0): neutral baseline logit l_25
       * Closing states (2, 0, +1), (2, 1, +1), (2, 1, -1) and mirrors: shifted by
         closing instinct kappa_close
       * Post-loss states (last_winner != team): shifted asymmetrically by the losing
         team's bounce-back resilience rho_res (plus mild baseline momentum h_0)
       * Set 5 (2, 2, +/-1): governed by 15-pt rally physics + Tie-Break Nerve Oscillator
         Delta_tb + mild Set-4 carryover.

4. Integrated Strictly Causal Day-Batched 1D Thermodynamic Temperature beta_t
   (+ optional heavy-favorite tail saturation):
   - Updated strictly AFTER each match day completes via damped 1D Newton-Raphson on
     Bernoulli log-likelihood curvature (zero future leakage, zero same-day leakage).
   - Calibrated p_home_cal is projected back into exact coherent 6-way Bo5 set-score
     probabilities {3:0, 3:1, 3:2, 2:3, 1:3, 0:3} in O(1) time via 11-step bisection
     over the 5 cached Gauss-Hermite node logits (zero extra 25x25 DP calls).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import (
    EXACT_SCORE_KEYS,
    _GH5_W,
    _GH5_Z,
    NovelVolleyballModel,
    extract_point_share,
    extract_set_scores_list,
    is_neutral_match,
    is_playoff_match,
    logit,
    parse_match_date,
    safe_bool,
    safe_float,
    sigmoid,
    solve_set_markov_chain,
)

# Physical tie-break logit compression factor: sqrt(15 / 25)
_TB_LOGIT_SCALE: float = math.sqrt(15.0 / 25.0)


@dataclass
class _ClubOscillatorState:
    # Causal dual-timescale rally-balance potential
    mu_slow: float = 0.0
    mu_fast: float = 0.0

    # Epistemic variance (inverse physical information precision)
    v_mu: float = 1.65

    # Per-club residual volatility EWMA (erratic vs metronomic)
    resid_vol: float = 0.30

    # Club-specific Home Fortress residual (in sideout logit units)
    fortress_resid: float = 0.0

    # Three orthogonal within-match psychological invariants
    kappa_close: float = 0.0  # Killer-Instinct Closing Index (2:0 / 2:1 conversion)
    rho_res: float = 0.0      # Bounce-Back / Anti-Collapse Resilience (post-loss recovery)
    tau_tb: float = 0.0       # Tie-Break Nerve Oscillator (Set-5 & deuce composure)

    # Physiological fatigue & short-rest tracking
    fatigue: float = 0.0
    last_match_date: Optional[date] = None
    last_was_5set: bool = False

    # Strictly causal match counters
    matches_season: int = 0
    matches_total: int = 0


def _integrate_non_markovian_bo5_tree(
    l25_nodes: Tuple[float, ...],
    l15_nodes: Tuple[float, ...],
    h_close_shift: float,
    a_close_shift: float,
    h_res_shift: float,
    a_res_shift: float,
    base_hyst: float,
    tb_nerve_shift: float,
    delta_shift: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """
    Exact Non-Markovian 10-State Bo5 Trajectory Set-Tree `(s_H, s_A, last_winner)`
    integrated over 5 precomputed Gauss-Hermite dispersion nodes (O(1), zero DP calls).

    State-dependent Home set-win logits (exact Home <-> Away mirror symmetry):
      - (0, 0,  0): l25                                          [Set 1 neutral]
      - (1, 0, +1): l25 + h0 - a_res                             [Away bounced-back test]
      - (0, 1, -1): l25 - h0 + h_res                             [Home bounced-back test]
      - (2, 0, +1): l25 + h0 + h_close - a_res                   [Home closing + Away resilience]
      - (1, 1, +1): l25 + h0 - a_res                             [Tied, Away resilience]
      - (1, 1, -1): l25 - h0 + h_res                             [Tied, Home resilience]
      - (0, 2, -1): l25 - h0 - a_close + h_res                   [Away closing + Home resilience]
      - (2, 1, +1): l25 + h0 + h_close - a_res                   [Home closing + Away resilience]
      - (2, 1, -1): l25 - h0 + h_close + h_res                   [Home closing after losing Set 3]
      - (1, 2, +1): l25 + h0 - a_close - a_res                   [Away closing after losing Set 3]
      - (1, 2, -1): l25 - h0 - a_close + h_res                   [Away closing + Home resilience]
      - (2, 2, +1): l15 + tb_nerve + 0.5 * (h0 - a_res)          [Set 5 tie-break, H won S4]
      - (2, 2, -1): l15 + tb_nerve + 0.5 * (-h0 + h_res)         [Set 5 tie-break, A won S4]

    Returns (p_home, probs_6way) where probs_6way aligns with EXACT_SCORE_KEYS:
      ("3:0", "3:1", "3:2", "2:3", "1:3", "0:3").
    """
    acc = np.zeros(6, dtype=np.float64)
    tb_delta = _TB_LOGIT_SCALE * delta_shift

    # Precompute constant state offsets outside the 5-node quadrature loop
    off_10p = base_hyst - a_res_shift
    off_01n = -base_hyst + h_res_shift
    off_20p = base_hyst + h_close_shift - a_res_shift
    off_02n = -base_hyst - a_close_shift + h_res_shift
    off_21n = -base_hyst + h_close_shift + h_res_shift
    off_12p = base_hyst - a_close_shift - a_res_shift
    off_22p = tb_nerve_shift + 0.5 * (base_hyst - a_res_shift)
    off_22n = tb_nerve_shift + 0.5 * (-base_hyst + h_res_shift)

    for k in range(5):
        w_k = _GH5_W[k]
        l25 = l25_nodes[k] + delta_shift
        l15 = l15_nodes[k] + tb_delta

        # Transition probabilities at all distinct non-Markovian states
        p_000 = sigmoid(l25)
        p_10p = sigmoid(l25 + off_10p)  # also (1, 1, +1)
        p_01n = sigmoid(l25 + off_01n)  # also (1, 1, -1)
        p_20p = sigmoid(l25 + off_20p)  # also (2, 1, +1)
        p_02n = sigmoid(l25 + off_02n)  # also (1, 2, -1)
        p_21n = sigmoid(l25 + off_21n)
        p_12p = sigmoid(l25 + off_12p)
        p_22p = sigmoid(l15 + off_22p)
        p_22n = sigmoid(l15 + off_22n)

        # Set 1: (0, 0, 0) -> (1, 0, +1) or (0, 1, -1)
        s10p = p_000
        s01n = 1.0 - p_000

        # Set 2:
        s20p = s10p * p_10p
        s11n = s10p * (1.0 - p_10p)
        s11p = s01n * p_01n
        s02n = s01n * (1.0 - p_01n)

        # Set 3:
        p_3_0 = s20p * p_20p
        s21n = s20p * (1.0 - p_20p)
        s21p = s11p * p_10p + s11n * p_01n
        s12n = s11p * (1.0 - p_10p) + s11n * (1.0 - p_01n)
        s12p = s02n * p_02n
        p_0_3 = s02n * (1.0 - p_02n)

        # Set 4:
        p_3_1 = s21p * p_20p + s21n * p_21n
        s22n = s21p * (1.0 - p_20p) + s21n * (1.0 - p_21n)
        s22p = s12p * p_12p + s12n * p_02n
        p_1_3 = s12p * (1.0 - p_12p) + s12n * (1.0 - p_02n)

        # Set 5 (15-point tie-break):
        p_3_2 = s22p * p_22p + s22n * p_22n
        p_2_3 = s22p * (1.0 - p_22p) + s22n * (1.0 - p_22n)

        acc[0] += w_k * p_3_0
        acc[1] += w_k * p_3_1
        acc[2] += w_k * p_3_2
        acc[3] += w_k * p_2_3
        acc[4] += w_k * p_1_3
        acc[5] += w_k * p_0_3

    acc = np.clip(acc, 1e-6, 1.0)
    acc /= float(acc.sum())
    p_home = float(acc[0] + acc[1] + acc[2])
    return min(max(p_home, 1e-5), 1.0 - 1e-5), acc


class DeuceCollapseOscillator(NovelVolleyballModel):
    """
    Psychological Set-Trajectory & Non-Markovian Collapse/Comeback Volleyball Model.
    """

    name: str = "deuce_collapse_oscillator"

    def __init__(
        self,
        # Base volleyball rally physics
        base_sideout_prob: float = 0.655,
        base_home_logit: float = 0.022,
        covid_venue_mult: float = 0.25,
        w_mu: float = 0.215,
        alpha_fast_form: float = 0.24,
        fatigue_direct_sideout: float = 0.010,
        # Epistemic precision filter & dual-timescale dynamics
        v_init_mu: float = 1.65,
        v_min_mu: float = 0.20,
        v_max: float = 2.40,
        r_obs_mu: float = 2.60,
        eta_opp_mu: float = 0.35,
        q_drift_per_day: float = 0.0038,
        gamma_var_shrink: float = 0.45,
        fast_form_lr: float = 0.26,
        tau_form_days: float = 26.0,
        bal_scale: float = 6.8,
        fortress_lr: float = 0.009,
        # Fatigue & short-rest physiology
        tau_rec_normal_days: float = 3.1,
        tau_rec_5set_days: float = 4.2,
        short_rest_days: int = 3,
        # Offseason carryover & promoted-club prior
        season_mu_carryover: float = 0.67,
        season_fortress_carryover: float = 0.80,
        season_psych_carryover: float = 0.65,
        v_offseason_mu: float = 0.62,
        promoted_mu_prior: float = -0.30,
        # Match-day dispersion (5-point Gauss-Hermite)
        sigma_base: float = 0.145,
        c_epi_mu: float = 0.020,
        c_vol: float = 0.015,
        # Non-Markovian 10-state trajectory psychological couplings
        base_hysteresis: float = 0.045,
        w_close: float = 0.14,
        w_res: float = 0.14,
        w_tb_nerve: float = 0.22,
        w_tb_fatigue: float = 0.12,
        w_tb_short_rest: float = 0.08,
        w_tb_home_pressure: float = 0.06,
        # Causal learning rates & shrinkage for the 3 psychological invariants
        close_lr: float = 0.12,
        close_reg: float = 0.25,
        res_lr: float = 0.11,
        res_reg: float = 0.25,
        tb_lr: float = 0.14,
        tb_reg: float = 0.25,
        deuce_res_mult: float = 1.45,
        deuce_tb_mult: float = 0.35,
        # Integrated strictly causal day-batched 1D thermodynamic temperature beta_t
        temp_prior_strength: float = 14.0,
        temp_lr_damp: float = 0.35,
        temp_decay: float = 0.996,
        temp_beta_min: float = 0.55,
        temp_beta_max: float = 2.80,
        enable_causal_tail: bool = True,
        tail_thr: float = 1.3863,
        tail_alpha_init: float = 0.0,
        tail_alpha_max: float = 0.50,
    ) -> None:
        super().__init__()
        self.theta_0 = logit(base_sideout_prob)
        self.base_home_logit = float(base_home_logit)
        self.covid_venue_mult = float(covid_venue_mult)
        self.w_mu = float(w_mu)
        self.alpha_fast_form = float(alpha_fast_form)
        self.fatigue_direct_sideout = float(fatigue_direct_sideout)

        self.v_init_mu = float(v_init_mu)
        self.v_min_mu = float(v_min_mu)
        self.v_max = float(v_max)
        self.r_obs_mu = float(r_obs_mu)
        self.eta_opp_mu = float(eta_opp_mu)
        self.q_drift_per_day = float(q_drift_per_day)
        self.gamma_var_shrink = float(gamma_var_shrink)
        self.fast_form_lr = float(fast_form_lr)
        self.tau_form_days = float(tau_form_days)
        self.bal_scale = float(bal_scale)
        self.fortress_lr = float(fortress_lr)

        self.tau_rec_normal_days = float(tau_rec_normal_days)
        self.tau_rec_5set_days = float(tau_rec_5set_days)
        self.short_rest_days = int(short_rest_days)

        self.season_mu_carryover = float(season_mu_carryover)
        self.season_fortress_carryover = float(season_fortress_carryover)
        self.season_psych_carryover = float(season_psych_carryover)
        self.v_offseason_mu = float(v_offseason_mu)
        self.promoted_mu_prior = float(promoted_mu_prior)

        self.sigma_base = float(sigma_base)
        self.c_epi_mu = float(c_epi_mu)
        self.c_vol = float(c_vol)

        self.base_hysteresis = float(base_hysteresis)
        self.w_close = float(w_close)
        self.w_res = float(w_res)
        self.w_tb_nerve = float(w_tb_nerve)
        self.w_tb_fatigue = float(w_tb_fatigue)
        self.w_tb_short_rest = float(w_tb_short_rest)
        self.w_tb_home_pressure = float(w_tb_home_pressure)

        self.close_lr = float(close_lr)
        self.close_reg = float(close_reg)
        self.res_lr = float(res_lr)
        self.res_reg = float(res_reg)
        self.tb_lr = float(tb_lr)
        self.tb_reg = float(tb_reg)
        self.deuce_res_mult = float(deuce_res_mult)
        self.deuce_tb_mult = float(deuce_tb_mult)

        # Strictly causal day-batched 1D thermodynamic temperature beta_t
        self.beta_temp: float = 1.0
        self.temp_cum_hess: float = float(temp_prior_strength)
        self.temp_lr_damp: float = float(temp_lr_damp)
        self.temp_decay: float = float(temp_decay)
        self.temp_beta_min: float = float(temp_beta_min)
        self.temp_beta_max: float = float(temp_beta_max)

        self.enable_causal_tail: bool = bool(enable_causal_tail)
        self.tail_thr: float = float(tail_thr)
        self.tail_alpha: float = float(tail_alpha_init)
        self.tail_alpha_max: float = float(tail_alpha_max)
        self.tail_cum_hess: float = float(temp_prior_strength)

        self._pending_temp_date: Optional[str] = None
        self._pending_grad_sum: float = 0.0
        self._pending_hess_sum: float = 0.0
        self._pending_tail_grad_sum: float = 0.0
        self._pending_tail_hess_sum: float = 0.0

        # Club state table & per-day kickoff physics cache (avoids duplicate DP in update())
        self.clubs: Dict[str, _ClubOscillatorState] = {}
        self._seasons_seen: int = 0
        self._kickoff_cache: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
        self._kickoff_cache_date: Optional[str] = None

    # ------------------------------------------------------------------
    # Defensive metadata guards & lifecycle
    # ------------------------------------------------------------------
    @staticmethod
    def _safe_date_key(match: Dict[str, Any]) -> Optional[str]:
        raw = match.get("date")
        if raw is None:
            return None
        s = str(raw).strip()
        if not s or s.lower() == "none":
            return None
        return s[:10]

    def _safe_transition_season(self, match: Dict[str, Any]) -> None:
        raw = match.get("season")
        if raw is None:
            return
        s = str(raw).strip()
        if s and s.lower() != "none":
            self.maybe_transition_season(s)

    def _get_club(self, club_id: Any) -> _ClubOscillatorState:
        cid = str(club_id)
        st = self.clubs.get(cid)
        if st is None:
            init_mu = self.promoted_mu_prior if self._seasons_seen >= 2 else 0.0
            st = _ClubOscillatorState(mu_slow=init_mu, v_mu=self.v_init_mu)
            self.clubs[cid] = st
        return st

    def on_new_season(self, new_season: str, season_meta: Optional[Dict[str, Any]] = None) -> None:
        self._seasons_seen += 1
        g_m = self.season_mu_carryover
        g_m2 = g_m * g_m
        g_p = self.season_psych_carryover
        for st in self.clubs.values():
            st.mu_slow *= g_m
            st.mu_fast = 0.0
            st.v_mu = min(self.v_max, g_m2 * st.v_mu + self.v_offseason_mu)
            st.fortress_resid *= self.season_fortress_carryover
            st.kappa_close *= g_p
            st.rho_res *= g_p
            st.tau_tb *= g_p
            st.fatigue = 0.0
            st.last_match_date = None
            st.last_was_5set = False
            st.matches_season = 0

    @staticmethod
    def _set_lactic_load(total_sets: int) -> float:
        if total_sets <= 3:
            return 0.65
        if total_sets == 4:
            return 1.00
        return 1.65

    # ------------------------------------------------------------------
    # Strictly causal day-batched 1D thermodynamic temperature beta_t
    # ------------------------------------------------------------------
    def _apply_causal_cal(self, z_raw: float) -> Tuple[float, float, float]:
        z_lin = self.beta_temp * z_raw
        if not self.enable_causal_tail or abs(z_lin) <= self.tail_thr:
            return min(max(sigmoid(z_lin), 1e-5), 1.0 - 1e-5), z_raw, 0.0
        sgn = 1.0 if z_lin > 0.0 else -1.0
        excess = abs(z_lin) - self.tail_thr
        z_cal = sgn * (self.tail_thr + (1.0 - self.tail_alpha) * excess)
        dz_dbeta = (1.0 - self.tail_alpha) * z_raw
        dz_dalpha = -sgn * excess
        return min(max(sigmoid(z_cal), 1e-5), 1.0 - 1e-5), dz_dbeta, dz_dalpha

    def _flush_temp_if_new_date(self, date_key: Optional[str]) -> None:
        if date_key is None:
            return
        if self._pending_temp_date is not None and date_key != self._pending_temp_date:
            if self._pending_hess_sum > 0.0:
                self.temp_cum_hess = self.temp_decay * self.temp_cum_hess + self._pending_hess_sum
                step = self.temp_lr_damp * self._pending_grad_sum / max(self.temp_cum_hess, 1.0)
                self.beta_temp = min(max(self.beta_temp + step, self.temp_beta_min), self.temp_beta_max)
            if self.enable_causal_tail and self._pending_tail_hess_sum > 0.0:
                self.tail_cum_hess = self.temp_decay * self.tail_cum_hess + self._pending_tail_hess_sum
                t_step = self.temp_lr_damp * self._pending_tail_grad_sum / max(self.tail_cum_hess, 1.0)
                self.tail_alpha = min(max(self.tail_alpha + t_step, 0.0), self.tail_alpha_max)
            self._pending_grad_sum = 0.0
            self._pending_hess_sum = 0.0
            self._pending_tail_grad_sum = 0.0
            self._pending_tail_hess_sum = 0.0
            self._pending_temp_date = date_key
        elif self._pending_temp_date is None:
            self._pending_temp_date = date_key

    # ------------------------------------------------------------------
    # Strictly pre-match physics & non-Markovian set-trajectory solver
    # ------------------------------------------------------------------
    def _project_club_kickoff(
        self, st: _ClubOscillatorState, target_date: Optional[date]
    ) -> Tuple[float, float, float, int]:
        """
        Read-only pre-match projection at target_date^-:
          returns (fatigue_eff, mu_fast_eff, v_mu_eff, rest_days)
        """
        if target_date is None or st.last_match_date is None:
            return st.fatigue, st.mu_fast, st.v_mu, 7
        dt_days = max(0, (target_date - st.last_match_date).days)
        tau_rec = self.tau_rec_5set_days if st.last_was_5set else self.tau_rec_normal_days
        e_eff = st.fatigue * math.exp(-dt_days / tau_rec) if dt_days > 0 else st.fatigue
        idle = min(dt_days, 90)
        v_eff = min(self.v_max, st.v_mu + self.q_drift_per_day * idle)
        muf_eff = st.mu_fast * math.exp(-idle / self.tau_form_days) if idle > 0 else st.mu_fast
        return e_eff, muf_eff, v_eff, dt_days

    def _home_fortress_logit(self, h: _ClubOscillatorState, match: Dict[str, Any]) -> Tuple[float, float]:
        """Returns (fortress_logit, venue_pressure_mult in [0, 1])."""
        if is_neutral_match(match):
            return 0.0, 0.0
        raw_f = max(min(self.base_home_logit + h.fortress_resid, 0.052), -0.015)
        if safe_bool(match.get("is_covid_empty_arena"), False):
            return raw_f * self.covid_venue_mult, self.covid_venue_mult
        return raw_f, 1.0

    def _compute_kickoff_physics(self, match: Dict[str, Any]) -> Dict[str, Any]:
        """Compute strictly pre-match rally physics, Gauss-Hermite node logits, and trajectory probs."""
        hid = str(match["home_club_id"])
        aid = str(match["away_club_id"])
        m_date = parse_match_date(match.get("date"))

        h = self._get_club(hid)
        a = self._get_club(aid)

        e_h, h_muf, h_vmu, h_rest = self._project_club_kickoff(h, m_date)
        e_a, a_muf, a_vmu, a_rest = self._project_club_kickoff(a, m_date)
        fat_diff = e_a - e_h

        fortress_logit, venue_pressure = self._home_fortress_logit(h, match)

        h_mu_eff = h.mu_slow + self.alpha_fast_form * h_muf
        a_mu_eff = a.mu_slow + self.alpha_fast_form * a_muf
        mu_diff = h_mu_eff - a_mu_eff

        logit_so_h = (
            self.theta_0
            + fortress_logit
            + self.w_mu * mu_diff
            + self.fatigue_direct_sideout * fat_diff
        )
        logit_so_a = (
            self.theta_0
            - fortress_logit
            - self.w_mu * mu_diff
            - self.fatigue_direct_sideout * fat_diff
        )

        p_so_h = min(max(sigmoid(logit_so_h), 0.42), 0.85)
        p_so_a = min(max(sigmoid(logit_so_a), 0.42), 0.85)

        # Dynamic match-day dispersion from epistemic uncertainty + club volatility
        disp_sq = (
            self.sigma_base * self.sigma_base
            + self.c_epi_mu * (h_vmu + a_vmu)
            + self.c_vol * (h.resid_vol + a.resid_vol)
        )
        disp = min(max(math.sqrt(max(disp_sq, 1e-4)), 0.10), 0.40)

        # Solve exact Absorbing Rally Markov Chain across the 5 Gauss-Hermite nodes
        l_h0 = logit(p_so_h, eps=1e-4)
        l_a0 = logit(p_so_a, eps=1e-4)
        l25_list: List[float] = []
        l15_list: List[float] = []
        p25_base_avg = 0.0
        p15_base_avg = 0.0
        for z_k, w_k in zip(_GH5_Z, _GH5_W):
            shock = disp * z_k
            psh = sigmoid(l_h0 + shock)
            psa = sigmoid(l_a0 - shock)
            p25 = solve_set_markov_chain(psh, psa, target_pts=25)
            p15 = solve_set_markov_chain(psh, psa, target_pts=15)
            l25_list.append(logit(p25, eps=1e-5))
            l15_list.append(logit(p15, eps=1e-5))
            p25_base_avg += w_k * p25
            p15_base_avg += w_k * p15

        l25_nodes = tuple(l25_list)
        l15_nodes = tuple(l15_list)

        # State-dependent psychological shifts for the 10-state trajectory tree
        h_close_shift = max(min(self.w_close * h.kappa_close, 0.35), -0.35)
        a_close_shift = max(min(self.w_close * a.kappa_close, 0.35), -0.35)
        h_res_shift = max(min(self.w_res * h.rho_res, 0.35), -0.35)
        a_res_shift = max(min(self.w_res * a.rho_res, 0.35), -0.35)

        # Tie-Break Nerve Oscillator modulated by away cauldron pressure, fatigue & short rest
        h_short = 1.0 if h_rest <= self.short_rest_days else 0.0
        a_short = 1.0 if a_rest <= self.short_rest_days else 0.0
        tb_nerve_shift = (
            self.w_tb_nerve * (h.tau_tb - a.tau_tb)
            + self.w_tb_fatigue * fat_diff
            + self.w_tb_short_rest * (a_short - h_short)
            + self.w_tb_home_pressure * venue_pressure
        )
        tb_nerve_shift = max(min(tb_nerve_shift, 0.75), -0.75)

        p_home_raw, probs_raw = _integrate_non_markovian_bo5_tree(
            l25_nodes=l25_nodes,
            l15_nodes=l15_nodes,
            h_close_shift=h_close_shift,
            a_close_shift=a_close_shift,
            h_res_shift=h_res_shift,
            a_res_shift=a_res_shift,
            base_hyst=self.base_hysteresis,
            tb_nerve_shift=tb_nerve_shift,
            delta_shift=0.0,
        )

        return {
            "p_home_raw": p_home_raw,
            "probs_raw": probs_raw,
            "l25_nodes": l25_nodes,
            "l15_nodes": l15_nodes,
            "p25_base_avg": p25_base_avg,
            "p15_base_avg": p15_base_avg,
            "p_so_h": p_so_h,
            "p_so_a": p_so_a,
            "mu_diff": mu_diff,
            "disp": disp,
            "fortress_logit": fortress_logit,
            "venue_pressure": venue_pressure,
            "h_close_shift": h_close_shift,
            "a_close_shift": a_close_shift,
            "h_res_shift": h_res_shift,
            "a_res_shift": a_res_shift,
            "tb_nerve_shift": tb_nerve_shift,
            "e_h": e_h,
            "e_a": e_a,
            "h_muf": h_muf,
            "a_muf": a_muf,
            "h_vmu": h_vmu,
            "a_vmu": a_vmu,
            "h_rest": h_rest,
            "a_rest": a_rest,
        }

    def _project_calibrated_set_probs(
        self,
        p_home_cal: float,
        phys: Dict[str, Any],
    ) -> np.ndarray:
        """
        Project calibrated p_home_cal into exact coherent 6-way Bo5 set probabilities
        via 11-step bisection on the 5 cached Gauss-Hermite node logits (ZERO extra DP).
        Guarantees sum(home_scores) == p_home_cal and sum(all_6) == 1.0.
        """
        p_home_raw = phys["p_home_raw"]
        probs_raw = phys["probs_raw"]
        if abs(p_home_cal - p_home_raw) < 1e-4:
            out = probs_raw.copy()
        else:
            lo, hi = -2.2, 2.2
            best_probs = probs_raw
            for _ in range(11):
                mid = 0.5 * (lo + hi)
                p_mid, probs_mid = _integrate_non_markovian_bo5_tree(
                    l25_nodes=phys["l25_nodes"],
                    l15_nodes=phys["l15_nodes"],
                    h_close_shift=phys["h_close_shift"],
                    a_close_shift=phys["a_close_shift"],
                    h_res_shift=phys["h_res_shift"],
                    a_res_shift=phys["a_res_shift"],
                    base_hyst=self.base_hysteresis,
                    tb_nerve_shift=phys["tb_nerve_shift"],
                    delta_shift=mid,
                )
                best_probs = probs_mid
                if p_mid < p_home_cal:
                    lo = mid
                else:
                    hi = mid
            out = best_probs.copy()

        # Exact coherence normalization: sum(home) == p_home_cal to machine precision
        h_sum = float(out[0] + out[1] + out[2])
        a_sum = float(out[3] + out[4] + out[5])
        if h_sum > 1e-9 and a_sum > 1e-9:
            out[0:3] *= p_home_cal / h_sum
            out[3:6] *= (1.0 - p_home_cal) / a_sum
        out = np.clip(out, 1e-7, 1.0)
        out /= float(out.sum())
        return out

    # ------------------------------------------------------------------
    # Public Strict Zero-Leakage Online Interface
    # ------------------------------------------------------------------
    def predict(self, match: Dict[str, Any], *, compute_set_probs: bool = True) -> Dict[str, Any]:
        date_key = self._safe_date_key(match)
        self._flush_temp_if_new_date(date_key)
        self._safe_transition_season(match)

        phys = self._compute_kickoff_physics(match)
        mid = str(match.get("match_id", "") or "")
        if mid and date_key is not None:
            if self._kickoff_cache_date != date_key:
                self._kickoff_cache.clear()
                self._kickoff_cache_date = date_key
            h_cur = self._get_club(match["home_club_id"])
            a_cur = self._get_club(match["away_club_id"])
            self._kickoff_cache[(mid, date_key, h_cur.matches_total, a_cur.matches_total)] = phys

        p_home_raw = phys["p_home_raw"]
        z_raw = logit(min(max(p_home_raw, 1e-4), 1.0 - 1e-4), eps=1e-6)
        p_home_cal, _, _ = self._apply_causal_cal(z_raw)
        probs_cal = self._project_calibrated_set_probs(p_home_cal, phys) if compute_set_probs else phys["probs_raw"]

        h = self._get_club(match["home_club_id"])
        a = self._get_club(match["away_club_id"])

        return {
            "p_home": float(p_home_cal),
            "set_probs": {k: float(probs_cal[i]) for i, k in enumerate(EXACT_SCORE_KEYS)},
            "diagnostics": {
                "p_home_raw": round(p_home_raw, 4),
                "beta_temp": round(self.beta_temp, 4),
                "tail_alpha": round(self.tail_alpha, 4),
                "p_so_home": round(phys["p_so_h"], 4),
                "p_so_away": round(phys["p_so_a"], 4),
                "mu_diff": round(phys["mu_diff"], 4),
                "dispersion": round(phys["disp"], 4),
                "home_kappa_close": round(h.kappa_close, 4),
                "away_kappa_close": round(a.kappa_close, 4),
                "home_rho_res": round(h.rho_res, 4),
                "away_rho_res": round(a.rho_res, 4),
                "home_tau_tb": round(h.tau_tb, 4),
                "away_tau_tb": round(a.tau_tb, 4),
                "tb_nerve_shift": round(phys["tb_nerve_shift"], 4),
                "p_5set": round(float(probs_cal[2] + probs_cal[3]), 4),
            },
        }

    @staticmethod
    def _validate_set_trajectory(
        set_scores: List[Tuple[int, int]], hs_i: int, as_i: int
    ) -> bool:
        if len(set_scores) != (hs_i + as_i):
            return False
        hw, aw = 0, 0
        for hp, ap in set_scores:
            if hp == ap or max(hp, ap) < 10:
                return False
            if hp > ap:
                hw += 1
            else:
                aw += 1
        return hw == hs_i and aw == as_i

    def _update_psychological_invariants(
        self,
        h: _ClubOscillatorState,
        a: _ClubOscillatorState,
        hs_i: int,
        as_i: int,
        set_scores: List[Tuple[int, int]],
        phys: Dict[str, Any],
    ) -> None:
        """
        Strictly post-match causal updates for the 3 orthogonal psychological invariants:
          1. Killer-Instinct Closing Index (kappa_close)
          2. Bounce-Back / Anti-Collapse Resilience (rho_res)
          3. Tie-Break Nerve Oscillator (tau_tb)
        """
        p25_h = phys["p25_base_avg"]
        p25_a = 1.0 - p25_h
        p15_h = phys["p15_base_avg"]
        probs_raw = phys["probs_raw"]
        tot_sets = hs_i + as_i

        has_traj = self._validate_set_trajectory(set_scores, hs_i, as_i)

        if has_traj:
            # Replay exact realized set-by-set trajectory (s_H, s_A)
            s_h, s_a = 0, 0
            prev_winner = 0  # +1 home won prior set, -1 away won prior set
            prev_was_deuce = False

            for idx, (hp, ap) in enumerate(set_scores):
                h_won = hp > ap
                is_set5 = (s_h == 2 and s_a == 2)
                is_deuce = (not is_set5) and (max(hp, ap) >= 26 and abs(hp - ap) == 2)
                is_tight = (not is_set5) and (is_deuce or min(hp, ap) >= 23)

                if not is_set5:
                    # 1. Killer-Instinct Closing test (at 2:0 or 2:1)
                    if s_h == 2 and s_a < 2:
                        y_close = 1.0 if h_won else 0.0
                        innov = y_close - p25_h
                        h.kappa_close += self.close_lr * (innov - self.close_reg * h.kappa_close)
                    elif s_a == 2 and s_h < 2:
                        y_close = 0.0 if h_won else 1.0
                        innov = y_close - p25_a
                        a.kappa_close += self.close_lr * (innov - self.close_reg * a.kappa_close)

                    # 2. Bounce-Back / Anti-Collapse test (team that lost set idx - 1)
                    if idx > 0:
                        w_bb = self.deuce_res_mult if prev_was_deuce else 1.0
                        if prev_winner == 1:
                            # Away lost the previous set -> test Away's bounce-back resilience
                            y_bb_a = 0.0 if h_won else 1.0
                            innov_a = w_bb * (y_bb_a - p25_a)
                            a.rho_res += self.res_lr * (innov_a - self.res_reg * a.rho_res)
                        elif prev_winner == -1:
                            # Home lost the previous set -> test Home's bounce-back resilience
                            y_bb_h = 1.0 if h_won else 0.0
                            innov_h = w_bb * (y_bb_h - p25_h)
                            h.rho_res += self.res_lr * (innov_h - self.res_reg * h.rho_res)

                    # 3a. Micro-update Tie-Break Nerve from tight deuce sets (>= 26:24)
                    if is_deuce:
                        y_d = 1.0 if h_won else 0.0
                        d_innov = y_d - p25_h
                        step_d = self.deuce_tb_mult * self.tb_lr
                        h.tau_tb += step_d * (d_innov - self.tb_reg * h.tau_tb)
                        a.tau_tb += step_d * (-d_innov - self.tb_reg * a.tau_tb)

                if h_won:
                    s_h += 1
                    prev_winner = 1
                else:
                    s_a += 1
                    prev_winner = -1
                prev_was_deuce = is_tight
        else:
            # Structural fallback (all matches without set-by-set scores):
            # Orthogonal closing efficiency for winner & anti-collapse fight-back for loser
            h_win_mass = float(probs_raw[0] + probs_raw[1] + probs_raw[2])
            a_win_mass = float(probs_raw[3] + probs_raw[4] + probs_raw[5])
            if hs_i > as_i:
                # Home won -> test Home closing efficiency & Away anti-collapse resilience
                c_exp = (probs_raw[0] * 1.0 + probs_raw[1] * 0.55) / max(h_win_mass, 1e-6)
                c_obs = 1.0 if as_i == 0 else (0.55 if as_i == 1 else 0.0)
                h.kappa_close += 0.75 * self.close_lr * ((c_obs - c_exp) - self.close_reg * h.kappa_close)

                r_exp = (probs_raw[1] * 0.45 + probs_raw[2] * 1.0) / max(h_win_mass, 1e-6)
                r_obs = 0.0 if as_i == 0 else (0.45 if as_i == 1 else 1.0)
                a.rho_res += 0.75 * self.res_lr * ((r_obs - r_exp) - self.res_reg * a.rho_res)
            else:
                # Away won -> test Away closing efficiency & Home anti-collapse resilience
                c_exp = (probs_raw[5] * 1.0 + probs_raw[4] * 0.55) / max(a_win_mass, 1e-6)
                c_obs = 1.0 if hs_i == 0 else (0.55 if hs_i == 1 else 0.0)
                a.kappa_close += 0.75 * self.close_lr * ((c_obs - c_exp) - self.close_reg * a.kappa_close)

                r_exp = (probs_raw[4] * 0.45 + probs_raw[3] * 1.0) / max(a_win_mass, 1e-6)
                r_obs = 0.0 if hs_i == 0 else (0.45 if hs_i == 1 else 1.0)
                h.rho_res += 0.75 * self.res_lr * ((r_obs - r_exp) - self.res_reg * h.rho_res)

        # 3b. Primary Tie-Break Nerve Oscillator update on 5-set matches (orthogonal to p15_base)
        if tot_sets == 5:
            y_tb = 1.0 if hs_i > as_i else 0.0
            tb_innov = y_tb - p15_h
            # Slight pressure bonus for road wins or short-rest wins in Set 5
            pressure_w = 1.0
            if y_tb == 0.0 and phys["venue_pressure"] >= 0.9:
                pressure_w = 1.15
            elif (y_tb == 1.0 and phys["h_rest"] <= self.short_rest_days) or (
                y_tb == 0.0 and phys["a_rest"] <= self.short_rest_days
            ):
                pressure_w = 1.12
            lr_eff = self.tb_lr * pressure_w
            h.tau_tb += lr_eff * (tb_innov - self.tb_reg * h.tau_tb)
            a.tau_tb += lr_eff * (-tb_innov - self.tb_reg * a.tau_tb)

        # Bound invariants for numerical & physical stability
        for st in (h, a):
            st.kappa_close = max(min(st.kappa_close, 1.25), -1.25)
            st.rho_res = max(min(st.rho_res, 1.25), -1.25)
            st.tau_tb = max(min(st.tau_tb, 1.40), -1.40)

    def update(self, match: Dict[str, Any]) -> None:
        date_key = self._safe_date_key(match)
        self._flush_temp_if_new_date(date_key)
        self._safe_transition_season(match)

        hs = safe_float(match.get("home_sets"))
        as_ = safe_float(match.get("away_sets"))
        if hs is None or as_ is None:
            return
        hs_i, as_i = int(round(hs)), int(round(as_))
        if hs_i == as_i:
            return
        tot_sets = max(hs_i + as_i, 3)
        y_home = 1.0 if hs_i > as_i else 0.0

        hid = str(match["home_club_id"])
        aid = str(match["away_club_id"])
        if hid == aid:
            return
        m_date = parse_match_date(match.get("date"))
        neutral = is_neutral_match(match)
        covid = safe_bool(match.get("is_covid_empty_arena"), False)
        playoff = is_playoff_match(match)

        h = self._get_club(hid)
        a = self._get_club(aid)

        # Reuse cached pre-match physics if state has not changed
        mid = str(match.get("match_id", "") or "")
        cache_key = (mid, date_key or "", h.matches_total, a.matches_total)
        phys = self._kickoff_cache.pop(cache_key, None) if mid else None
        if phys is None:
            phys = self._compute_kickoff_physics(match)

        p_home_raw = phys["p_home_raw"]
        probs_raw = phys["probs_raw"]
        p_so_h = phys["p_so_h"]
        p_so_a = phys["p_so_a"]

        # 1. Accumulate strictly day-batched thermodynamic temperature + tail gradients
        z_raw = logit(min(max(p_home_raw, 1e-4), 1.0 - 1e-4), eps=1e-6)
        p_cal, dz_dbeta, dz_dalpha = self._apply_causal_cal(z_raw)
        err_cal = y_home - p_cal
        curv_cal = p_cal * (1.0 - p_cal)
        self._pending_grad_sum += err_cal * dz_dbeta
        self._pending_hess_sum += curv_cal * dz_dbeta * dz_dbeta
        if dz_dalpha != 0.0:
            self._pending_tail_grad_sum += err_cal * dz_dalpha
            self._pending_tail_hess_sum += curv_cal * dz_dalpha * dz_dalpha

        # 2. Multi-signal rally-balance observation (point share + exact trajectory set share)
        exp_pt_share = p_so_h / (p_so_h + p_so_a)
        exp_set_share = float(
            probs_raw[0] * 1.0
            + probs_raw[1] * 0.75
            + probs_raw[2] * 0.60
            + probs_raw[3] * 0.40
            + probs_raw[4] * 0.25
        )
        obs_pt_share = extract_point_share(match)
        obs_set_share = hs_i / float(tot_sets)
        set_resid_pt_equiv = 0.175 * (obs_set_share - exp_set_share)

        if obs_pt_share is not None:
            raw_bal_err = 0.62 * (obs_pt_share - exp_pt_share) + 0.38 * set_resid_pt_equiv
            obs_noise_mult = 1.0
        else:
            raw_bal_err = set_resid_pt_equiv
            obs_noise_mult = 1.25

        if playoff:
            obs_noise_mult *= 0.85

        rob_bal_err = 0.16 * math.tanh(raw_bal_err / 0.16)
        z_bal = self.bal_scale * rob_bal_err

        # 3. Precision-weighted update of dual-timescale rally potentials & epistemic variance
        h_vmu = phys["h_vmu"]
        a_vmu = phys["a_vmu"]
        r_eff = self.r_obs_mu * obs_noise_mult
        k_h = h_vmu / (h_vmu + self.eta_opp_mu * a_vmu + r_eff)
        k_a = a_vmu / (a_vmu + self.eta_opp_mu * h_vmu + r_eff)

        h.mu_slow = max(min(h.mu_slow + k_h * z_bal, 3.0), -3.0)
        a.mu_slow = max(min(a.mu_slow - k_a * z_bal, 3.0), -3.0)

        h.mu_fast = max(
            min((1.0 - self.fast_form_lr) * phys["h_muf"] + self.fast_form_lr * z_bal, 1.8),
            -1.8,
        )
        a.mu_fast = max(
            min((1.0 - self.fast_form_lr) * phys["a_muf"] - self.fast_form_lr * z_bal, 1.8),
            -1.8,
        )

        h.v_mu = max(self.v_min_mu, (1.0 - self.gamma_var_shrink * k_h) * h_vmu)
        a.v_mu = max(self.v_min_mu, (1.0 - self.gamma_var_shrink * k_a) * a_vmu)

        sq_innov = min(z_bal * z_bal, 2.5)
        h.resid_vol = 0.88 * h.resid_vol + 0.12 * sq_innov
        a.resid_vol = 0.88 * a.resid_vol + 0.12 * sq_innov

        # 4. Update club-specific Home Fortress residual
        if not neutral and not covid:
            h.fortress_resid = max(
                min(h.fortress_resid + self.fortress_lr * z_bal, 0.025),
                -0.025,
            )

        # 5. Update the 3 orthogonal within-match psychological invariants
        set_scores = extract_set_scores_list(match)
        self._update_psychological_invariants(h, a, hs_i, as_i, set_scores, phys)

        # 6. Commit post-match lactic load into fatigue reservoir & advance dates
        match_load = self._set_lactic_load(tot_sets)
        h.fatigue = min(phys["e_h"] + match_load, 4.5)
        a.fatigue = min(phys["e_a"] + match_load, 4.5)
        if m_date is not None:
            h.last_match_date = m_date
            a.last_match_date = m_date
        h.last_was_5set = tot_sets >= 5
        a.last_was_5set = tot_sets >= 5

        h.matches_season += 1
        h.matches_total += 1
        a.matches_season += 1
        a.matches_total += 1
