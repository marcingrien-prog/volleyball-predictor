"""
Model 1: VortexRallyEquilibrium — Asymmetric 4-Phase Volleyball Mechanics + Exact Absorbing Rally Markov Chain.

Invented from first principles of volleyball rally physics (ZERO Elo/Glicko/Bradley-Terry/ML):
  A volleyball rally is a coupled 4-phase vortex:
      Serve (Sigma) -> Reception (Rho) -> Sideout Attack (Phi) -> Block-Counter (Beta)

  1. Each club maintains a 4D causal phase state (Sigma, Rho, Phi, Beta) plus a general
     rally-balance drift (mu), updated strictly causally from historical boxscores
     (home_stats / away_stats) via opponent-adjusted phase residuals, with a clean
     point-share/set-margin fallback when boxscores are absent (e.g., 2024-25, 2026-27).
  2. Non-linear phase coupling creates genuine non-transitive stylistic matchups:
       Q_rec^H = Rho_H - gamma_s * Sigma_A - kappa_vuln * max(0, Sigma_A - Rho_H)^2
       logit(p_SO^H) = theta_0 + alpha_venue + w_Phi*Phi_H - w_Beta*Beta_A
                       + w_Q*Q_rec^H + kappa_syn*tanh(Q_rec^H)*Phi_H + w_mu*(mu_H - mu_A)
     A weak-receiving team collapses quadratically against a heavy-serving opponent, while
     good reception unlocks attack conversion synergy.
  3. Exact Absorbing Rally Markov Chain (with exact 2x2 analytic deuce boundary) maps
     (p_SO^H, p_SO^A) to 25-point and 15-point set win probabilities and a coherent 6-way
     Bo5 set-score distribution integrated over match-day dispersion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .base import (
    NovelVolleyballModel,
    extract_point_share,
    is_neutral_match,
    logit,
    safe_bool,
    safe_float,
    sigmoid,
    solve_bo5_markov_chain,
)


@dataclass
class _ClubPhaseState:
    sigma: float = 0.0  # Serve-Pressure potential (standardized)
    rho: float = 0.0    # Reception-Shield potential (standardized)
    phi: float = 0.0    # Sideout-Conversion potential (standardized)
    beta: float = 0.0   # Block-Counter potential (standardized)
    mu: float = 0.0     # General rally-balance drift (covers transition/errors/no-boxscore)
    matches_total: int = 0
    matches_season: int = 0


class _CausalRunningStandardizer:
    """Strictly causal exponentially-weighted mean & variance tracker for cross-era boxscores."""

    def __init__(self, prior_mean: float, prior_std: float, decay: float = 0.996) -> None:
        self.mean = float(prior_mean)
        self.var = float(prior_std * prior_std)
        self.decay = float(decay)
        self.n = 0

    def standardize(self, x: float) -> float:
        std = math.sqrt(max(self.var, 1e-6))
        z = (x - self.mean) / std
        return max(min(z, 3.5), -3.5)

    def update(self, x: float) -> None:
        self.n += 1
        alpha = max(1.0 - self.decay, 1.0 / (self.n + 30.0))
        diff = x - self.mean
        self.mean += alpha * diff
        self.var = (1.0 - alpha) * self.var + alpha * (diff * diff)


class VortexRallyEquilibrium(NovelVolleyballModel):
    name = "vortex_rally_equilibrium"

    def __init__(
        self,
        base_sideout_prob: float = 0.655,
        home_venue_logit: float = 0.022,
        covid_venue_mult: float = 0.30,
        gamma_serve_vs_rec: float = 0.55,
        kappa_vuln: float = 0.06,
        kappa_synergy: float = 0.035,
        w_phi: float = 0.042,
        w_beta: float = 0.026,
        w_rec_q: float = 0.032,
        w_mu: float = 0.145,
        lr_phase: float = 0.085,
        lr_mu: float = 0.115,
        opp_adjust_strength: float = 0.40,
        season_carryover: float = 0.68,
        base_dispersion: float = 0.24,
    ) -> None:
        super().__init__()
        self.theta_0 = logit(base_sideout_prob)
        self.home_venue_logit = float(home_venue_logit)
        self.covid_venue_mult = float(covid_venue_mult)
        self.gamma_serve_vs_rec = float(gamma_serve_vs_rec)
        self.kappa_vuln = float(kappa_vuln)
        self.kappa_synergy = float(kappa_synergy)
        self.w_phi = float(w_phi)
        self.w_beta = float(w_beta)
        self.w_rec_q = float(w_rec_q)
        self.w_mu = float(w_mu)
        self.lr_phase = float(lr_phase)
        self.lr_mu = float(lr_mu)
        self.opp_adjust_strength = float(opp_adjust_strength)
        self.season_carryover = float(season_carryover)
        self.base_dispersion = float(base_dispersion)

        self.clubs: Dict[str, _ClubPhaseState] = {}
        # Causal cross-era standardizers initialized with PlusLiga physical priors
        self.std_serve = _CausalRunningStandardizer(prior_mean=-0.015, prior_std=0.055)
        self.std_rec = _CausalRunningStandardizer(prior_mean=0.28, prior_std=0.11)
        self.std_att = _CausalRunningStandardizer(prior_mean=0.31, prior_std=0.10)
        self.std_blk = _CausalRunningStandardizer(prior_mean=0.14, prior_std=0.06)

    def _get_club(self, club_id: str) -> _ClubPhaseState:
        cid = str(club_id)
        if cid not in self.clubs:
            self.clubs[cid] = _ClubPhaseState()
        return self.clubs[cid]

    def on_new_season(self, new_season: str, season_meta: Optional[Dict[str, Any]] = None) -> None:
        g = self.season_carryover
        for st in self.clubs.values():
            st.sigma *= g
            st.rho *= g
            st.phi *= g
            st.beta *= g
            st.mu *= g
            st.matches_season = 0

    def _coupled_sideout_probs(
        self,
        h: _ClubPhaseState,
        a: _ClubPhaseState,
        venue_logit: float,
    ) -> Tuple[float, float, float, float]:
        """Compute non-linear coupled (p_SO^H, p_SO^A) and reception quality diagnostics."""
        # Home receiving Away's serve
        vuln_h = max(0.0, a.sigma - h.rho)
        q_rec_h = h.rho - self.gamma_serve_vs_rec * a.sigma - self.kappa_vuln * (vuln_h * vuln_h)

        # Away receiving Home's serve
        vuln_a = max(0.0, h.sigma - a.rho)
        q_rec_a = a.rho - self.gamma_serve_vs_rec * h.sigma - self.kappa_vuln * (vuln_a * vuln_a)

        logit_so_h = (
            self.theta_0
            + venue_logit
            + self.w_phi * h.phi
            - self.w_beta * a.beta
            + self.w_rec_q * q_rec_h
            + self.kappa_synergy * math.tanh(q_rec_h) * h.phi
            + self.w_mu * (h.mu - a.mu)
        )
        logit_so_a = (
            self.theta_0
            - venue_logit
            + self.w_phi * a.phi
            - self.w_beta * h.beta
            + self.w_rec_q * q_rec_a
            + self.kappa_synergy * math.tanh(q_rec_a) * a.phi
            + self.w_mu * (a.mu - h.mu)
        )

        # Keep sideout probabilities in physically plausible volleyball bounds [0.42, 0.85]
        p_so_h = min(max(sigmoid(logit_so_h), 0.42), 0.85)
        p_so_a = min(max(sigmoid(logit_so_a), 0.42), 0.85)
        return p_so_h, p_so_a, q_rec_h, q_rec_a

    def predict(self, match: Dict[str, Any]) -> Dict[str, Any]:
        self.maybe_transition_season(str(match.get("season", "")))
        h = self._get_club(match["home_club_id"])
        a = self._get_club(match["away_club_id"])

        if is_neutral_match(match):
            venue_logit = 0.0
        elif safe_bool(match.get("is_covid_empty_arena"), False):
            venue_logit = self.home_venue_logit * self.covid_venue_mult
        else:
            venue_logit = self.home_venue_logit

        p_so_h, p_so_a, q_rec_h, q_rec_a = self._coupled_sideout_probs(h, a, venue_logit)

        # Early-season epistemic dispersion widening (strictly causal)
        min_s = min(h.matches_season, a.matches_season)
        epistemic_boost = 0.06 * math.exp(-min_s / 4.0)
        disp = self.base_dispersion + epistemic_boost

        res = solve_bo5_markov_chain(p_so_h, p_so_a, match_dispersion=disp)
        return {
            "p_home": res["p_home"],
            "set_probs": res["set_probs"],
            "diagnostics": {
                "p_so_home": round(p_so_h, 4),
                "p_so_away": round(p_so_a, 4),
                "q_rec_home": round(q_rec_h, 4),
                "q_rec_away": round(q_rec_a, 4),
                "mu_diff": round(h.mu - a.mu, 4),
                "dispersion": round(disp, 4),
            },
        }

    @staticmethod
    def _extract_phase_metrics(
        team_stats: Any,
        opp_stats: Any,
        total_sets: int,
    ) -> Optional[Tuple[float, float, float, float]]:
        if not isinstance(team_stats, dict) or not isinstance(opp_stats, dict):
            return None

        srv_tot = safe_float(team_stats.get("serve_total"))
        srv_ace = safe_float(team_stats.get("serve_aces"), 0.0)
        srv_err = safe_float(team_stats.get("serve_errors"), 0.0)

        rec_tot = safe_float(team_stats.get("reception_total"))
        rec_err = safe_float(team_stats.get("reception_errors"), 0.0)
        rec_pos = safe_float(team_stats.get("reception_pos_pct"))
        rec_prf = safe_float(team_stats.get("reception_perf_pct"))

        att_tot = safe_float(team_stats.get("attack_total"))
        att_pts = safe_float(team_stats.get("attack_points"))
        att_err = safe_float(team_stats.get("attack_errors"), 0.0)
        att_blk = safe_float(team_stats.get("attack_blocked"), 0.0)
        att_eff = safe_float(team_stats.get("attack_eff_pct"))

        blk_pts = safe_float(team_stats.get("block_points"))
        blk_tch = safe_float(team_stats.get("block_touches"), 0.0)
        opp_att_tot = safe_float(opp_stats.get("attack_total"))

        if srv_tot is None or srv_tot < 20 or rec_tot is None or rec_tot < 20:
            return None
        if att_tot is None or att_tot < 20 or blk_pts is None:
            return None

        # 1. Serve-Pressure: aces minus weighted serve errors per serve
        m_serve = (srv_ace - 0.35 * srv_err) / srv_tot

        # 2. Reception-Shield: blended pos/perf rate minus heavy error penalty
        if rec_pos is not None and rec_prf is not None:
            m_rec = 0.5 * (rec_pos / 100.0) + 0.5 * (rec_prf / 100.0) - 1.5 * (rec_err / rec_tot)
        elif rec_pos is not None:
            m_rec = (rec_pos / 100.0) - 1.5 * (rec_err / rec_tot)
        else:
            m_rec = 0.30 - 1.8 * (rec_err / rec_tot)

        # 3. Sideout-Conversion (attack efficiency)
        if att_pts is not None:
            m_att = (att_pts - att_err - att_blk) / att_tot
        elif att_eff is not None:
            m_att = att_eff / 100.0
        else:
            return None

        # 4. Block-Counter per opponent attack (or per set fallback)
        if opp_att_tot is not None and opp_att_tot >= 20:
            m_blk = (blk_pts + 0.25 * (blk_tch or 0.0)) / opp_att_tot
        else:
            m_blk = (blk_pts + 0.25 * (blk_tch or 0.0)) / max(float(total_sets) * 25.0, 75.0)

        return m_serve, m_rec, m_att, m_blk

    def update(self, match: Dict[str, Any]) -> None:
        self.maybe_transition_season(str(match.get("season", "")))
        h = self._get_club(match["home_club_id"])
        a = self._get_club(match["away_club_id"])

        hs = safe_float(match.get("home_sets"))
        as_ = safe_float(match.get("away_sets"))
        if hs is None or as_ is None:
            return
        hs_i, as_i = int(round(hs)), int(round(as_))
        tot_sets = max(hs_i + as_i, 3)

        # Compute pre-update prediction for surprise calculation
        if is_neutral_match(match):
            venue_logit = 0.0
        elif safe_bool(match.get("is_covid_empty_arena"), False):
            venue_logit = self.home_venue_logit * self.covid_venue_mult
        else:
            venue_logit = self.home_venue_logit
        p_so_h, p_so_a, _, _ = self._coupled_sideout_probs(h, a, venue_logit)

        # Expected equilibrium point share from (p_so_h, p_so_a):
        # In rally scoring, stationary probability of Home scoring a point is:
        #   pi_H = p_SO^H / (p_SO^H + p_SO^A)   (Wait: stationary server fraction!)
        # Actually, Home serves a fraction p_SO^H / (p_SO^H + p_SO^A) of rallies?
        # Let's verify: H loses serve at rate p_SO^A, A loses serve at rate p_SO^H.
        # So H serves fraction pi_srv_H = p_SO^H / (p_SO^H + p_SO^A).
        # Expected H points per rally = pi_srv_H*(1 - p_SO^A) + (1 - pi_srv_H)*p_SO^H
        #   = p_SO^H * (1 - p_SO^A + p_SO^A) / (p_SO^H + p_SO^A) = p_SO^H / (p_SO^H + p_SO^A)!
        # Exact mathematical identity of rally-scoring volleyball!
        exp_pt_share = p_so_h / (p_so_h + p_so_a)

        # Observed rally balance combining small-point share (when available) & set share
        obs_pt_share = extract_point_share(match)
        obs_set_share = hs_i / float(tot_sets)
        # Convert set share into point-share equivalent centered at 0.5 (empirical slope ~0.16)
        set_equiv_pt = 0.5 + 0.16 * (obs_set_share - 0.5)
        if obs_pt_share is not None:
            obs_balance = 0.65 * obs_pt_share + 0.35 * set_equiv_pt
        else:
            obs_balance = set_equiv_pt

        # Update general rally-balance drift mu (higher learning rate for early-season/new clubs)
        h_boost = 1.0 + 0.75 * math.exp(-h.matches_season / 4.0)
        a_boost = 1.0 + 0.75 * math.exp(-a.matches_season / 4.0)
        bal_err = max(min(obs_balance - exp_pt_share, 0.18), -0.18)
        # Scale bal_err (~0.04 typical) into unit-order mu steps
        delta_mu = 6.5 * bal_err
        h.mu = max(min(h.mu + self.lr_mu * h_boost * delta_mu, 2.5), -2.5)
        a.mu = max(min(a.mu - self.lr_mu * a_boost * delta_mu, 2.5), -2.5)

        # Update 4D phase states from boxscores when valid
        box_valid = safe_bool(match.get("boxscore_valid"), True)
        h_m = self._extract_phase_metrics(match.get("home_stats"), match.get("away_stats"), tot_sets) if box_valid else None
        a_m = self._extract_phase_metrics(match.get("away_stats"), match.get("home_stats"), tot_sets) if box_valid else None

        if h_m is not None and a_m is not None:
            # Standardize strictly BEFORE updating running standardizers
            zh_s, zh_r, zh_a, zh_b = (
                self.std_serve.standardize(h_m[0]),
                self.std_rec.standardize(h_m[1]),
                self.std_att.standardize(h_m[2]),
                self.std_blk.standardize(h_m[3]),
            )
            za_s, za_r, za_a, za_b = (
                self.std_serve.standardize(a_m[0]),
                self.std_rec.standardize(a_m[1]),
                self.std_att.standardize(a_m[2]),
                self.std_blk.standardize(a_m[3]),
            )

            # Opponent-adjusted residual updates
            oa = self.opp_adjust_strength
            lh = self.lr_phase * h_boost
            la = self.lr_phase * a_boost

            # Snapshot pre-update opponent phases
            h_s0, h_r0, h_p0, h_b0 = h.sigma, h.rho, h.phi, h.beta
            a_s0, a_r0, a_p0, a_b0 = a.sigma, a.rho, a.phi, a.beta

            h.sigma += lh * (zh_s - (h_s0 - oa * a_r0))
            h.rho += lh * (zh_r - (h_r0 - oa * a_s0))
            h.phi += lh * (zh_a - (h_p0 - oa * a_b0))
            h.beta += lh * (zh_b - (h_b0 - oa * a_p0))

            a.sigma += la * (za_s - (a_s0 - oa * h_r0))
            a.rho += la * (za_r - (a_r0 - oa * h_s0))
            a.phi += la * (za_a - (a_p0 - oa * h_b0))
            a.beta += la * (za_b - (a_b0 - oa * h_p0))

            # Update causal standardizers AFTER processing match
            for m_vec in (h_m, a_m):
                self.std_serve.update(m_vec[0])
                self.std_rec.update(m_vec[1])
                self.std_att.update(m_vec[2])
                self.std_blk.update(m_vec[3])
        else:
            # Graceful no-boxscore phase drift: gently nudge phases along rally surprise
            nudge = 0.25 * self.lr_phase * delta_mu
            h.phi += nudge * h_boost
            h.sigma += 0.5 * nudge * h_boost
            a.phi -= nudge * a_boost
            a.sigma -= 0.5 * nudge * a_boost

        # Clamp phase potentials for numerical stability
        for st in (h, a):
            st.sigma = max(min(st.sigma, 2.5), -2.5)
            st.rho = max(min(st.rho, 2.5), -2.5)
            st.phi = max(min(st.phi, 2.5), -2.5)
            st.beta = max(min(st.beta, 2.5), -2.5)
            st.matches_total += 1
            st.matches_season += 1
