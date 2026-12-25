"""
VolleyHodgeField — Combinatorial Hodge Decomposition on the Time-Decayed
Volleyball Match Flow Graph + Spectral Effective Resistance + Absorbing Rally Markov Chain.

100% Original First-Principles Mathematics (ZERO Elo, ZERO Glicko, ZERO Bradley-Terry,
ZERO Poisson, ZERO sklearn/ML, ZERO data leakage):

1. Exact Volleyball Small-Point Gradient Identity:
   In an absorbing rally Markov chain with sideout probabilities (p_SO^H, p_SO^A),
   the stationary rally-point share satisfies:
       s_H = p_SO^H / (p_SO^H + p_SO^A)   ==>   logit(s_H) = ln(p_SO^H) - ln(p_SO^A)
   Thus small-point log-odds is physically a discrete gradient potential difference!

2. Time-Decayed Multi-Timescale Directed Match Flow Graph G_t = (V_t, E_t, W_t, F_t):
   Maintains pairwise directed club encounters with dual-timescale exponential memory
   (fast in-season wave + slower structural anchor) and causal offseason decay.
   Venue-neutral, rest-adjusted edge flows f_{uv} are constructed from small-point
   log-odds blended with set-margin dominance minus pre-match arena & fatigue potentials.

3. Exact Combinatorial Hodge Decomposition (cached ONCE per match day):
   Solves the regularized weighted graph Laplacian system on the active club graph
   (N <= 32, solved in < 0.03 ms via exact dense linear algebra):
       (L_t + lambda * I) phi_t = div(F_t) + lambda * phi_prior
       G_t = (L_t + lambda * I)^{-1}
   Yielding three orthogonal physical observables:
     - Global Gradient Potential (phi_t): multi-hop transitive club strength across
       ALL indirect league paths (A -> B -> C -> D) simultaneously, eliminating
       myopic 2-team online update lag.
     - Local Hodge Curl & Triangle Non-Transitivity:
         r_{uv} = F_{uv} - (phi_u - phi_v)
         curl(u, v, k) = F_{uv} + F_{vk} + F_{ku} = r_{uv} + r_{vk} + r_{ku}
       Captures persistent stylistic matchup anomalies and non-transitive
       rock-paper-scissors cycles around (u, v), which physically widen match-day
       dispersion (higher upset & 5-set probability).
     - Spectral Effective Resistance:
         R_eff(u, v) = (e_u - e_v)^T G_t (e_u - e_v) = G_{uu} + G_{vv} - 2 G_{uv}
       Exact electrical-network epistemic uncertainty between u and v, automatically
       widening dispersion for newcomers, early-season matches, or schedule-separated
       opponents.

4. Adaptive Home-Arena Potential + Short-Rest (<= 3d) & Prev-5-Set Hangover:
   Causal global + shrunk club-specific arena potential (zero on neutral venues,
   0.25x on COVID empty arenas) and short-rest / 5-set physiological hangover shift.

5. Strictly Causal Day-Batched 1D Thermodynamic Temperature beta_t + Exact Coherent
   6-Way Bo5 Set-Score Distribution via 5-point Gauss-Hermite Absorbing Rally Markov Chain.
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
_LN2: float = math.log(2.0)


@dataclass
class _EdgeAccumulator:
    """
    Time-decayed dual-timescale antisymmetric edge flow accumulator for canonical
    unordered club pair (u, v) with u < v.

    Positive flow denotes u dominating v in venue-neutral, rest-adjusted point-share
    log-odds units.
    """

    w_fast: float = 0.0
    wf_fast: float = 0.0
    wf2_fast: float = 0.0

    w_slow: float = 0.0
    wf_slow: float = 0.0
    wf2_slow: float = 0.0


@dataclass
class _ClubMetaState:
    """Strictly causal per-club arena, fatigue, and promotion metadata."""

    arena_resid: float = 0.0
    arena_obs: float = 0.0
    last_match_date: Optional[date] = None
    last_match_sets: int = 0
    matches_total: int = 0
    matches_season: int = 0
    first_season_idx: int = 0


@dataclass
class _HodgeDayCache:
    """Cached Combinatorial Hodge Decomposition for a single match day."""

    date_key: Optional[str]
    graph_version: int
    club_to_idx: Dict[str, int]
    phi: np.ndarray                  # shape (N,) gradient potential
    green: np.ndarray                # shape (N, N) = (L + lam*I)^{-1}
    edge_w: Dict[Tuple[int, int], float]   # canonical (i < j) -> combined weight
    edge_f: Dict[Tuple[int, int], float]   # canonical (i < j) -> mean flow i -> j
    edge_r: Dict[Tuple[int, int], float]   # canonical (i < j) -> Hodge residual r_{ij}
    edge_var: Dict[Tuple[int, int], float] # canonical (i < j) -> within-edge flow variance
    node_curl_energy: np.ndarray     # shape (N,) weighted mean r_{uk}^2 per node
    neighbors: List[List[int]]       # adjacency list per node index


def _integrate_bo5_from_node_logits(
    l25_nodes: Tuple[float, ...],
    l15_nodes: Tuple[float, ...],
    delta_shift: float = 0.0,
    hysteresis_logit: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """
    Exact O(1) 6-way Bo5 integration across 5 precomputed Gauss-Hermite Markov node
    set-logits (zero extra 25x25 DP calls).
    Returns (p_home, probs_6way) ordered as ("3:0", "3:1", "3:2", "2:3", "1:3", "0:3").
    """
    acc = np.zeros(6, dtype=np.float64)
    use_hyst = abs(hysteresis_logit) >= 1e-9
    tb_shift = _TB_LOGIT_SCALE * delta_shift

    for k in range(5):
        w_k = _GH5_W[k]
        l25 = l25_nodes[k] + delta_shift
        l15 = l15_nodes[k] + tb_shift
        p25 = sigmoid(l25)
        p15 = sigmoid(l15)

        if not use_hyst:
            q25 = 1.0 - p25
            p25_2 = p25 * p25
            q25_2 = q25 * q25
            p_3_0 = p25_2 * p25
            p_3_1 = 3.0 * p_3_0 * q25
            p_2_2 = 6.0 * p25_2 * q25_2
            p_3_2 = p_2_2 * p15
            p_2_3 = p_2_2 * (1.0 - p15)
            p_1_3 = 3.0 * q25_2 * q25 * p25
            p_0_3 = q25_2 * q25
            acc[0] += w_k * p_3_0
            acc[1] += w_k * p_3_1
            acc[2] += w_k * p_3_2
            acc[3] += w_k * p_2_3
            acc[4] += w_k * p_1_3
            acc[5] += w_k * p_0_3
        else:
            p25_pos = sigmoid(l25 + hysteresis_logit)
            p25_neg = sigmoid(l25 - hysteresis_logit)
            p15_pos = sigmoid(l15 + 0.5 * hysteresis_logit)
            p15_neg = sigmoid(l15 - 0.5 * hysteresis_logit)

            q25 = 1.0 - p25
            q25_pos = 1.0 - p25_pos
            q25_neg = 1.0 - p25_neg

            # Set 1 -> Set 2
            s20p = p25 * p25_pos
            s11n = p25 * q25_pos
            s11p = q25 * p25_neg
            s02n = q25 * q25_neg

            # Set 2 -> Set 3
            p_3_0 = s20p * p25_pos
            s21n = s20p * q25_pos
            s21p = s11p * p25_pos + s11n * p25_neg
            s12n = s11p * q25_pos + s11n * q25_neg
            s12p = s02n * p25_neg
            p_0_3 = s02n * q25_neg

            # Set 3 -> Set 4
            p_3_1 = s21p * p25_pos + s21n * p25_neg
            s22n = s21p * q25_pos + s21n * q25_neg
            s22p = s12p * p25_pos + s12n * p25_neg
            p_1_3 = s12p * q25_pos + s12n * q25_neg

            # Set 4 -> Set 5 (Tie-Break)
            p_3_2 = s22p * p15_pos + s22n * p15_neg
            p_2_3 = s22p * (1.0 - p15_pos) + s22n * (1.0 - p15_neg)

            acc[0] += w_k * p_3_0
            acc[1] += w_k * p_3_1
            acc[2] += w_k * p_3_2
            acc[3] += w_k * p_2_3
            acc[4] += w_k * p_1_3
            acc[5] += w_k * p_0_3

    acc = np.clip(acc, 1e-6, 1.0)
    acc /= float(acc.sum())
    p_home = float(acc[0] + acc[1] + acc[2])
    p_home = min(max(p_home, 1e-5), 1.0 - 1e-5)
    return p_home, acc


class VolleyHodgeField(NovelVolleyballModel):
    """
    Combinatorial Hodge Decomposition & Spectral Effective Resistance Model
    for Volleyball Match Prediction.
    """

    name: str = "volley_hodge_field"

    def __init__(
        self,
        # Multi-timescale graph memory (half-lives in days & offseason decay — Hodge_v2c_full)
        half_life_fast: float = 95.0,
        half_life_slow: float = 240.0,
        offseason_decay_fast: float = 0.45,
        offseason_decay_slow: float = 0.65,
        slow_layer_weight: float = 0.75,
        # Hodge Laplacian regularization & promoted-club prior
        laplacian_ridge: float = 1.15,
        promoted_prior: float = -0.070,
        # Edge flow construction (small-point log-odds + set-margin blend)
        set_margin_blend: float = 0.24,
        set_margin_scale: float = 0.30,
        win_nudge: float = 0.030,
        flow_huber_cap: float = 0.42,
        playoff_edge_boost: float = 1.15,
        # Local Hodge curl & non-transitivity parameters
        curl_direct_shrink: float = 2.20,
        curl_direct_weight: float = 0.0,
        curl_node_reg: float = 1.20,
        curl_tri_reg: float = 0.60,
        # Volleyball sideout Markov mapping & dynamic dispersion
        base_sideout_prob: float = 0.655,
        potential_to_sideout_scale: float = 1.45,
        sigma_base: float = 0.165,
        c_resistance: float = 0.042,
        c_curl_disp: float = 0.38,
        c_edge_var_disp: float = 0.25,
        hysteresis_logit: float = 0.055,
        # Adaptive Home-Arena Potential
        init_home_arena: float = 0.036,
        home_global_lr: float = 0.012,
        home_club_lr: float = 0.065,
        home_club_shrink: float = 4.5,
        home_club_cap: float = 0.032,
        covid_arena_mult: float = 0.25,
        # Short-rest (<= 3d) & prev-5-set hangover
        short_rest_coeff: float = 0.018,
        five_set_hangover_coeff: float = 0.014,
        fatigue_tiebreak_coeff: float = 0.22,
        # Strictly causal day-batched 1D thermodynamic temperature beta_t (uncapped v2)
        temp_prior_reg: float = 14.0,
        temp_hess_decay: float = 0.992,
        temp_min: float = 0.55,
        temp_max: float = 3.0,
        temp_lr_damp: float = 0.55,
        use_winsor_setscores: bool = True,
    ) -> None:
        super().__init__()

        self.half_life_fast = float(half_life_fast)
        self.half_life_slow = float(half_life_slow)
        self.offseason_decay_fast = float(offseason_decay_fast)
        self.offseason_decay_slow = float(offseason_decay_slow)
        self.slow_layer_weight = float(slow_layer_weight)

        self.laplacian_ridge = float(laplacian_ridge)
        self.promoted_prior = float(promoted_prior)

        self.set_margin_blend = float(set_margin_blend)
        self.set_margin_scale = float(set_margin_scale)
        self.win_nudge = float(win_nudge)
        self.flow_huber_cap = float(flow_huber_cap)
        self.playoff_edge_boost = float(playoff_edge_boost)

        self.curl_direct_shrink = float(curl_direct_shrink)
        self.curl_direct_weight = float(curl_direct_weight)
        self.curl_node_reg = float(curl_node_reg)
        self.curl_tri_reg = float(curl_tri_reg)

        self.theta_0 = logit(base_sideout_prob, eps=1e-4)
        self.potential_to_sideout_scale = float(potential_to_sideout_scale)
        self.sigma_base = float(sigma_base)
        self.c_resistance = float(c_resistance)
        self.c_curl_disp = float(c_curl_disp)
        self.c_edge_var_disp = float(c_edge_var_disp)
        self.hysteresis_logit = float(hysteresis_logit)

        self.home_global = float(init_home_arena)
        self.home_global_lr = float(home_global_lr)
        self.home_club_lr = float(home_club_lr)
        self.home_club_shrink = float(home_club_shrink)
        self.home_club_cap = float(home_club_cap)
        self.covid_arena_mult = float(covid_arena_mult)

        self.short_rest_coeff = float(short_rest_coeff)
        self.five_set_hangover_coeff = float(five_set_hangover_coeff)
        self.fatigue_tiebreak_coeff = float(fatigue_tiebreak_coeff)

        self.temp_prior_reg = float(temp_prior_reg)
        self.temp_hess_decay = float(temp_hess_decay)
        self.temp_min = float(temp_min)
        self.temp_max = float(temp_max)
        self.temp_lr_damp = float(temp_lr_damp)
        self.use_winsor_setscores = bool(use_winsor_setscores)

        # Graph state
        self._edges: Dict[Tuple[str, str], _EdgeAccumulator] = {}
        self._clubs: Dict[str, _ClubMetaState] = {}
        self._last_graph_date: Optional[date] = None
        self._graph_version: int = 0
        self._season_index: int = 0

        # Per-day Hodge decomposition cache
        self._hodge_cache: Optional[_HodgeDayCache] = None

        # Pre-match prediction cache for current day (used strictly in Pass 2 update)
        self._day_pred_cache_date: Optional[str] = None
        self._day_pred_cache: Dict[str, Tuple[float, float, float, float]] = {}

        # Strictly causal day-batched 1D thermodynamic temperature state
        self.beta_temp: float = 1.0
        self._temp_hess_acc: float = 0.0
        self._pending_temp_date: Optional[str] = None
        self._pending_temp_obs: List[Tuple[float, float]] = []

        # Strictly causal day-batched home-arena residual buffer
        self._pending_arena_date: Optional[str] = None
        self._pending_arena_obs: List[Tuple[str, float]] = []

    # ------------------------------------------------------------------
    # Causal Season Transition & Time Decay
    # ------------------------------------------------------------------
    def on_new_season(self, new_season: str, season_meta: Optional[Dict[str, Any]] = None) -> None:
        self._season_index += 1

        # Apply offseason decay to all pairwise graph edges
        prune_keys: List[Tuple[str, str]] = []
        gf = self.offseason_decay_fast
        gs = self.offseason_decay_slow
        for key, acc in self._edges.items():
            acc.w_fast *= gf
            acc.wf_fast *= gf
            acc.wf2_fast *= gf
            acc.w_slow *= gs
            acc.wf_slow *= gs
            acc.wf2_slow *= gs
            if (acc.w_fast + self.slow_layer_weight * acc.w_slow) < 1e-5:
                prune_keys.append(key)
        for key in prune_keys:
            del self._edges[key]

        # Reset per-season match counters & fatigue/rest; mildly mean-revert club arena residuals
        for st in self._clubs.values():
            st.matches_season = 0
            st.last_match_date = None
            st.last_match_sets = 0
            st.arena_resid *= 0.72
            st.arena_obs *= 0.72

        self._graph_version += 1
        self._hodge_cache = None

    def _decay_graph_to_date(self, cur_date: Optional[date]) -> None:
        """Advance all time-decayed graph edge accumulators causally to cur_date."""
        if cur_date is None:
            return
        if self._last_graph_date is None:
            self._last_graph_date = cur_date
            return

        dt_days = (cur_date - self._last_graph_date).days
        if dt_days <= 0:
            return

        df = math.exp(-_LN2 * dt_days / self.half_life_fast)
        ds = math.exp(-_LN2 * dt_days / self.half_life_slow)

        prune_keys: List[Tuple[str, str]] = []
        for key, acc in self._edges.items():
            acc.w_fast *= df
            acc.wf_fast *= df
            acc.wf2_fast *= df
            acc.w_slow *= ds
            acc.wf_slow *= ds
            acc.wf2_slow *= ds
            if (acc.w_fast + self.slow_layer_weight * acc.w_slow) < 1e-5:
                prune_keys.append(key)
        for key in prune_keys:
            del self._edges[key]

        self._last_graph_date = cur_date
        self._graph_version += 1
        self._hodge_cache = None

    def _get_club(self, club_id: str) -> _ClubMetaState:
        cid = str(club_id)
        st = self._clubs.get(cid)
        if st is None:
            st = _ClubMetaState(first_season_idx=self._season_index)
            self._clubs[cid] = st
        return st

    def _club_prior(self, club_id: str) -> float:
        """
        Causal prior potential for a club in the grounded Laplacian:
          - Established clubs: 0.0 (league mean)
          - Promoted newcomers (first observed in season_index >= 1): negative prior
            that smoothly washes out as their graph degree grows.
        """
        st = self._clubs.get(str(club_id))
        if st is None:
            return self.promoted_prior if self._season_index >= 1 else 0.0
        if st.first_season_idx >= 1 and st.matches_total < 15:
            # Smoothly transition prior toward 0 as promoted club establishes itself
            return self.promoted_prior * (1.0 - st.matches_total / 15.0)
        return 0.0

    # ------------------------------------------------------------------
    # Strictly Causal Day-Batched Calibration & Arena Flush
    # ------------------------------------------------------------------
    def _flush_day_buffers_if_new_date(self, date_key: Optional[str]) -> None:
        """
        Flush strictly prior match-day observations into:
          1. 1D Thermodynamic Temperature beta_t (damped Newton-Raphson)
          2. Adaptive Global & Club Home-Arena Potential
        Guaranteed zero same-day and zero future leakage.
        """
        if date_key is None:
            return

        # 1. Flush temperature buffer (v2 fix: removes broken per-day prior_grad that pinned beta_temp~1.02)
        if self._pending_temp_obs and self._pending_temp_date is not None and date_key != self._pending_temp_date:
            g_day = 0.0
            h_day = 0.0
            beta = self.beta_temp
            for z_raw, y_home in self._pending_temp_obs:
                p = sigmoid(beta * z_raw)
                g_day += (y_home - p) * z_raw
                h_day += p * (1.0 - p) * (z_raw * z_raw)

            n_obs = len(self._pending_temp_obs)
            self._temp_hess_acc = (self.temp_hess_decay ** n_obs) * self._temp_hess_acc + h_day
            denom = self._temp_hess_acc + self.temp_prior_reg
            step = self.temp_lr_damp * g_day / max(denom, 1.0)
            step = max(min(step, 0.14), -0.14)
            self.beta_temp = min(max(beta + step, self.temp_min), self.temp_max)
            self._pending_temp_obs.clear()
            self._pending_temp_date = None

        # 2. Flush home-arena buffer
        if self._pending_arena_obs and self._pending_arena_date is not None and date_key != self._pending_arena_date:
            for hid, arena_err in self._pending_arena_obs:
                err_c = max(min(arena_err, 0.35), -0.35)
                self.home_global += self.home_global_lr * err_c
                self.home_global = min(max(self.home_global, 0.005), 0.105)

                st = self._get_club(hid)
                st.arena_obs += 1.0
                lr_c = min(self.home_club_lr, 1.0 / (st.arena_obs + 6.0))
                st.arena_resid = (1.0 - lr_c) * st.arena_resid + lr_c * err_c
                st.arena_resid = min(max(st.arena_resid, -self.home_club_cap), self.home_club_cap)
            self._pending_arena_obs.clear()
            self._pending_arena_date = None

    # ------------------------------------------------------------------
    # Exact Combinatorial Hodge Decomposition (Cached Once Per Day)
    # ------------------------------------------------------------------
    def _solve_hodge_field(self, date_key: Optional[str]) -> _HodgeDayCache:
        """
        Solve the exact weighted Combinatorial Hodge Decomposition on the current
        time-decayed club match flow graph:
            (L_t + lam * I) phi_t = div(F_t) + lam * phi_prior
            G_t = (L_t + lam * I)^{-1}
        Cached per (date_key, graph_version) so it executes ONCE per match day.
        """
        if (
            self._hodge_cache is not None
            and self._hodge_cache.date_key == date_key
            and self._hodge_cache.graph_version == self._graph_version
        ):
            return self._hodge_cache

        # Collect active nodes participating in at least one positive-weight edge
        active_set = set()
        combined_edges: List[Tuple[str, str, float, float, float]] = []
        eta = self.slow_layer_weight

        for (u, v), acc in self._edges.items():
            w = acc.w_fast + eta * acc.w_slow
            if w <= 1e-6:
                continue
            wf = acc.wf_fast + eta * acc.wf_slow
            wf2 = acc.wf2_fast + eta * acc.wf2_slow
            f_mean = wf / w
            # Non-negative within-edge flow variance
            f_var = max(0.0, (wf2 / w) - (f_mean * f_mean))
            active_set.add(u)
            active_set.add(v)
            combined_edges.append((u, v, w, f_mean, f_var))

        nodes = sorted(active_set)
        n = len(nodes)
        club_to_idx = {c: i for i, c in enumerate(nodes)}

        if n == 0:
            cache = _HodgeDayCache(
                date_key=date_key,
                graph_version=self._graph_version,
                club_to_idx={},
                phi=np.zeros(0, dtype=np.float64),
                green=np.zeros((0, 0), dtype=np.float64),
                edge_w={},
                edge_f={},
                edge_r={},
                edge_var={},
                node_curl_energy=np.zeros(0, dtype=np.float64),
                neighbors=[],
            )
            self._hodge_cache = cache
            return cache

        lam = self.laplacian_ridge
        L = np.zeros((n, n), dtype=np.float64)
        div_f = np.zeros(n, dtype=np.float64)
        prior_vec = np.array([self._club_prior(c) for c in nodes], dtype=np.float64)

        edge_w: Dict[Tuple[int, int], float] = {}
        edge_f: Dict[Tuple[int, int], float] = {}
        edge_var: Dict[Tuple[int, int], float] = {}
        neighbors: List[List[int]] = [[] for _ in range(n)]

        for u, v, w, f_mean, f_var in combined_edges:
            iu = club_to_idx[u]
            iv = club_to_idx[v]
            if iu > iv:
                iu, iv = iv, iu
                f_mean = -f_mean

            L[iu, iu] += w
            L[iv, iv] += w
            L[iu, iv] -= w
            L[iv, iu] -= w

            wf = w * f_mean
            div_f[iu] += wf
            div_f[iv] -= wf

            edge_w[(iu, iv)] = w
            edge_f[(iu, iv)] = f_mean
            edge_var[(iu, iv)] = f_var
            neighbors[iu].append(iv)
            neighbors[iv].append(iu)

        # Grounded Laplacian A = L + lam * I (strictly SPD)
        A = L.copy()
        A[np.diag_indices(n)] += lam

        # Exact Green's function G = (L + lam * I)^{-1} and Hodge Gradient Potential phi
        rhs = div_f + lam * prior_vec
        eye_n = np.eye(n, dtype=np.float64)
        green = np.linalg.solve(A, eye_n)
        phi = green @ rhs

        # Exact Hodge Residual r_{ij} = F_{ij} - (phi_i - phi_j) and Node Curl Energy
        edge_r: Dict[Tuple[int, int], float] = {}
        node_r2_sum = np.zeros(n, dtype=np.float64)
        node_w_sum = np.zeros(n, dtype=np.float64)

        for (iu, iv), f_mean in edge_f.items():
            w = edge_w[(iu, iv)]
            r_ij = f_mean - float(phi[iu] - phi[iv])
            edge_r[(iu, iv)] = r_ij
            wr2 = w * (r_ij * r_ij)
            node_r2_sum[iu] += wr2
            node_r2_sum[iv] += wr2
            node_w_sum[iu] += w
            node_w_sum[iv] += w

        node_curl_energy = node_r2_sum / (node_w_sum + self.curl_node_reg)

        cache = _HodgeDayCache(
            date_key=date_key,
            graph_version=self._graph_version,
            club_to_idx=club_to_idx,
            phi=phi,
            green=green,
            edge_w=edge_w,
            edge_f=edge_f,
            edge_r=edge_r,
            edge_var=edge_var,
            node_curl_energy=node_curl_energy,
            neighbors=neighbors,
        )
        self._hodge_cache = cache
        return cache

    # ------------------------------------------------------------------
    # Physical Match-Context Observables (Strictly Pre-Match)
    # ------------------------------------------------------------------
    def _home_arena_potential(self, hid: str, match: Dict[str, Any]) -> float:
        if is_neutral_match(match):
            return 0.0
        st = self._clubs.get(str(hid))
        club_eff = 0.0
        if st is not None and st.arena_obs > 0.0:
            shrink = st.arena_obs / (st.arena_obs + self.home_club_shrink)
            club_eff = shrink * st.arena_resid
        base = self.home_global + club_eff
        if safe_bool(match.get("is_covid_empty_arena"), False):
            return self.covid_arena_mult * base
        return base

    def _club_fatigue_load(self, cid: str, m_date: Optional[date]) -> float:
        """
        Short-rest (<= 3 days) and previous 5-set hangover load for a single club.
        Strictly uses only prior completed match date & set count.
        """
        if m_date is None:
            return 0.0
        st = self._clubs.get(str(cid))
        if st is None or st.last_match_date is None:
            return 0.0

        rest_days = (m_date - st.last_match_date).days
        if rest_days <= 0:
            return 0.0

        load = 0.0
        if rest_days <= 3:
            load += self.short_rest_coeff * ((4.0 - rest_days) / 3.0)
        if st.last_match_sets >= 5 and rest_days <= 5:
            load += self.five_set_hangover_coeff * math.exp(-(rest_days - 1.0) / 2.5)
        return load

    def _query_pair_hodge_observables(
        self,
        hid: str,
        aid: str,
        hodge: _HodgeDayCache,
    ) -> Tuple[float, float, float, float, float, float, float]:
        """
        Query all exact Hodge & spectral observables for match (hid vs aid):
          Returns (phi_h, phi_a, curl_direct, tri_curl_energy, total_curl_energy, r_eff, edge_var).
        """
        inv_lam = 1.0 / self.laplacian_ridge
        ih = hodge.club_to_idx.get(hid)
        ia = hodge.club_to_idx.get(aid)

        phi_h = float(hodge.phi[ih]) if ih is not None else self._club_prior(hid)
        phi_a = float(hodge.phi[ia]) if ia is not None else self._club_prior(aid)

        # 1. Exact Spectral Effective Resistance R_eff(u, v) = (e_u - e_v)^T G (e_u - e_v)
        if ih is not None and ia is not None:
            r_eff = float(hodge.green[ih, ih] + hodge.green[ia, ia] - 2.0 * hodge.green[ih, ia])
        elif ih is not None:
            r_eff = float(hodge.green[ih, ih]) + inv_lam
        elif ia is not None:
            r_eff = float(hodge.green[ia, ia]) + inv_lam
        else:
            r_eff = 2.0 * inv_lam
        r_eff = max(r_eff, 0.0)

        # 2. Direct Hodge Curl Residual c_dir(H, A) & Within-Edge Variance
        curl_direct = 0.0
        e_var = 0.0
        w_ha = 0.0
        f_ha = 0.0
        if ih is not None and ia is not None:
            if ih < ia:
                key = (ih, ia)
                sign = 1.0
            else:
                key = (ia, ih)
                sign = -1.0
            if key in hodge.edge_w:
                w_ha = hodge.edge_w[key]
                f_ha = sign * hodge.edge_f[key]
                r_ha = sign * hodge.edge_r[key]
                curl_direct = (w_ha / (w_ha + self.curl_direct_shrink)) * r_ha
                e_var = hodge.edge_var[key]

        # 3. Local Triangle Curl Energy around (H, A):
        #    curl(H, A, k) = F_{HA} + F_{Ak} + F_{kH} = r_{HA} + r_{Ak} + r_{kH}
        #    (gradient part cancels identically: curl(grad(phi)) == 0!)
        tri_num = 0.0
        tri_den = 0.0
        if ih is not None and ia is not None and w_ha > 0.0:
            nbr_h = hodge.neighbors[ih]
            nbr_a_set = set(hodge.neighbors[ia])
            for ik in nbr_h:
                if ik == ia or ik not in nbr_a_set:
                    continue
                # Edge (A -> k)
                if ia < ik:
                    w_ak = hodge.edge_w[(ia, ik)]
                    f_ak = hodge.edge_f[(ia, ik)]
                else:
                    w_ak = hodge.edge_w[(ik, ia)]
                    f_ak = -hodge.edge_f[(ik, ia)]
                # Edge (k -> H)
                if ik < ih:
                    w_kh = hodge.edge_w[(ik, ih)]
                    f_kh = hodge.edge_f[(ik, ih)]
                else:
                    w_kh = hodge.edge_w[(ih, ik)]
                    f_kh = -hodge.edge_f[(ih, ik)]

                w_tri = min(w_ha, w_ak, w_kh)
                c_tri = f_ha + f_ak + f_kh
                tri_num += w_tri * (c_tri * c_tri)
                tri_den += w_tri

        tri_curl_energy = tri_num / (tri_den + self.curl_tri_reg) if tri_den > 0.0 else 0.0

        # Node-level local curl energy (active even before H & A have met directly)
        e_node_h = float(hodge.node_curl_energy[ih]) if ih is not None else 0.025
        e_node_a = float(hodge.node_curl_energy[ia]) if ia is not None else 0.025
        total_curl_energy = 0.5 * (e_node_h + e_node_a) + tri_curl_energy

        return phi_h, phi_a, curl_direct, tri_curl_energy, total_curl_energy, r_eff, e_var

    # ------------------------------------------------------------------
    # Calibrated 6-Way Set-Score Projection (O(1) on 5 Cached GH Nodes)
    # ------------------------------------------------------------------
    def _project_calibrated_set_probs(
        self,
        p_home_cal: float,
        l25_nodes: Tuple[float, ...],
        l15_nodes: Tuple[float, ...],
        probs_raw: np.ndarray,
        p_home_raw: float,
    ) -> np.ndarray:
        """
        Project calibrated p_home_cal back into coherent 6-way Bo5 set probabilities
        via 11-step bisection over the 5 cached Gauss-Hermite Markov node set-logits.
        Guarantees sum(home wins) == p_home_cal to machine precision.
        """
        if abs(p_home_cal - p_home_raw) < 1e-4:
            out = probs_raw.copy()
        else:
            lo, hi = -3.5, 3.5
            best_probs = probs_raw
            for _ in range(13):
                mid = 0.5 * (lo + hi)
                p_mid, probs_mid = _integrate_bo5_from_node_logits(
                    l25_nodes,
                    l15_nodes,
                    delta_shift=mid,
                    hysteresis_logit=self.hysteresis_logit,
                )
                best_probs = probs_mid
                if p_mid < p_home_cal:
                    lo = mid
                else:
                    hi = mid
            out = best_probs.copy()

        # Exact final renormalization so sum(home) == p_home_cal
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
    def predict(self, match: Dict[str, Any]) -> Dict[str, Any]:
        raw_season = match.get("season")
        season = str(raw_season).strip() if raw_season is not None else ""
        if season and season.lower() != "none":
            self.maybe_transition_season(season)

        m_date = parse_match_date(match.get("date"))
        date_key = m_date.isoformat() if m_date is not None else None

        # 1. Strictly causal day-batched flush of prior-day temperature & arena buffers
        self._flush_day_buffers_if_new_date(date_key)

        # 2. Advance time-decayed graph weights to match date
        self._decay_graph_to_date(m_date)

        # 3. Solve (or retrieve cached) exact Combinatorial Hodge Decomposition for this day
        hodge = self._solve_hodge_field(date_key)

        hid = str(match["home_club_id"])
        aid = str(match["away_club_id"])

        (
            phi_h,
            phi_a,
            curl_direct,
            tri_curl_energy,
            total_curl_energy,
            r_eff,
            edge_var,
        ) = self._query_pair_hodge_observables(hid, aid, hodge)

        # 4. Physical venue & short-rest / 5-set fatigue potentials
        h_arena = self._home_arena_potential(hid, match)
        fat_h = self._club_fatigue_load(hid, m_date)
        fat_a = self._club_fatigue_load(aid, m_date)
        fatigue_shift = fat_a - fat_h

        # 5. Total dominance potential -> Sideout probabilities (exact Markov identity)
        phi_diff = phi_h - phi_a
        delta_phi = (
            phi_diff
            + self.curl_direct_weight * curl_direct
            + h_arena
            + fatigue_shift
        )

        so_shift = self.potential_to_sideout_scale * delta_phi
        p_so_h = min(max(sigmoid(self.theta_0 + so_shift), 0.42), 0.85)
        p_so_a = min(max(sigmoid(self.theta_0 - so_shift), 0.42), 0.85)

        # 6. Dynamic match-day dispersion driven by Spectral Effective Resistance & Curl Energy
        disp_sq = (
            self.sigma_base * self.sigma_base
            + self.c_resistance * r_eff
            + self.c_curl_disp * total_curl_energy
            + self.c_edge_var_disp * edge_var
        )
        disp = min(max(math.sqrt(max(disp_sq, 1e-4)), 0.12), 0.45)

        # Tie-break fatigue amplification (short-rest / prev-5-set bites harder in Set 5)
        tb_clutch = max(min(self.fatigue_tiebreak_coeff * (fatigue_shift / max(self.short_rest_coeff, 1e-4)) * 0.15, 0.50), -0.50)

        # 7. Exact Absorbing Rally Markov Chain across 5 Gauss-Hermite nodes
        l_h0 = logit(p_so_h, eps=1e-4)
        l_a0 = logit(p_so_a, eps=1e-4)
        l25_list: List[float] = []
        l15_list: List[float] = []
        for z_k in _GH5_Z:
            shock = disp * z_k
            psh = sigmoid(l_h0 + shock)
            psa = sigmoid(l_a0 - shock)
            p25 = solve_set_markov_chain(psh, psa, target_pts=25)
            p15_raw = solve_set_markov_chain(psh, psa, target_pts=15)
            l25_list.append(logit(p25, eps=1e-5))
            l15_list.append(logit(p15_raw, eps=1e-5) + tb_clutch)

        l25_nodes = tuple(l25_list)
        l15_nodes = tuple(l15_list)
        p_home_raw, probs_raw = _integrate_bo5_from_node_logits(
            l25_nodes,
            l15_nodes,
            delta_shift=0.0,
            hysteresis_logit=self.hysteresis_logit,
        )

        # 8. Strictly causal 1D thermodynamic temperature calibration + coherent 6-way projection
        z_raw = logit(min(max(p_home_raw, 1e-4), 1.0 - 1e-4), eps=1e-6)
        p_home_cal = min(max(sigmoid(self.beta_temp * z_raw), 1e-5), 1.0 - 1e-5)

        probs_cal = self._project_calibrated_set_probs(
            p_home_cal=p_home_cal,
            l25_nodes=l25_nodes,
            l15_nodes=l15_nodes,
            probs_raw=probs_raw,
            p_home_raw=p_home_raw,
        )

        # Cache pre-match observables for Pass 2 update() on this date
        mid = str(match.get("match_id", ""))
        if date_key != self._day_pred_cache_date:
            self._day_pred_cache.clear()
            self._day_pred_cache_date = date_key
        if mid:
            self._day_pred_cache[mid] = (z_raw, h_arena, fatigue_shift, phi_diff)

        return {
            "p_home": float(p_home_cal),
            "set_probs": {k: float(probs_cal[i]) for i, k in enumerate(EXACT_SCORE_KEYS)},
            "diagnostics": {
                "phi_home": round(phi_h, 4),
                "phi_away": round(phi_a, 4),
                "phi_diff": round(phi_diff, 4),
                "curl_direct": round(curl_direct, 4),
                "curl_tri_energy": round(tri_curl_energy, 5),
                "curl_total_energy": round(total_curl_energy, 5),
                "effective_resistance": round(r_eff, 4),
                "home_arena_potential": round(h_arena, 4),
                "fatigue_shift": round(fatigue_shift, 4),
                "dispersion": round(disp, 4),
                "p_so_home": round(p_so_h, 4),
                "p_so_away": round(p_so_a, 4),
                "p_home_raw": round(p_home_raw, 4),
                "beta_temp": round(self.beta_temp, 4),
                "graph_nodes": len(hodge.club_to_idx),
                "graph_edges": len(hodge.edge_w),
            },
        }

    def update(self, match: Dict[str, Any]) -> None:
        raw_season = match.get("season")
        season = str(raw_season).strip() if raw_season is not None else ""
        if season and season.lower() != "none":
            self.maybe_transition_season(season)

        m_date = parse_match_date(match.get("date"))
        date_key = m_date.isoformat() if m_date is not None else None
        self._flush_day_buffers_if_new_date(date_key)
        self._decay_graph_to_date(m_date)

        hid = str(match["home_club_id"])
        aid = str(match["away_club_id"])
        if hid == aid:
            return

        # Determine realized outcome strictly post-match
        hs = safe_float(match.get("home_sets"))
        as_ = safe_float(match.get("away_sets"))
        y_home: Optional[float] = None
        total_sets = 0

        if hs is not None and as_ is not None and hs != as_:
            y_home = 1.0 if hs > as_ else 0.0
            total_sets = int(round(hs + as_))
        else:
            winner = str(match.get("winner") or "").strip().lower()
            if winner in ("home", "h", "1"):
                y_home = 1.0
            elif winner in ("away", "a", "0", "2"):
                y_home = 0.0
            else:
                yh_val = safe_float(match.get("y_home"))
                if yh_val is not None:
                    y_home = 1.0 if yh_val > 0.5 else 0.0

        if y_home is None:
            return

        # Retrieve cached pre-match observables (from Pass 1 on this date)
        mid = str(match.get("match_id", ""))
        cached = self._day_pred_cache.get(mid) if (mid and date_key == self._day_pred_cache_date) else None
        if cached is not None:
            z_raw, h_arena, fatigue_shift, phi_diff = cached
        else:
            # Fallback if update() called standalone without prior predict()
            hodge = self._solve_hodge_field(date_key)
            phi_h, phi_a, _, _, _, _, _ = self._query_pair_hodge_observables(hid, aid, hodge)
            phi_diff = phi_h - phi_a
            h_arena = self._home_arena_potential(hid, match)
            fatigue_shift = self._club_fatigue_load(aid, m_date) - self._club_fatigue_load(hid, m_date)
            z_raw = 0.0

        # 1. Buffer strictly causal 1D temperature observation (flushed on next date)
        if cached is not None and date_key is not None:
            if self._pending_temp_date is None:
                self._pending_temp_date = date_key
            self._pending_temp_obs.append((z_raw, y_home))

        # 2. Construct observed match dominance flow y_raw (in point-share log-odds units)
        s_home = extract_point_share(match)
        if self.use_winsor_setscores:
            ss = extract_set_scores_list(match)
            if len(ss) >= 3:
                w_diff = sum(max(-7.0, min(7.0, float(hp - ap))) for hp, ap in ss) / len(ss)
                s_win = 0.5 + 0.0112 * w_diff
                s_home = (0.60 * s_win + 0.40 * s_home) if s_home is not None else s_win
        if hs is not None and as_ is not None:
            m_home = max(min((hs - as_) / 3.0, 1.0), -1.0)
        else:
            m_home = 0.55 if y_home > 0.5 else -0.55

        set_dom = self.set_margin_scale * m_home
        if s_home is not None:
            pts_dom = logit(s_home, eps=0.02)
            # Smooth Huber-like saturation against extreme garbage-time blowouts
            cap = self.flow_huber_cap
            pts_dom = cap * math.tanh(pts_dom / cap)
            y_raw = (1.0 - self.set_margin_blend) * pts_dom + self.set_margin_blend * set_dom
        else:
            y_raw = set_dom

        y_raw += self.win_nudge * (2.0 * y_home - 1.0)

        # 3. Buffer strictly causal home-arena residual (non-neutral, non-COVID matches only)
        neutral = is_neutral_match(match)
        covid = safe_bool(match.get("is_covid_empty_arena"), False)
        if not neutral and not covid and date_key is not None:
            arena_err = (y_raw - phi_diff - fatigue_shift) - h_arena
            if self._pending_arena_date is None:
                self._pending_arena_date = date_key
            self._pending_arena_obs.append((hid, arena_err))

        # 4. Strip venue & fatigue to obtain pure venue-neutral directed edge flow f_{H -> A}
        f_ha = y_raw - h_arena - fatigue_shift
        obs_weight = self.playoff_edge_boost if is_playoff_match(match) else 1.0

        # Write antisymmetrically into canonical edge (u < v)
        if hid < aid:
            key = (hid, aid)
            f_canon = f_ha
        else:
            key = (aid, hid)
            f_canon = -f_ha

        acc = self._edges.get(key)
        if acc is None:
            acc = _EdgeAccumulator()
            self._edges[key] = acc

        acc.w_fast += obs_weight
        acc.wf_fast += obs_weight * f_canon
        acc.wf2_fast += obs_weight * (f_canon * f_canon)

        acc.w_slow += obs_weight
        acc.wf_slow += obs_weight * f_canon
        acc.wf2_slow += obs_weight * (f_canon * f_canon)

        # 5. Update club metadata (match counts & short-rest / 5-set tracker)
        h_st = self._get_club(hid)
        a_st = self._get_club(aid)
        h_st.matches_total += 1
        h_st.matches_season += 1
        a_st.matches_total += 1
        a_st.matches_season += 1

        if m_date is not None:
            h_st.last_match_date = m_date
            a_st.last_match_date = m_date
            if total_sets >= 3:
                h_st.last_match_sets = total_sets
                a_st.last_match_sets = total_sets

        # Invalidate cached Hodge decomposition for next match day
        self._graph_version += 1
        self._hodge_cache = None
