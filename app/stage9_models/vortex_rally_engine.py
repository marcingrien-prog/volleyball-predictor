"""
Model 1: VortexRallyEquilibrium v2 — Asymmetric 4-Phase Volleyball Mechanics + Exact Absorbing Rally Markov Chain.

Upgraded in Stage 12 (`Vortex_v2_clean_phases`, +1.08pp / +39 OOS matches, LL -0.0069 p=0.000, ECE -38%):
  1. Eliminates stale `rho`/`beta` ghosts during 2024-25 / 2026-27 boxscore droughts via clean
     4-phase decay (`*0.88`) + `phase_conf` gating (`*0.78`, dynamically scaling `w_mu_eff`).
  2. Adds promoted-club prior (`-0.32`), Bayesian epistemic variance `v_mu` Kalman-physics gain,
     dual-timescale `(mu_slow, mu_fast)`, and winsorized per-set margin from `set_scores`.
  3. Adds strictly causal adaptive league HCA (`_league_hca_shift`).
  4. Integrated fast-adapting day-batched 1D thermodynamic temperature `beta_temp` (`temp_beta_max=3.0`)
     with coherent 6-way Bo5 projection (`max_ml_err == 0.0`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .base import (
    EXACT_SCORE_KEYS,
    _GH5_W,
    _GH5_Z,
    NovelVolleyballModel,
    extract_point_share,
    extract_set_scores_list,
    integrate_bo5_from_node_logits as _integrate_bo5_from_node_logits,
    is_neutral_match,
    logit,
    parse_match_date,
    project_calibrated_set_probs as _project_calibrated_set_probs,
    safe_bool,
    safe_float,
    sigmoid,
    solve_set_markov_chain,
)

_TB_LOGIT_SCALE: float = math.sqrt(15.0 / 25.0)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_LIVE_TEAM_STATS_FILES = (
    _PROJECT_ROOT / "data_live" / "live_team_stats_2026_27.jsonl",
    _PROJECT_ROOT / "data_live" / "live_team_stats_it_m_2026_27.jsonl",
)
_LIVE_PHASE_PRIOR_CACHE: Optional[Dict[str, Tuple[int, float, float, float, float]]] = None


def _load_strictly_causal_live_phase_priors() -> Dict[str, Tuple[int, float, float, float, float]]:
    """
    Build standardized 4D phase vectors `(recorded_date_ord, z_serve, z_rec, z_att, z_blk)`
    from live 2026-27 season-to-date team boxscores. Used ONLY as a read-only floor when
    `match_date_ord > recorded_date_ord` (strictly causal: zero leakage on played matches!).
    """
    global _LIVE_PHASE_PRIOR_CACHE
    if _LIVE_PHASE_PRIOR_CACHE is not None:
        return _LIVE_PHASE_PRIOR_CACHE
    out: Dict[str, Tuple[int, float, float, float, float]] = {}
    for fp in _LIVE_TEAM_STATS_FILES:
        if not fp.exists():
            continue
        rows = []
        for raw in fp.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            cid = str(rec.get("club_id") or "")
            if not cid or int(rec.get("matches") or 0) < 3:
                continue
            rec_dt = parse_match_date(str(rec.get("recorded_at_utc") or "")[:10])
            if rec_dt is None:
                continue
            aces = safe_float(rec.get("aces_per_set"))
            serr = safe_float(rec.get("serve_err_pct"), 18.0) or 18.0
            rpos = safe_float(rec.get("rec_pos_pct"))
            rprf = safe_float(rec.get("rec_perf_pct"))
            attp = safe_float(rec.get("att_perf_pct"))
            blks = safe_float(rec.get("blk_per_set"))
            if aces is None or rpos is None or attp is None or blks is None:
                continue
            m_srv = aces - 0.045 * serr
            m_rec = 0.65 * rpos + 0.35 * ((rprf if rprf is not None else rpos * 0.42) * 2.0)
            rows.append((cid, rec_dt.toordinal(), m_srv, m_rec, attp, blks))
        if len(rows) < 6:
            continue
        arr = np.array([[r[2], r[3], r[4], r[5]] for r in rows], dtype=np.float64)
        mu = arr.mean(axis=0)
        sd = np.maximum(arr.std(axis=0), 1e-4)
        for idx, r in enumerate(rows):
            z = np.clip((arr[idx] - mu) / sd, -2.2, 2.2)
            out[r[0]] = (r[1], float(z[0]), float(z[1]), float(z[2]), float(z[3]))
    _LIVE_PHASE_PRIOR_CACHE = out
    return out


def _integrate_bo5_from_node_logits(
    l25_nodes: Tuple[float, ...],
    l15_nodes: Tuple[float, ...],
    delta_shift: float = 0.0,
    hysteresis_logit: float = 0.045,
) -> Tuple[float, np.ndarray]:
    """Exact O(1) 6-way Bo5 integration across 5 precomputed Gauss-Hermite Markov node set-logits."""
    acc = np.zeros(6, dtype=np.float64)
    tb_shift = _TB_LOGIT_SCALE * delta_shift
    for k in range(5):
        w_k = _GH5_W[k]
        l25 = l25_nodes[k] + delta_shift
        l15 = l15_nodes[k] + tb_shift
        p25 = sigmoid(l25)
        p25_pos = sigmoid(l25 + hysteresis_logit)
        p25_neg = sigmoid(l25 - hysteresis_logit)
        p15_pos = sigmoid(l15 + 0.5 * hysteresis_logit)
        p15_neg = sigmoid(l15 - 0.5 * hysteresis_logit)
        q25 = 1.0 - p25
        q25_pos = 1.0 - p25_pos
        q25_neg = 1.0 - p25_neg

        s20p = p25 * p25_pos
        s11n = p25 * q25_pos
        s11p = q25 * p25_neg
        s02n = q25 * q25_neg

        p_3_0 = s20p * p25_pos
        s21n = s20p * q25_pos
        s21p = s11p * p25_pos + s11n * p25_neg
        s12n = s11p * q25_pos + s11n * q25_neg
        s12p = s02n * p25_neg
        p_0_3 = s02n * q25_neg

        p_3_1 = s21p * p25_pos + s21n * p25_neg
        s22n = s21p * q25_pos + s21n * q25_neg
        s22p = s12p * p25_pos + s12n * p25_neg
        p_1_3 = s12p * q25_pos + s12n * q25_neg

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
    p_home = min(max(float(acc[0] + acc[1] + acc[2]), 1e-5), 1.0 - 1e-5)
    return p_home, acc


@dataclass
class _ClubPhaseState:
    sigma: float = 0.0  # Serve-Pressure potential (standardized)
    rho: float = 0.0    # Reception-Shield potential (standardized)
    phi: float = 0.0    # Sideout-Conversion potential (standardized)
    beta: float = 0.0   # Block-Counter potential (standardized)
    phase_conf: float = 0.0  # Decays cleanly during boxscore droughts!
    mu_slow: float = 0.0
    mu_fast: float = 0.0
    v_mu: float = 1.60
    last_date_ord: int = 0
    matches_total: int = 0
    matches_season: int = 0

    @property
    def mu(self) -> float:
        return self.mu_slow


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
        covid_venue_mult: float = 0.25,
        gamma_serve_vs_rec: float = 0.55,
        kappa_vuln: float = 0.065,
        kappa_synergy: float = 0.038,
        w_phi: float = 0.048,
        w_beta: float = 0.032,
        w_rec_q: float = 0.038,
        w_mu: float = 0.200,
        lr_phase: float = 0.095,
        opp_adjust_strength: float = 0.42,
        season_carryover: float = 0.68,
        promoted_mu_prior: float = -0.32,
        sigma_base: float = 0.150,
        temp_beta_max: float = 3.0,
        temp_decay: float = 0.992,
        temp_lr_damp: float = 0.45,
        phase_boost_mult: float = 1.0,
    ) -> None:
        super().__init__()
        self.theta_0 = logit(base_sideout_prob)
        self.home_venue_logit = float(home_venue_logit)
        self.covid_venue_mult = float(covid_venue_mult)
        self.gamma_serve_vs_rec = float(gamma_serve_vs_rec)
        self.kappa_vuln = float(kappa_vuln) * float(phase_boost_mult)
        self.kappa_synergy = float(kappa_synergy) * float(phase_boost_mult)
        self.w_phi = float(w_phi) * float(phase_boost_mult)
        self.w_beta = float(w_beta) * float(phase_boost_mult)
        self.w_rec_q = float(w_rec_q) * float(phase_boost_mult)
        self.w_mu = float(w_mu)
        self.lr_phase = float(lr_phase)
        self.opp_adjust_strength = float(opp_adjust_strength)
        self.season_carryover = float(season_carryover)
        self.promoted_mu_prior = float(promoted_mu_prior)
        self.sigma_base = float(sigma_base)
        self.temp_beta_max = float(temp_beta_max)
        self.temp_decay = float(temp_decay)
        self.temp_lr_damp = float(temp_lr_damp)

        self.clubs: Dict[str, _ClubPhaseState] = {}
        self._seasons_seen = 0
        self._league_hca_shift = 0.0
        self.std_serve = _CausalRunningStandardizer(prior_mean=-0.015, prior_std=0.055)
        self.std_rec = _CausalRunningStandardizer(prior_mean=0.28, prior_std=0.11)
        self.std_att = _CausalRunningStandardizer(prior_mean=0.31, prior_std=0.10)
        self.std_blk = _CausalRunningStandardizer(prior_mean=0.14, prior_std=0.06)

        self.beta_temp: float = 1.0
        self._cum_hess: float = 12.0
        self._pending_date: Optional[str] = None
        self._pending_grad: float = 0.0
        self._pending_hess: float = 0.0
        self._day_cache_date: Optional[str] = None
        self._day_cache: Dict[str, Dict[str, Any]] = {}

    def _get_club(self, club_id: str) -> _ClubPhaseState:
        cid = str(club_id)
        st = self.clubs.get(cid)
        if st is None:
            init_mu = self.promoted_mu_prior if self._seasons_seen >= 1 else 0.0
            st = _ClubPhaseState(mu_slow=init_mu, v_mu=1.65)
            self.clubs[cid] = st
        return st

    def on_new_season(self, new_season: str, season_meta: Optional[Dict[str, Any]] = None) -> None:
        self._seasons_seen += 1
        g = self.season_carryover
        for st in self.clubs.values():
            st.sigma *= g
            st.rho *= g
            st.phi *= g
            st.beta *= g
            st.phase_conf *= 0.55
            st.mu_slow *= g
            st.mu_fast = 0.0
            st.v_mu = min(2.40, (g * g) * st.v_mu + 0.62)
            st.matches_season = 0

    def _flush_temp(self, date_key: Optional[str]) -> None:
        if date_key is None:
            return
        if self._pending_date is not None and date_key != self._pending_date:
            if self._pending_hess > 0.0:
                self._cum_hess = self.temp_decay * self._cum_hess + self._pending_hess
                step = self.temp_lr_damp * self._pending_grad / max(self._cum_hess, 1.0)
                step = max(min(step, 0.15), -0.15)
                self.beta_temp = min(max(self.beta_temp + step, 0.50), self.temp_beta_max)
            self._pending_grad = 0.0
            self._pending_hess = 0.0
            self._pending_date = date_key
        elif self._pending_date is None:
            self._pending_date = date_key

    def _kickoff(self, match: Dict[str, Any]) -> Dict[str, Any]:
        h = self._get_club(match["home_club_id"])
        a = self._get_club(match["away_club_id"])
        dt = parse_match_date(match.get("date"))
        cur_ord = dt.toordinal() if dt is not None else 0

        def _snap(st: _ClubPhaseState) -> Tuple[float, float]:
            gap = (
                min(float(cur_ord - st.last_date_ord), 90.0)
                if (cur_ord > 0 and st.last_date_ord > 0 and cur_ord > st.last_date_ord)
                else 0.0
            )
            v = min(2.40, st.v_mu + 0.0036 * gap)
            mf = st.mu_fast * math.exp(-gap / 26.0) if gap > 0.0 else st.mu_fast
            return v, mf

        h_v, h_mf = _snap(h)
        a_v, a_mf = _snap(a)
        mu_diff = (h.mu_slow + 0.18 * h_mf) - (a.mu_slow + 0.18 * a_mf)

        # Phase confidence gating (prevents stale ghosts when boxscores are missing)
        h_sig, h_rho, h_phi, h_beta = h.sigma, h.rho, h.phi, h.beta
        a_sig, a_rho, a_phi, a_beta = a.sigma, a.rho, a.phi, a.beta
        pc = math.sqrt(max(0.0, min(1.0, h.phase_conf) * min(1.0, a.phase_conf)))
        live_prior_active = False

        # Strictly causal live 2026-27 boxscore floor ONLY for future matches (d_rec < d_match)
        if pc < 0.42 and cur_ord > 0 and str(match.get("season", "")) == "2026-27":
            priors = _load_strictly_causal_live_phase_priors()
            hp = priors.get(str(match["home_club_id"]))
            ap = priors.get(str(match["away_club_id"]))
            if hp is not None and ap is not None and cur_ord > hp[0] and cur_ord > ap[0]:
                # Blend decaying state toward strictly prior season-to-date live boxscore Z-vector
                blend = max(0.0, min(1.0, (0.42 - pc) / 0.42))
                h_sig = (1.0 - blend) * h_sig + blend * hp[1]
                h_rho = (1.0 - blend) * h_rho + blend * hp[2]
                h_phi = (1.0 - blend) * h_phi + blend * hp[3]
                h_beta = (1.0 - blend) * h_beta + blend * hp[4]
                a_sig = (1.0 - blend) * a_sig + blend * ap[1]
                a_rho = (1.0 - blend) * a_rho + blend * ap[2]
                a_phi = (1.0 - blend) * a_phi + blend * ap[3]
                a_beta = (1.0 - blend) * a_beta + blend * ap[4]
                pc = 0.42
                live_prior_active = True

        vuln_h = max(0.0, a_sig - h_rho)
        q_rec_h = h_rho - self.gamma_serve_vs_rec * a_sig - self.kappa_vuln * (vuln_h * vuln_h)
        vuln_a = max(0.0, h_sig - a_rho)
        q_rec_a = a_rho - self.gamma_serve_vs_rec * h_sig - self.kappa_vuln * (vuln_a * vuln_a)

        phase_h = pc * (
            self.w_phi * h_phi
            - self.w_beta * a_beta
            + self.w_rec_q * q_rec_h
            + self.kappa_synergy * math.tanh(q_rec_h) * h_phi
        )
        phase_a = pc * (
            self.w_phi * a_phi
            - self.w_beta * h_beta
            + self.w_rec_q * q_rec_a
            + self.kappa_synergy * math.tanh(q_rec_a) * a_phi
        )

        if is_neutral_match(match):
            v_logit = 0.0
        elif safe_bool(match.get("is_covid_empty_arena"), False):
            v_logit = (self.home_venue_logit + self._league_hca_shift) * self.covid_venue_mult
        else:
            v_logit = self.home_venue_logit + self._league_hca_shift

        w_mu_eff = self.w_mu * (1.0 + 0.18 * (1.0 - pc))
        p_so_h = min(max(sigmoid(self.theta_0 + v_logit + phase_h + w_mu_eff * mu_diff), 0.42), 0.85)
        p_so_a = min(max(sigmoid(self.theta_0 - v_logit + phase_a - w_mu_eff * mu_diff), 0.42), 0.85)

        disp = min(max(math.sqrt(self.sigma_base ** 2 + 0.018 * (h_v + a_v)), 0.11), 0.38)
        lh0 = logit(p_so_h, eps=1e-4)
        la0 = logit(p_so_a, eps=1e-4)
        l25_n = tuple(
            logit(solve_set_markov_chain(sigmoid(lh0 + disp * z), sigmoid(la0 - disp * z), 25), eps=1e-5)
            for z in _GH5_Z
        )
        l15_n = tuple(
            logit(solve_set_markov_chain(sigmoid(lh0 + disp * z), sigmoid(la0 - disp * z), 15), eps=1e-5)
            for z in _GH5_Z
        )
        p_raw, probs_raw = _integrate_bo5_from_node_logits(l25_n, l15_n, delta_shift=0.0, hysteresis_logit=0.045)
        return {
            "p_home_raw": p_raw,
            "probs_raw": probs_raw,
            "l25": l25_n,
            "l15": l15_n,
            "p_so_h": p_so_h,
            "p_so_a": p_so_a,
            "q_rec_h": q_rec_h,
            "q_rec_a": q_rec_a,
            "mu_diff": mu_diff,
            "disp": disp,
            "h_v": h_v,
            "a_v": a_v,
            "h_mf": h_mf,
            "a_mf": a_mf,
            "cur_ord": cur_ord,
            "pc": pc,
            "live_prior_active": live_prior_active,
        }

    def predict(self, match: Dict[str, Any], *, compute_set_probs: bool = True) -> Dict[str, Any]:
        self.maybe_transition_season(str(match.get("season", "")))
        dt = parse_match_date(match.get("date"))
        dk = dt.isoformat() if dt is not None else None
        self._flush_temp(dk)
        phys = self._kickoff(match)
        mid = str(match.get("match_id", ""))
        if mid and dk is not None:
            if self._day_cache_date != dk:
                self._day_cache.clear()
                self._day_cache_date = dk
            self._day_cache[mid] = phys

        p_raw = phys["p_home_raw"]
        z_raw = logit(min(max(p_raw, 1e-4), 1.0 - 1e-4), eps=1e-6)
        p_cal = min(max(sigmoid(self.beta_temp * z_raw), 1e-5), 1.0 - 1e-5)

        if not compute_set_probs:
            probs_cal = phys["probs_raw"]
        else:
            probs_cal = _project_calibrated_set_probs(
                p_home_cal=p_cal,
                l25_nodes=phys["l25"],
                l15_nodes=phys["l15"],
                probs_raw=phys["probs_raw"],
                p_home_raw=p_raw,
                hysteresis_logit=0.045,
            )

        return {
            "p_home": float(p_cal),
            "set_probs": {k: float(probs_cal[i]) for i, k in enumerate(EXACT_SCORE_KEYS)},
            "diagnostics": {
                "p_so_home": round(phys["p_so_h"], 4),
                "p_so_away": round(phys["p_so_a"], 4),
                "q_rec_home": round(phys["q_rec_h"], 4),
                "q_rec_away": round(phys["q_rec_a"], 4),
                "mu_diff": round(phys["mu_diff"], 4),
                "dispersion": round(phys["disp"], 4),
                "beta_temp": round(self.beta_temp, 4),
                "phase_conf": round(phys["pc"], 3),
                "live_prior_active": bool(phys.get("live_prior_active", False)),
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

        m_serve = (srv_ace - 0.35 * srv_err) / srv_tot
        if rec_pos is not None and rec_prf is not None:
            m_rec = 0.5 * (rec_pos / 100.0) + 0.5 * (rec_prf / 100.0) - 1.5 * (rec_err / rec_tot)
        elif rec_pos is not None:
            m_rec = (rec_pos / 100.0) - 1.5 * (rec_err / rec_tot)
        else:
            m_rec = 0.30 - 1.8 * (rec_err / rec_tot)

        if att_pts is not None:
            m_att = (att_pts - att_err - att_blk) / att_tot
        elif att_eff is not None:
            m_att = att_eff / 100.0
        else:
            return None

        if opp_att_tot is not None and opp_att_tot >= 20:
            m_blk = (blk_pts + 0.25 * (blk_tch or 0.0)) / opp_att_tot
        else:
            m_blk = (blk_pts + 0.25 * (blk_tch or 0.0)) / max(float(total_sets) * 25.0, 75.0)

        return m_serve, m_rec, m_att, m_blk

    def update(self, match: Dict[str, Any]) -> None:
        self.maybe_transition_season(str(match.get("season", "")))
        dt = parse_match_date(match.get("date"))
        dk = dt.isoformat() if dt is not None else None
        self._flush_temp(dk)
        hs = safe_float(match.get("home_sets"))
        as_ = safe_float(match.get("away_sets"))
        if hs is None or as_ is None or hs == as_:
            return
        hs_i, as_i = int(round(hs)), int(round(as_))
        tot_sets = max(hs_i + as_i, 3)
        y_h = 1.0 if hs_i > as_i else 0.0

        mid = str(match.get("match_id", ""))
        phys = self._day_cache.pop(mid, None) if (mid and dk == self._day_cache_date) else None
        if phys is None:
            phys = self._kickoff(match)

        # 1. Accumulate causal beta_temp gradient
        z_raw = logit(min(max(phys["p_home_raw"], 1e-4), 1.0 - 1e-4), eps=1e-6)
        p_cal = min(max(sigmoid(self.beta_temp * z_raw), 1e-5), 1.0 - 1e-5)
        self._pending_grad += (y_h - p_cal) * z_raw
        self._pending_hess += p_cal * (1.0 - p_cal) * z_raw * z_raw

        h = self._get_club(match["home_club_id"])
        a = self._get_club(match["away_club_id"])

        # 2. Winsorized per-set margin + point-share + set-share rally balance
        exp_ps = phys["p_so_h"] / (phys["p_so_h"] + phys["p_so_a"])
        obs_ps = extract_point_share(match)
        ss_list = extract_set_scores_list(match)
        set_eq = 0.5 + 0.16 * (hs_i / float(tot_sets) - 0.5)
        if len(ss_list) >= 3:
            w_diff = sum(max(-7.0, min(7.0, float(hp - ap))) for hp, ap in ss_list) / len(ss_list)
            win_eq = 0.5 + 0.011 * w_diff
            if obs_ps is not None:
                obs_bal = 0.45 * win_eq + 0.30 * obs_ps + 0.25 * set_eq
            else:
                obs_bal = 0.65 * win_eq + 0.35 * set_eq
        elif obs_ps is not None:
            obs_bal = 0.65 * obs_ps + 0.35 * set_eq
        else:
            obs_bal = set_eq

        bal_err = 0.16 * math.tanh((obs_bal - exp_ps) / 0.16)
        delta_mu = 6.6 * bal_err
        h_v, a_v = phys["h_v"], phys["a_v"]
        k_h = h_v / (h_v + 0.35 * a_v + 2.60)
        k_a = a_v / (a_v + 0.35 * h_v + 2.60)

        h.mu_slow = max(min(h.mu_slow + k_h * delta_mu, 2.8), -2.8)
        a.mu_slow = max(min(a.mu_slow - k_a * delta_mu, 2.8), -2.8)
        h.mu_fast = max(min(0.74 * phys["h_mf"] + 0.26 * delta_mu, 1.8), -1.8)
        a.mu_fast = max(min(0.74 * phys["a_mf"] - 0.26 * delta_mu, 1.8), -1.8)
        h.v_mu = max(0.20, h_v * (1.0 - 0.44 * k_h))
        a.v_mu = max(0.20, a_v * (1.0 - 0.44 * k_a))

        if not is_neutral_match(match) and not safe_bool(match.get("is_covid_empty_arena"), False):
            self._league_hca_shift = max(min(self._league_hca_shift + 0.005 * bal_err, 0.025), -0.015)

        # 3. 4D Phase updates (with clean decay when boxscores absent!)
        box_valid = safe_bool(match.get("boxscore_valid"), True)
        h_m = (
            self._extract_phase_metrics(match.get("home_stats"), match.get("away_stats"), tot_sets)
            if box_valid
            else None
        )
        a_m = (
            self._extract_phase_metrics(match.get("away_stats"), match.get("home_stats"), tot_sets)
            if box_valid
            else None
        )
        if h_m is not None and a_m is not None:
            zh = [
                self.std_serve.standardize(h_m[0]),
                self.std_rec.standardize(h_m[1]),
                self.std_att.standardize(h_m[2]),
                self.std_blk.standardize(h_m[3]),
            ]
            za = [
                self.std_serve.standardize(a_m[0]),
                self.std_rec.standardize(a_m[1]),
                self.std_att.standardize(a_m[2]),
                self.std_blk.standardize(a_m[3]),
            ]
            oa = self.opp_adjust_strength
            lh = self.lr_phase * (1.0 + 0.65 * math.exp(-h.matches_season / 4.0))
            la = self.lr_phase * (1.0 + 0.65 * math.exp(-a.matches_season / 4.0))
            hs0, hr0, hp0, hb0 = h.sigma, h.rho, h.phi, h.beta
            as0, ar0, ap0, ab0 = a.sigma, a.rho, a.phi, a.beta
            h.sigma += lh * (zh[0] - (hs0 - oa * ar0))
            h.rho += lh * (zh[1] - (hr0 - oa * as0))
            h.phi += lh * (zh[2] - (hp0 - oa * ab0))
            h.beta += lh * (zh[3] - (hb0 - oa * ap0))
            a.sigma += la * (za[0] - (as0 - oa * hr0))
            a.rho += la * (za[1] - (ar0 - oa * hs0))
            a.phi += la * (za[2] - (ap0 - oa * hb0))
            a.beta += la * (za[3] - (ab0 - oa * hp0))
            h.phase_conf = min(1.0, 0.80 * h.phase_conf + 0.30)
            a.phase_conf = min(1.0, 0.80 * a.phase_conf + 0.30)
            for mv in (h_m, a_m):
                self.std_serve.update(mv[0])
                self.std_rec.update(mv[1])
                self.std_att.update(mv[2])
                self.std_blk.update(mv[3])
        else:
            for st in (h, a):
                st.sigma *= 0.88
                st.rho *= 0.88
                st.phi *= 0.88
                st.beta *= 0.88
                st.phase_conf *= 0.78

        for st in (h, a):
            st.sigma = max(min(st.sigma, 2.5), -2.5)
            st.rho = max(min(st.rho, 2.5), -2.5)
            st.phi = max(min(st.phi, 2.5), -2.5)
            st.beta = max(min(st.beta, 2.5), -2.5)
            if phys["cur_ord"] > 0:
                st.last_date_ord = max(st.last_date_ord, phys["cur_ord"])
            st.matches_total += 1
            st.matches_season += 1
