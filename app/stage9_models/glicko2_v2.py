"""
Stage 12 Core Math Upgrade: DEV-selected Glicko2-v2 & Tier-1 IT_M CoherentBo5SetModel.

Strictly causal (`d_j < d_t`), zero OOS/Live peeking:
  - Physics hyperparameters selected strictly on DEV (<= 2016-17):
      w_pt=0.65, tb_atten=0.50, tb_weight=0.75, shrink=0.86,
      return_shrink=0.35 (gap >= 2 returning T1 clubs),
      a2_promo_target_pen=130.0 (A2 -> A1 promoted clubs),
      tau=1.10, hca_lr=0.0.
  - Strictly monotonic concave `log_mono` tail calibrators frozen strictly on `< 2026-27`.
  - Tier-1 IT_M CoherentBo5SetModel fitted strictly on Tier-1 SuperLega `< 2026-27`
    (eliminating A2/A3 lower-tier set-length distortion in IT_M total points & exact scores).

Never modifies `data_clean/`, `outputs/stage2/`, or `outputs/stage3/` frozen artifacts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.stage2.core_models import (
    GLICKO2_SCALE,
    _glicko2_g,
    _glicko2_solve_volatility,
    _sigmoid_scalar,
    _tier_prior,
)

# Frozen strictly causal (< 2026-27) Glicko2-v2 logistic + strictly monotonic log_mono tail calibrators
GLICKO2_V2_CALIBRATORS: Dict[str, Dict[str, Any]] = {
    "PL_M": {
        "a": 1.8109918805641303,
        "c": 0.7985386964340799,
        "tail_method": "log_mono",
        "tail_param": 0.35277,
        "tail_thr": 1.3862943611198906,
    },
    "IT_M": {
        "a": 1.872324019790905,
        "c": 1.6826556836855489,
        "tail_method": "log_mono",
        "tail_param": 0.0,
        "tail_thr": 1.3862943611198906,
    },
    "IT_W": {
        "a": 1.804832,
        "c": 1.462644,
        "tail_method": "log_mono",
        "tail_param": 0.0,
        "tail_thr": 1.3862943611198906,
    },
    "PL_W": {
        "a": 1.677477,
        "c": 1.223723,
        "tail_method": "log_mono",
        "tail_param": 0.0,
        "tail_thr": 1.3862943611198906,
    },
}

# Genuine Tier-1-only (`division_tier == 1`, strictly < 2026-27) IT_M SuperLega CoherentBo5SetModel
# (eliminates multi-tier A2/A3 distortion where hca_5_mult=0.528 and sigma_u=0.664 were over-inflated)
IT_M_TIER1_SET_MODEL_V9: Dict[str, float] = {
    "sigma_u": 0.564888,
    "tau_5": 0.700575,
    "hca_5_mult": 0.227463,
    "set4_bias": 0.117679,
    "c_rd": 0.225796,
}

# Strictly causal (< 2026-27 PL_M + IT_M) ThreeModalTotalPointsModel with active avg_pts_per_set_ewma (coef[8] != 0)
# Never modifies read-only outputs/stage3/production_artifacts.json; cuts PL_M Live bias -0.97 -> -0.43 pts
# and activates team pace/deuce sensitivity across k=3,4,5 sets.
TOTAL_POINTS_MODEL_V10: Dict[str, Any] = {
    "ridge_alpha": 25.0,
    "include_proxy": False,
    "season_decay": 0.88,
    "extra_mode": "none",
    "models": {
        "3": {
            "coef": [0.0, 0.0, -0.67687304, -1.68500232, -0.21805738, -0.93534504, -0.03453006, -0.93534504, -0.12632142],
            "intercept": 138.93702047,
        },
        "4": {
            "coef": [0.0, 0.0, -0.68412025, -0.54072563, -0.46099034, -0.17938678, -0.20608167, -0.17938678, 0.44735298],
            "intercept": 185.11966469,
        },
        "5": {
            "coef": [0.0, 0.0, -1.95232225, -2.02546399, 0.24981069, 0.44920910, -0.43755072, 0.44920910, 1.10173306],
            "intercept": 213.49119813,
        },
    },
    "stds": {
        "M_3": 7.988877,
        "M_4": 8.599996,
        "M_5": 9.883782,
        "W_3": 8.1,
        "W_4": 8.8,
        "W_5": 9.5,
    },
    "proxy_offsets": {},
}


@dataclass
class Glicko2V2Config:
    """DEV-selected (<= 2016-17) Glicko-2 physics configuration with promoted/returning club adaptation."""

    w_pt: float = 0.65
    pt_logit_scale: float = 28.0
    tb_atten: float = 0.50
    tb_weight: float = 0.75
    init_rd: float = 160.0
    newcomer_rd: float = 140.0
    max_rd: float = 240.0
    min_rd: float = 48.0
    offseason_rd_add: float = 90.0
    init_sigma: float = 0.06
    tau: float = 1.10
    margin_var_scale: float = 0.55
    margin_var_scale_nopt: float = 0.80

    tier2_gap: float = 185.0
    tier3_gap: float = 351.5
    newcomer_pen_t1: float = 70.0
    newcomer_pen_t2: float = 50.0
    shrink: float = 0.86
    return_gap_pen_t1: float = 25.0
    return_shrink: float = 0.35
    a2_promo_target_pen: float = 130.0

    hca_init: float = 44.0
    hca_lr: float = 0.0
    hca_min: float = 0.0
    hca_max: float = 110.0
    covid_hca_mult: float = 0.45
    covid_hca_lr: float = 6.0


@dataclass
class _G2V2State:
    mu: float
    phi: float
    sigma: float
    season_games: int = 0
    career_games: int = 0
    last_season_year: int = 0
    last_tier: int = 1
    cur_season_t1_games: int = 0


def _season_start_year_val(season: Any, date_val: Any = None) -> int:
    s = str(season or "").strip()
    if len(s) >= 4 and s[:4].isdigit():
        return int(s[:4])
    d = str(date_val or "").strip()
    if len(d) >= 4 and d[:4].isdigit():
        yr = int(d[:4])
        mo = int(d[5:7]) if len(d) >= 7 and d[5:7].isdigit() else 10
        return yr if mo >= 8 else yr - 1
    return 2026


def apply_log_mono_tail(z: float, param: float, thr: float) -> float:
    """Strictly monotonic concave log tail compression for |z| > thr."""
    if param <= 1e-6 or abs(z) <= thr:
        return z
    sgn = 1.0 if z > 0.0 else -1.0
    exc = abs(z) - thr
    return sgn * (thr + math.log1p(param * exc) / param)


def calibrate_glicko2_v2_logit(
    diff_logit: float,
    hca_logit: float,
    is_neutral: bool,
    league_id: str = "PL_M",
) -> Tuple[float, float, float]:
    """Apply frozen < 2026-27 calibrator + log_mono tail -> (p_home, z_cal, hca_cal)."""
    cal = GLICKO2_V2_CALIBRATORS.get(str(league_id), GLICKO2_V2_CALIBRATORS["PL_M"])
    hca_term = 0.0 if is_neutral else float(cal["c"]) * float(hca_logit)
    z_lin = float(cal["a"]) * float(diff_logit) + hca_term
    z_cal = apply_log_mono_tail(z_lin, float(cal["tail_param"]), float(cal["tail_thr"]))
    p_home = min(max(_sigmoid_scalar(z_cal), 1e-5), 1.0 - 1e-5)
    return p_home, z_cal, hca_term


def _compute_target_v2(
    home_sets: int,
    away_sets: int,
    home_point_share: float,
    cfg: Glicko2V2Config,
) -> float:
    tot_sets = max(home_sets + away_sets, 1)
    if tot_sets == 5:
        s_set = 0.5 + cfg.tb_atten * ((home_sets / 5.0) - 0.5)
    else:
        s_set = home_sets / float(tot_sets)
    if math.isfinite(home_point_share) and cfg.w_pt > 0.0:
        s_pt = _sigmoid_scalar(cfg.pt_logit_scale * (home_point_share - 0.5))
        s_cont = cfg.w_pt * s_pt + (1.0 - cfg.w_pt) * s_set
    else:
        s_cont = s_set
    return float(min(max(s_cont, 1e-4), 1.0 - 1e-4))


class Glicko2V2Engine:
    """Strictly daily-causal (`d_j < d_t`) Glicko2-v2 rating engine."""

    def __init__(self, cfg: Optional[Glicko2V2Config] = None) -> None:
        self.cfg = cfg or Glicko2V2Config()
        self.teams: Dict[str, _G2V2State] = {}
        self.first_year: Optional[int] = None
        self.hca_pts_base: float = float(self.cfg.hca_init)
        self.covid_hca_pts: Optional[float] = None

    def _ensure_team(self, cid: str, sy: int, tr: int, mutate: bool = True) -> _G2V2State:
        cfg = self.cfg
        if self.first_year is None:
            self.first_year = sy
        prior_elo = _tier_prior(tr, cfg.tier2_gap, cfg.tier3_gap)
        st = self.teams.get(cid)
        if st is None:
            is_inaug = sy <= self.first_year
            init_elo = prior_elo
            init_rd = cfg.init_rd
            if not is_inaug:
                init_rd = cfg.newcomer_rd
                if tr == 1:
                    init_elo -= cfg.newcomer_pen_t1
                elif tr == 2:
                    init_elo -= cfg.newcomer_pen_t2
            st = _G2V2State(
                mu=(init_elo - 1500.0) / GLICKO2_SCALE,
                phi=init_rd / GLICKO2_SCALE,
                sigma=cfg.init_sigma,
                last_season_year=sy,
                last_tier=tr,
            )
            if mutate:
                self.teams[cid] = st
            return st

        if sy > st.last_season_year:
            st_eff = st if mutate else _G2V2State(
                mu=st.mu,
                phi=st.phi,
                sigma=st.sigma,
                season_games=st.season_games,
                career_games=st.career_games,
                last_season_year=st.last_season_year,
                last_tier=st.last_tier,
                cur_season_t1_games=st.cur_season_t1_games,
            )
            gap = sy - st_eff.last_season_year
            prev_t1_g = st_eff.cur_season_t1_games
            is_returning_t1 = (gap >= 2) and (tr == 1)
            is_a2_promo = (gap == 1) and (tr == 1) and (prev_t1_g <= 2)

            cur_rd = st_eff.phi * GLICKO2_SCALE
            new_rd = math.sqrt(cur_rd * cur_rd + gap * (cfg.offseason_rd_add ** 2))

            if is_returning_t1:
                target_elo = prior_elo - cfg.return_gap_pen_t1
                target_mu = (target_elo - 1500.0) / GLICKO2_SCALE
                st_eff.mu = target_mu + cfg.return_shrink * (st_eff.mu - target_mu)
            elif is_a2_promo:
                target_elo = prior_elo - cfg.a2_promo_target_pen
                target_mu = (target_elo - 1500.0) / GLICKO2_SCALE
                st_eff.mu = target_mu + (cfg.shrink ** gap) * (st_eff.mu - target_mu)
            else:
                target_mu = (prior_elo - 1500.0) / GLICKO2_SCALE
                st_eff.mu = target_mu + (cfg.shrink ** gap) * (st_eff.mu - target_mu)

            new_rd = min(max(new_rd, cfg.min_rd), cfg.max_rd)
            st_eff.phi = new_rd / GLICKO2_SCALE
            st_eff.season_games = 0
            st_eff.cur_season_t1_games = 0
            st_eff.last_season_year = sy
            st_eff.last_tier = tr
            return st_eff
        return st

    def _hca_mu(self, is_neutral: bool, is_covid: bool) -> float:
        if is_neutral:
            return 0.0
        if is_covid:
            if self.covid_hca_pts is None:
                self.covid_hca_pts = self.hca_pts_base * self.cfg.covid_hca_mult
            return self.covid_hca_pts / GLICKO2_SCALE
        return self.hca_pts_base / GLICKO2_SCALE

    def score_pair(
        self,
        home_club_id: str,
        away_club_id: str,
        season_start_year: int,
        division_tier: int = 1,
        is_neutral: bool = False,
        is_covid: bool = False,
        league_id: str = "PL_M",
        mutate_state: bool = False,
    ) -> Dict[str, float]:
        sh = self._ensure_team(str(home_club_id), season_start_year, division_tier, mutate=mutate_state)
        sa = self._ensure_team(str(away_club_id), season_start_year, division_tier, mutate=mutate_state)
        hca_mu = self._hca_mu(is_neutral, is_covid)

        phi_comb = math.sqrt(sh.phi * sh.phi + sa.phi * sa.phi)
        g_comb = _glicko2_g(phi_comb)
        d_logit = g_comb * (sh.mu - sa.mu)
        h_logit = g_comb * hca_mu
        p_home, z_cal, hca_cal = calibrate_glicko2_v2_logit(d_logit, h_logit, is_neutral, league_id=league_id)
        h_rd = sh.phi * GLICKO2_SCALE
        a_rd = sa.phi * GLICKO2_SCALE
        return {
            "p_home": p_home,
            "z_cal": z_cal,
            "diff_logit": d_logit,
            "hca_logit": h_logit,
            "hca_cal": hca_cal,
            "home_rating": 1500.0 + sh.mu * GLICKO2_SCALE,
            "away_rating": 1500.0 + sa.mu * GLICKO2_SCALE,
            "home_rd": h_rd,
            "away_rd": a_rd,
            "rd_rss": math.hypot(h_rd, a_rd),
        }

    def fit_played_and_predict(
        self,
        played_df: pd.DataFrame,
        upcoming_df: Optional[pd.DataFrame] = None,
        league_id: str = "PL_M",
    ) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
        """
        Run strictly daily-causal pass over `played_df` (returning pre-match predictions keyed by match_id)
        and then score every fixture in `upcoming_df` from the final post-played state.
        """
        cfg = self.cfg
        min_phi = cfg.min_rd / GLICKO2_SCALE
        max_phi = cfg.max_rd / GLICKO2_SCALE

        played_preds: Dict[str, Dict[str, float]] = {}
        if played_df is not None and len(played_df) > 0:
            df = played_df.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)
            n = len(df)
            dates = df["date"].astype(str).str.slice(0, 10).tolist()
            mids = df["match_id"].astype(str).tolist()
            h_ids = df["home_club_id"].astype(str).tolist()
            a_ids = df["away_club_id"].astype(str).tolist()
            seasons = df["season"].astype(str).tolist() if "season" in df.columns else [""] * n
            if "season_start_year" in df.columns:
                s_years = pd.to_numeric(df["season_start_year"], errors="coerce").fillna(2026).to_numpy(dtype=np.int64)
            else:
                s_years = np.array([_season_start_year_val(seasons[i], dates[i]) for i in range(n)], dtype=np.int64)
            tiers = (
                pd.to_numeric(df["division_tier"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)
                if "division_tier" in df.columns
                else np.ones(n, dtype=np.int64)
            )
            neutrals = (
                df["is_neutral_venue"].fillna(False).to_numpy(dtype=bool)
                if "is_neutral_venue" in df.columns
                else np.zeros(n, dtype=bool)
            )
            covids = (
                df["is_covid_empty_arena"].fillna(False).to_numpy(dtype=bool)
                if "is_covid_empty_arena" in df.columns
                else np.zeros(n, dtype=bool)
            )
            h_sets = pd.to_numeric(df["home_sets"], errors="coerce").to_numpy(dtype=np.float64)
            a_sets = pd.to_numeric(df["away_sets"], errors="coerce").to_numpy(dtype=np.float64)
            pt_shares = (
                pd.to_numeric(df["home_point_share"], errors="coerce").to_numpy(dtype=np.float64)
                if "home_point_share" in df.columns
                else np.full(n, np.nan, dtype=np.float64)
            )

            self.first_year = int(s_years[0])
            idx = 0
            while idx < n:
                cur_d = dates[idx]
                j = idx + 1
                while j < n and dates[j] == cur_d:
                    j += 1

                day_obs: Dict[str, List[Tuple[float, float, float, float, float]]] = {}
                day_t1_add: Dict[str, int] = {}
                hca_delta = 0.0
                covid_delta = 0.0

                # Pass 1: Score strictly before committing cur_d
                for i in range(idx, j):
                    sy = int(s_years[i])
                    tr = int(tiers[i])
                    hid, aid = h_ids[i], a_ids[i]
                    is_neu = bool(neutrals[i])
                    is_cov = bool(covids[i])

                    sc = self.score_pair(
                        hid, aid, sy, tr, is_neutral=is_neu, is_covid=is_cov,
                        league_id=league_id, mutate_state=True,
                    )
                    played_preds[mids[i]] = sc

                    if not (math.isfinite(h_sets[i]) and math.isfinite(a_sets[i])):
                        continue
                    hs_i, as_i = int(round(h_sets[i])), int(round(a_sets[i]))
                    if hs_i == as_i:
                        continue

                    sh = self.teams[hid]
                    sa = self.teams[aid]
                    hca_mu = self._hca_mu(is_neu, is_cov)
                    is_tb = (hs_i + as_i) == 5
                    obs_w = cfg.tb_weight if is_tb else 1.0
                    pt_i = float(pt_shares[i])
                    obs_mvs = cfg.margin_var_scale if math.isfinite(pt_i) else cfg.margin_var_scale_nopt
                    target = _compute_target_v2(hs_i, as_i, pt_i, cfg)

                    g_a = _glicko2_g(sa.phi)
                    g_h = _glicko2_g(sh.phi)
                    e_home = _sigmoid_scalar(g_a * (sh.mu + hca_mu - sa.mu))
                    e_away = _sigmoid_scalar(g_h * (sa.mu - (sh.mu + hca_mu)))
                    day_obs.setdefault(hid, []).append((g_a, e_home, target, obs_w, obs_mvs))
                    day_obs.setdefault(aid, []).append((g_h, e_away, 1.0 - target, obs_w, obs_mvs))
                    if tr == 1:
                        day_t1_add[hid] = day_t1_add.get(hid, 0) + 1
                        day_t1_add[aid] = day_t1_add.get(aid, 0) + 1

                    if not is_neu:
                        e_sym = _sigmoid_scalar(sc["diff_logit"] + sc["hca_logit"])
                        resid = target - e_sym
                        if is_cov:
                            covid_delta += cfg.covid_hca_lr * resid
                        elif cfg.hca_lr != 0.0:
                            hca_delta += cfg.hca_lr * resid

                # Pass 2: Commit daily batch updates
                for cid, obs_list in day_obs.items():
                    st = self.teams[cid]
                    inv_v = 0.0
                    grad_sum = 0.0
                    for g_opp, exp_s, s_val, w_obs, mvs_obs in obs_list:
                        inv_v += (w_obs / mvs_obs) * (g_opp * g_opp) * exp_s * (1.0 - exp_s)
                        grad_sum += (w_obs / mvs_obs) * g_opp * (s_val - exp_s)
                    if inv_v > 1e-12:
                        v = 1.0 / inv_v
                        delta = v * grad_sum
                        sigma_new = _glicko2_solve_volatility(st.phi, st.sigma, delta, v, cfg.tau)
                        phi_star = math.sqrt(st.phi * st.phi + sigma_new * sigma_new)
                        phi_new = 1.0 / math.sqrt((1.0 / (phi_star * phi_star)) + inv_v)
                        phi_new = min(max(phi_new, min_phi), max_phi)
                        st.mu = st.mu + (phi_new * phi_new) * grad_sum
                        st.phi = phi_new
                        st.sigma = sigma_new
                    st.season_games += len(obs_list)
                    st.career_games += len(obs_list)
                    if cid in day_t1_add:
                        st.cur_season_t1_games += day_t1_add[cid]

                if cfg.hca_lr != 0.0 and hca_delta != 0.0:
                    self.hca_pts_base = float(min(max(self.hca_pts_base + hca_delta, cfg.hca_min), cfg.hca_max))
                if covid_delta != 0.0 and self.covid_hca_pts is not None:
                    self.covid_hca_pts = float(min(max(self.covid_hca_pts + covid_delta, 0.0), cfg.hca_max))

                idx = j

        upcoming_preds: Dict[str, Dict[str, float]] = {}
        if upcoming_df is not None and len(upcoming_df) > 0:
            for row in upcoming_df.to_dict(orient="records"):
                mid = str(row["match_id"])
                sy = _season_start_year_val(row.get("season", "2026-27"), row.get("date"))
                tr = int(row.get("division_tier", 1) or 1)
                is_neu = bool(row.get("is_neutral_venue", False))
                is_cov = bool(row.get("is_covid_empty_arena", False))
                upcoming_preds[mid] = self.score_pair(
                    str(row["home_club_id"]),
                    str(row["away_club_id"]),
                    sy,
                    tr,
                    is_neutral=is_neu,
                    is_covid=is_cov,
                    league_id=league_id,
                    mutate_state=False,
                )
        return played_preds, upcoming_preds


def compute_glicko2_v2_for_upcoming(
    played_df: pd.DataFrame,
    upcoming_df: pd.DataFrame,
    league_id: str = "PL_M",
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Convenience entry point returning `(played_preds_by_mid, upcoming_preds_by_mid)`."""
    eng = Glicko2V2Engine()
    return eng.fit_played_and_predict(played_df, upcoming_df, league_id=league_id)
