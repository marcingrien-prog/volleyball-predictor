"""
Layer 1 (Core Match-Only) Strictly Causal Rating Engines & Walk-Forward Calibrators.

Implements:
  - Model A: `HybridMarginElo` (continuous point-share + tie-break-attenuated set-share Elo,
    adaptive early-season K, division-tier priors & newcomer penalty, exponential multi-year
    inter-season shrink, strictly causal online contextual HCA with neutral/home-cup/COVID split).
  - Model B: `Glicko2ContinuousMargin` (continuous-margin Glicko-2 with daily rating-period batch
    updates, Illinois volatility solver, off-season RD inflation + tier-prior mean reversion,
    uncertainty-adjusted win logit `g(sqrt(phi_h^2 + phi_a^2))`, same causal contextual HCA).
  - Model C: `CoreEnsemble` (causal logit blend of HybridMarginElo + Glicko2ContinuousMargin,
    with expanding-season `< S` Platt/Temperature calibration and `CoherentBo5SetModel`).

STRICT ZERO DATA LEAKAGE GUARANTEE:
  1. Daily causal barrier: all matches on calendar day `cur_date` are scored exclusively from
     team/HCA state committed on days `date < cur_date`. Results on `cur_date` are committed
     only AFTER the entire day is scored.
  2. Expanding-season walk-forward calibration: before each season S, probability calibrators,
     ensemble blend weights (if adaptive), and `CoherentBo5SetModel` parameters are fitted
     STRICTLY on historical predictions from seasons `< S`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.stage2.set_model import CoherentBo5SetModel

ELO_SCALE = 400.0
LN10_OVER_400 = math.log(10.0) / 400.0
GLICKO2_SCALE = 173.7178
PI_SQ = math.pi * math.pi


def _sigmoid_scalar(x: float) -> float:
    if x >= 30.0:
        return 1.0 - 1e-13
    if x <= -30.0:
        return 1e-13
    return 1.0 / (1.0 + math.exp(-x))


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _logit_arr(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def compute_continuous_target(
    home_sets: int,
    away_sets: int,
    home_point_share: float,
    w_pt: float,
    pt_logit_scale: float,
    tb_atten: float,
    w_win: float = 0.0,
) -> float:
    """
    Compute continuous match outcome target S in (0, 1) from Home perspective.

    Combines:
      - Set-share with 5-set tie-break attenuation (`tb_atten` in [0, 1]):
        3:0 -> 1.0, 3:1 -> 0.75, 3:2 -> 0.5 + 0.10*tb_atten, 2:3 -> 0.5 - 0.10*tb_atten,
        1:3 -> 0.25, 0:3 -> 0.0.
      - Point-share smoothly mapped via logistic `sigmoid(pt_logit_scale * (pt_share - 0.5))`
        when finite; seamlessly falls back to attenuated set-share when unavailable
        (e.g. PL_M 2024-25 and 2026-27).
      - Optional small binary win/loss anchor `w_win`.
    """
    tot_sets = max(home_sets + away_sets, 1)
    if tot_sets == 5:
        raw_dev = (home_sets / 5.0) - 0.5  # +0.10 or -0.10
        s_set = 0.5 + tb_atten * raw_dev
    else:
        s_set = home_sets / float(tot_sets)

    y_win = 1.0 if home_sets > away_sets else 0.0

    if math.isfinite(home_point_share):
        s_pt = _sigmoid_scalar(pt_logit_scale * (home_point_share - 0.5))
        s_cont = w_pt * s_pt + (1.0 - w_pt) * s_set
    else:
        s_cont = s_set

    if w_win > 0.0:
        s_cont = (1.0 - w_win) * s_cont + w_win * y_win
    return float(min(max(s_cont, 1e-4), 1.0 - 1e-4))


@dataclass
class EloConfig:
    """Hyperparameters for Model A (`HybridMarginElo`)."""

    # Continuous target definition
    w_pt: float = 0.65
    pt_logit_scale: float = 28.0
    tb_atten: float = 0.70
    w_win: float = 0.0

    # Adaptive K-factor
    k_base: float = 36.0
    early_boost: float = 0.75
    early_tau: float = 6.0
    newcomer_k_boost: float = 0.35
    tb_k_mult: float = 0.85  # slight K attenuation on 5-set tie-breaks

    # Division-tier priors & inter-season shrink
    tier2_gap: float = 110.0
    tier3_gap: float = 210.0
    newcomer_pen_t1: float = 55.0
    newcomer_pen_t2: float = 15.0
    shrink: float = 0.72
    return_gap_pen_t1: float = 35.0  # extra pull below tier-1 mean for clubs returning after >=2y gap

    # Strictly causal contextual HCA (in Elo points)
    hca_init: float = 48.0
    hca_lr: float = 4.5
    hca_min: float = 0.0
    hca_max: float = 110.0
    covid_hca_mult: float = 0.45
    covid_hca_lr: float = 6.0


@dataclass
class Glicko2Config:
    """Hyperparameters for Model B (`Glicko2ContinuousMargin`)."""

    # Continuous target definition
    w_pt: float = 0.65
    pt_logit_scale: float = 28.0
    tb_atten: float = 0.70
    w_win: float = 0.0

    # Glicko-2 core parameters (on Elo-like RD scale before /173.7178)
    init_rd: float = 175.0
    newcomer_rd: float = 210.0
    max_rd: float = 240.0
    min_rd: float = 48.0
    offseason_rd_add: float = 85.0  # sqrt(rd^2 + gap * offseason_rd_add^2)
    init_sigma: float = 0.06
    tau: float = 0.50
    margin_var_scale: float = 0.55  # scales observation variance v -> v * margin_var_scale
    margin_var_scale_nopt: Optional[float] = None  # heteroskedastic fallback when home_point_share is NaN
    tb_weight: float = 0.85

    # Division-tier priors & inter-season shrink (on Elo-like 1500 scale)
    tier2_gap: float = 110.0
    tier3_gap: float = 210.0
    newcomer_pen_t1: float = 55.0
    newcomer_pen_t2: float = 15.0
    shrink: float = 0.72
    return_gap_pen_t1: float = 35.0

    # Strictly causal contextual HCA (on Elo-like scale, divided by 173.7178 internally)
    hca_init: float = 48.0
    hca_lr: float = 4.5
    hca_min: float = 0.0
    hca_max: float = 110.0
    covid_hca_mult: float = 0.45
    covid_hca_lr: float = 6.0


@dataclass
class CoreConfig:
    """Full Layer 1 Core configuration."""

    elo: EloConfig = field(default_factory=EloConfig)
    glicko2: Glicko2Config = field(default_factory=Glicko2Config)
    # Active model exposed in `core_*` columns: "elo", "glicko2", or "ensemble"
    active_model: str = "ensemble"
    # Ensemble weight on Elo (`1 - ensemble_w_elo` on Glicko-2); None => learn causally `< S`
    ensemble_w_elo: Optional[float] = 0.50
    # Calibration mode: "temp" (a * raw_logit), "platt_sym" (a * diff + c * hca), "platt_full"
    calibration_mode: str = "platt_sym"
    cal_min_samples: int = 120
    cal_reg: float = 0.01
    cal_prior_n: Optional[float] = None  # Bayesian 1/n regularization strength (e.g. 2.0 fixes asymptotic bias)
    cal_c_prior: float = 1.0
    cal_c_reg_mult: float = 0.15
    cal_tier_split: bool = False  # Optional split tier==1 vs tier>=2 for multi-tier segments
    cal_default_slope: float = 1.45
    cal_default_hca_slope: float = 1.45
    # Optional rolling window of prior seasons for calibrator (None = expanding window)
    cal_window_seasons: Optional[int] = None
    set_model_min_samples: int = 200
    set_model_max_samples: Optional[int] = 1500
    use_rd_set_model: bool = True
    segment_glicko_overrides: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _tier_prior(tier: int, tier2_gap: float, tier3_gap: float) -> float:
    if tier <= 1:
        return 1500.0
    if tier == 2:
        return 1500.0 - tier2_gap
    return 1500.0 - tier3_gap


@dataclass
class _EloTeamState:
    rating: float
    season_games: int = 0
    career_games: int = 0
    last_season_year: int = 0
    last_tier: int = 1
    is_newcomer_this_season: bool = False


class HybridMarginElo:
    """Model A: Continuous-Margin Hybrid Elo with Adaptive K, Tier Priors, and Causal Contextual HCA."""

    def __init__(self, cfg: Optional[EloConfig] = None) -> None:
        self.cfg = cfg or EloConfig()
        self.teams: Dict[Tuple[str, str], _EloTeamState] = {}
        self.seg_first_year: Dict[str, int] = {}
        self.seg_hca: Dict[str, float] = {}
        self.seg_covid_hca: Dict[str, float] = {}

    def _get_hca(self, seg: str, is_neutral: bool, is_covid: bool) -> float:
        if is_neutral:
            return 0.0
        base_hca = self.seg_hca.get(seg, self.cfg.hca_init)
        if is_covid:
            if seg not in self.seg_covid_hca:
                self.seg_covid_hca[seg] = base_hca * self.cfg.covid_hca_mult
            return self.seg_covid_hca[seg]
        return base_hca

    def _ensure_team(
        self, seg: str, club_id: str, season_year: int, tier: int
    ) -> _EloTeamState:
        if seg not in self.seg_first_year:
            self.seg_first_year[seg] = season_year
        if seg not in self.seg_hca:
            self.seg_hca[seg] = self.cfg.hca_init

        key = (seg, club_id)
        st = self.teams.get(key)
        prior = _tier_prior(tier, self.cfg.tier2_gap, self.cfg.tier3_gap)

        if st is None:
            is_inaugural = season_year == self.seg_first_year[seg]
            init_r = prior
            is_newcomer = False
            if not is_inaugural:
                is_newcomer = True
                if tier == 1:
                    init_r -= self.cfg.newcomer_pen_t1
                elif tier == 2:
                    init_r -= self.cfg.newcomer_pen_t2
            st = _EloTeamState(
                rating=init_r,
                season_games=0,
                career_games=0,
                last_season_year=season_year,
                last_tier=tier,
                is_newcomer_this_season=is_newcomer,
            )
            self.teams[key] = st
            return st

        if season_year > st.last_season_year:
            gap = season_year - st.last_season_year
            target = prior
            if gap >= 2 and tier == 1:
                target = prior - self.cfg.return_gap_pen_t1
            decay = self.cfg.shrink ** gap
            st.rating = target + decay * (st.rating - target)
            st.season_games = 0
            st.last_season_year = season_year
            st.last_tier = tier
            st.is_newcomer_this_season = gap >= 2
        return st

    def _team_k(self, st: _EloTeamState, is_tb: bool) -> float:
        c = self.cfg
        boost = 1.0 + c.early_boost * math.exp(-st.season_games / max(c.early_tau, 0.5))
        if st.is_newcomer_this_season or st.career_games < 10:
            boost += c.newcomer_k_boost * math.exp(-st.season_games / max(c.early_tau, 0.5))
        k = c.k_base * boost
        if is_tb:
            k *= c.tb_k_mult
        return k

    def run_causal(
        self,
        played_df: pd.DataFrame,
        scheduled_df: Optional[pd.DataFrame] = None,
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """
        Execute strictly daily-causal pass over `played_df` (must be sorted by date, match_id)
        and optionally score `scheduled_df` using final committed state.
        """
        self.teams.clear()
        self.seg_first_year.clear()
        self.seg_hca.clear()
        self.seg_covid_hca.clear()

        n = len(played_df)
        dates = played_df["date"].astype(str).tolist()
        segs = played_df["segment"].tolist()
        h_ids = played_df["home_club_id"].tolist()
        a_ids = played_df["away_club_id"].tolist()
        s_years = played_df["season_start_year"].to_numpy(dtype=np.int64)
        tiers = played_df["division_tier"].to_numpy(dtype=np.int64)
        neutrals = played_df["is_neutral_venue"].to_numpy(dtype=bool)
        covids = played_df["is_covid_empty_arena"].to_numpy(dtype=bool)
        h_sets = played_df["home_sets"].to_numpy(dtype=np.int64)
        a_sets = played_df["away_sets"].to_numpy(dtype=np.int64)
        pt_shares = played_df["home_point_share"].to_numpy(dtype=np.float64)

        elo_home_r = np.empty(n, dtype=np.float64)
        elo_away_r = np.empty(n, dtype=np.float64)
        elo_diff_logit = np.empty(n, dtype=np.float64)
        elo_hca_logit = np.empty(n, dtype=np.float64)
        elo_raw_logit = np.empty(n, dtype=np.float64)
        h_sg = np.empty(n, dtype=np.int64)
        a_sg = np.empty(n, dtype=np.int64)

        cfg = self.cfg
        day_start = 0
        while day_start < n:
            cur_date = dates[day_start]
            day_end = day_start + 1
            while day_end < n and dates[day_end] == cur_date:
                day_end += 1

            # Pass 1: Score ALL matches on cur_date strictly from state < cur_date
            day_cache: List[Tuple[_EloTeamState, _EloTeamState, float, float]] = []
            for i in range(day_start, day_end):
                seg = segs[i]
                sy = int(s_years[i])
                tr = int(tiers[i])
                sh = self._ensure_team(seg, h_ids[i], sy, tr)
                sa = self._ensure_team(seg, a_ids[i], sy, tr)
                hca_pts = self._get_hca(seg, bool(neutrals[i]), bool(covids[i]))

                elo_home_r[i] = sh.rating
                elo_away_r[i] = sa.rating
                d_logit = (sh.rating - sa.rating) * LN10_OVER_400
                h_logit = hca_pts * LN10_OVER_400
                elo_diff_logit[i] = d_logit
                elo_hca_logit[i] = h_logit
                elo_raw_logit[i] = d_logit + h_logit
                h_sg[i] = sh.season_games
                a_sg[i] = sa.season_games

                exp_s = _sigmoid_scalar(d_logit + h_logit)
                day_cache.append((sh, sa, exp_s, hca_pts))

            # Pass 2: Commit ALL matches on cur_date AFTER scoring the entire day
            # Accumulate rating deltas so multiple matches on same day for same club (if any) are order-invariant
            r_deltas: Dict[Tuple[str, str], float] = {}
            g_deltas: Dict[Tuple[str, str], int] = {}
            hca_deltas: Dict[str, float] = {}
            covid_hca_deltas: Dict[str, float] = {}

            for offset, i in enumerate(range(day_start, day_end)):
                sh, sa, exp_s, _ = day_cache[offset]
                seg = segs[i]
                hs_i = int(h_sets[i])
                as_i = int(a_sets[i])
                is_tb = (hs_i + as_i) == 5
                target = compute_continuous_target(
                    hs_i,
                    as_i,
                    float(pt_shares[i]),
                    w_pt=cfg.w_pt,
                    pt_logit_scale=cfg.pt_logit_scale,
                    tb_atten=cfg.tb_atten,
                    w_win=cfg.w_win,
                )
                resid = target - exp_s
                kh = self._team_k(sh, is_tb)
                ka = self._team_k(sa, is_tb)

                hk = (seg, h_ids[i])
                ak = (seg, a_ids[i])
                r_deltas[hk] = r_deltas.get(hk, 0.0) + kh * resid
                r_deltas[ak] = r_deltas.get(ak, 0.0) - ka * resid
                g_deltas[hk] = g_deltas.get(hk, 0) + 1
                g_deltas[ak] = g_deltas.get(ak, 0) + 1

                if not bool(neutrals[i]):
                    if bool(covids[i]):
                        covid_hca_deltas[seg] = covid_hca_deltas.get(seg, 0.0) + cfg.covid_hca_lr * resid
                    else:
                        hca_deltas[seg] = hca_deltas.get(seg, 0.0) + cfg.hca_lr * resid

            for key, dr in r_deltas.items():
                st = self.teams[key]
                st.rating += dr
                gd = g_deltas[key]
                st.season_games += gd
                st.career_games += gd

            for seg, dh in hca_deltas.items():
                self.seg_hca[seg] = float(
                    min(max(self.seg_hca[seg] + dh, cfg.hca_min), cfg.hca_max)
                )
            for seg, dhc in covid_hca_deltas.items():
                self.seg_covid_hca[seg] = float(
                    min(max(self.seg_covid_hca[seg] + dhc, 0.0), cfg.hca_max)
                )

            day_start = day_end

        played_out = pd.DataFrame(
            {
                "match_id": played_df["match_id"].values,
                "elo_home_rating": elo_home_r,
                "elo_away_rating": elo_away_r,
                "elo_diff_logit": elo_diff_logit,
                "elo_hca_logit": elo_hca_logit,
                "elo_raw_logit": elo_raw_logit,
                "home_season_games": h_sg,
                "away_season_games": a_sg,
            },
            index=played_df.index,
        )

        sched_out: Optional[pd.DataFrame] = None
        if scheduled_df is not None and len(scheduled_df) > 0:
            m = len(scheduled_df)
            s_hr = np.empty(m, dtype=np.float64)
            s_ar = np.empty(m, dtype=np.float64)
            s_dl = np.empty(m, dtype=np.float64)
            s_hl = np.empty(m, dtype=np.float64)
            s_rl = np.empty(m, dtype=np.float64)
            s_hsg = np.empty(m, dtype=np.int64)
            s_asg = np.empty(m, dtype=np.int64)

            s_segs = scheduled_df["segment"].tolist()
            s_hids = scheduled_df["home_club_id"].tolist()
            s_aids = scheduled_df["away_club_id"].tolist()
            s_sy = scheduled_df["season_start_year"].to_numpy(dtype=np.int64)
            s_tr = scheduled_df["division_tier"].to_numpy(dtype=np.int64)
            s_neu = scheduled_df["is_neutral_venue"].to_numpy(dtype=bool)
            s_cov = scheduled_df["is_covid_empty_arena"].to_numpy(dtype=bool)

            for i in range(m):
                seg = s_segs[i]
                sy = int(s_sy[i])
                tr = int(s_tr[i])
                sh = self._ensure_team(seg, s_hids[i], sy, tr)
                sa = self._ensure_team(seg, s_aids[i], sy, tr)
                hca_pts = self._get_hca(seg, bool(s_neu[i]), bool(s_cov[i]))
                s_hr[i] = sh.rating
                s_ar[i] = sa.rating
                d_l = (sh.rating - sa.rating) * LN10_OVER_400
                h_l = hca_pts * LN10_OVER_400
                s_dl[i] = d_l
                s_hl[i] = h_l
                s_rl[i] = d_l + h_l
                s_hsg[i] = sh.season_games
                s_asg[i] = sa.season_games

            sched_out = pd.DataFrame(
                {
                    "match_id": scheduled_df["match_id"].values,
                    "elo_home_rating": s_hr,
                    "elo_away_rating": s_ar,
                    "elo_diff_logit": s_dl,
                    "elo_hca_logit": s_hl,
                    "elo_raw_logit": s_rl,
                    "home_season_games": s_hsg,
                    "away_season_games": s_asg,
                },
                index=scheduled_df.index,
            )

        return played_out, sched_out


def _glicko2_g(phi: float) -> float:
    return 1.0 / math.sqrt(1.0 + 3.0 * phi * phi / PI_SQ)


def _glicko2_solve_volatility(
    phi: float, sigma: float, delta: float, v: float, tau: float
) -> float:
    """Standard Glickman (2012) Illinois root-finder for updated volatility sigma'."""
    a = math.log(sigma * sigma)
    phi_sq = phi * phi
    delta_sq = delta * delta
    tau_sq = tau * tau
    eps = 1e-6

    def f(x: float) -> float:
        ex = math.exp(x)
        num = ex * (delta_sq - phi_sq - v - ex)
        den = 2.0 * (phi_sq + v + ex) ** 2
        return (num / den) - ((x - a) / tau_sq)

    A = a
    if delta_sq > phi_sq + v:
        B = math.log(delta_sq - phi_sq - v)
    else:
        k = 1
        while f(a - k * tau) < 0.0 and k < 30:
            k += 1
        B = a - k * tau

    fA = f(A)
    fB = f(B)
    for _ in range(30):
        if abs(B - A) <= eps:
            break
        if abs(fB - fA) < 1e-15:
            break
        C = A + (A - B) * fA / (fB - fA)
        fC = f(C)
        if fC * fB <= 0.0:
            A = B
            fA = fB
        else:
            fA *= 0.5
        B = C
        fB = fC

    return float(min(max(math.exp(A * 0.5), 0.01), 0.25))


@dataclass
class _Glicko2TeamState:
    mu: float
    phi: float
    sigma: float
    season_games: int = 0
    career_games: int = 0
    last_season_year: int = 0
    last_tier: int = 1


class Glicko2ContinuousMargin:
    """Model B: Continuous-Margin Glicko-2 with Daily Rating Periods & Contextual HCA."""

    def __init__(
        self,
        cfg: Optional[Glicko2Config] = None,
        segment_overrides: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        self.cfg = cfg or Glicko2Config()
        self.segment_overrides = dict(segment_overrides or {})
        self._seg_cfgs: Dict[str, Glicko2Config] = {}
        self.teams: Dict[Tuple[str, str], _Glicko2TeamState] = {}
        self.seg_first_year: Dict[str, int] = {}
        self.seg_hca: Dict[str, float] = {}
        self.seg_covid_hca: Dict[str, float] = {}

    def _get_seg_cfg(self, seg: str) -> Glicko2Config:
        cached = self._seg_cfgs.get(seg)
        if cached is not None:
            return cached
        ov = self.segment_overrides.get(seg)
        if not ov:
            self._seg_cfgs[seg] = self.cfg
            return self.cfg
        base_d = asdict(self.cfg)
        for k, v in ov.items():
            if k in base_d:
                base_d[k] = v
        seg_cfg = Glicko2Config(**base_d)
        self._seg_cfgs[seg] = seg_cfg
        return seg_cfg

    def _get_hca_pts(self, seg: str, is_neutral: bool, is_covid: bool) -> float:
        if is_neutral:
            return 0.0
        c = self._get_seg_cfg(seg)
        base_hca = self.seg_hca.get(seg, c.hca_init)
        if is_covid:
            if seg not in self.seg_covid_hca:
                self.seg_covid_hca[seg] = base_hca * c.covid_hca_mult
            return self.seg_covid_hca[seg]
        return base_hca

    def _ensure_team(
        self, seg: str, club_id: str, season_year: int, tier: int
    ) -> _Glicko2TeamState:
        c = self._get_seg_cfg(seg)
        if seg not in self.seg_first_year:
            self.seg_first_year[seg] = season_year
        if seg not in self.seg_hca:
            self.seg_hca[seg] = c.hca_init

        key = (seg, club_id)
        st = self.teams.get(key)
        prior_elo = _tier_prior(tier, c.tier2_gap, c.tier3_gap)

        if st is None:
            is_inaugural = season_year == self.seg_first_year[seg]
            init_elo = prior_elo
            init_rd = c.init_rd
            if not is_inaugural:
                init_rd = c.newcomer_rd
                if tier == 1:
                    init_elo -= c.newcomer_pen_t1
                elif tier == 2:
                    init_elo -= c.newcomer_pen_t2
            st = _Glicko2TeamState(
                mu=(init_elo - 1500.0) / GLICKO2_SCALE,
                phi=init_rd / GLICKO2_SCALE,
                sigma=c.init_sigma,
                season_games=0,
                career_games=0,
                last_season_year=season_year,
                last_tier=tier,
            )
            self.teams[key] = st
            return st

        if season_year > st.last_season_year:
            gap = season_year - st.last_season_year
            target_elo = prior_elo
            if gap >= 2 and tier == 1:
                target_elo = prior_elo - c.return_gap_pen_t1
            target_mu = (target_elo - 1500.0) / GLICKO2_SCALE
            decay = c.shrink ** gap
            st.mu = target_mu + decay * (st.mu - target_mu)

            # Off-season RD inflation per elapsed season
            cur_rd = st.phi * GLICKO2_SCALE
            new_rd = math.sqrt(cur_rd * cur_rd + gap * (c.offseason_rd_add ** 2))
            new_rd = min(max(new_rd, c.min_rd), c.max_rd)
            st.phi = new_rd / GLICKO2_SCALE
            st.season_games = 0
            st.last_season_year = season_year
            st.last_tier = tier
        return st

    def run_causal(
        self,
        played_df: pd.DataFrame,
        scheduled_df: Optional[pd.DataFrame] = None,
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        self.teams.clear()
        self.seg_first_year.clear()
        self.seg_hca.clear()
        self.seg_covid_hca.clear()

        n = len(played_df)
        dates = played_df["date"].astype(str).tolist()
        segs = played_df["segment"].tolist()
        h_ids = played_df["home_club_id"].tolist()
        a_ids = played_df["away_club_id"].tolist()
        s_years = played_df["season_start_year"].to_numpy(dtype=np.int64)
        tiers = played_df["division_tier"].to_numpy(dtype=np.int64)
        neutrals = played_df["is_neutral_venue"].to_numpy(dtype=bool)
        covids = played_df["is_covid_empty_arena"].to_numpy(dtype=bool)
        h_sets = played_df["home_sets"].to_numpy(dtype=np.int64)
        a_sets = played_df["away_sets"].to_numpy(dtype=np.int64)
        pt_shares = played_df["home_point_share"].to_numpy(dtype=np.float64)

        g_home_r = np.empty(n, dtype=np.float64)
        g_away_r = np.empty(n, dtype=np.float64)
        g_home_rd = np.empty(n, dtype=np.float64)
        g_away_rd = np.empty(n, dtype=np.float64)
        g_diff_logit = np.empty(n, dtype=np.float64)
        g_hca_logit = np.empty(n, dtype=np.float64)
        g_raw_logit = np.empty(n, dtype=np.float64)

        cfg = self.cfg
        min_phi = cfg.min_rd / GLICKO2_SCALE
        max_phi = cfg.max_rd / GLICKO2_SCALE

        day_start = 0
        while day_start < n:
            cur_date = dates[day_start]
            day_end = day_start + 1
            while day_end < n and dates[day_end] == cur_date:
                day_end += 1

            # Pass 1: Score ALL matches on cur_date strictly from pre-day state
            # Also collect per-team rating-period observations for daily batch update
            day_obs: Dict[Tuple[str, str], List[Tuple[float, float, float, float, float]]] = {}
            hca_deltas: Dict[str, float] = {}
            covid_hca_deltas: Dict[str, float] = {}

            for i in range(day_start, day_end):
                seg = segs[i]
                sy = int(s_years[i])
                tr = int(tiers[i])
                sh = self._ensure_team(seg, h_ids[i], sy, tr)
                sa = self._ensure_team(seg, a_ids[i], sy, tr)
                hca_pts = self._get_hca_pts(seg, bool(neutrals[i]), bool(covids[i]))
                hca_mu = hca_pts / GLICKO2_SCALE

                g_home_r[i] = 1500.0 + sh.mu * GLICKO2_SCALE
                g_away_r[i] = 1500.0 + sa.mu * GLICKO2_SCALE
                g_home_rd[i] = sh.phi * GLICKO2_SCALE
                g_away_rd[i] = sa.phi * GLICKO2_SCALE

                phi_comb = math.sqrt(sh.phi * sh.phi + sa.phi * sa.phi)
                g_comb = _glicko2_g(phi_comb)
                d_logit = g_comb * (sh.mu - sa.mu)
                h_logit = g_comb * hca_mu
                g_diff_logit[i] = d_logit
                g_hca_logit[i] = h_logit
                g_raw_logit[i] = d_logit + h_logit

                # Prepare batch observations using pre-day opponent states
                seg_cfg = self._get_seg_cfg(seg)
                hs_i = int(h_sets[i])
                as_i = int(a_sets[i])
                is_tb = (hs_i + as_i) == 5
                obs_w = seg_cfg.tb_weight if is_tb else 1.0
                pt_i = float(pt_shares[i])
                has_pt = math.isfinite(pt_i)
                obs_mvs = (
                    seg_cfg.margin_var_scale
                    if has_pt
                    else (
                        seg_cfg.margin_var_scale_nopt
                        if seg_cfg.margin_var_scale_nopt is not None
                        else seg_cfg.margin_var_scale
                    )
                )
                target = compute_continuous_target(
                    hs_i,
                    as_i,
                    pt_i,
                    w_pt=seg_cfg.w_pt,
                    pt_logit_scale=seg_cfg.pt_logit_scale,
                    tb_atten=seg_cfg.tb_atten,
                    w_win=seg_cfg.w_win,
                )

                # Expected score for home (using opponent's g(phi_a)) and away (using g(phi_h))
                g_a = _glicko2_g(sa.phi)
                g_h = _glicko2_g(sh.phi)
                e_home = _sigmoid_scalar(g_a * (sh.mu + hca_mu - sa.mu))
                e_away = _sigmoid_scalar(g_h * (sa.mu - (sh.mu + hca_mu)))

                hk = (seg, h_ids[i])
                ak = (seg, a_ids[i])
                day_obs.setdefault(hk, []).append((g_a, e_home, target, obs_w, obs_mvs))
                day_obs.setdefault(ak, []).append((g_h, e_away, 1.0 - target, obs_w, obs_mvs))

                # Online causal HCA residual using symmetric prediction
                if not bool(neutrals[i]):
                    e_sym = _sigmoid_scalar(d_logit + h_logit)
                    resid = target - e_sym
                    if bool(covids[i]):
                        covid_hca_deltas[seg] = covid_hca_deltas.get(seg, 0.0) + seg_cfg.covid_hca_lr * resid
                    else:
                        hca_deltas[seg] = hca_deltas.get(seg, 0.0) + seg_cfg.hca_lr * resid

            # Pass 2: Commit daily Glicko-2 batch updates AFTER scoring entire day
            for key, obs_list in day_obs.items():
                seg_k = key[0]
                seg_cfg = self._get_seg_cfg(seg_k)
                min_phi_k = seg_cfg.min_rd / GLICKO2_SCALE
                max_phi_k = seg_cfg.max_rd / GLICKO2_SCALE
                st = self.teams[key]
                inv_v = 0.0
                grad_sum = 0.0
                for g_opp, exp_s, s_val, w_obs, mvs_obs in obs_list:
                    inv_v += (w_obs / mvs_obs) * (g_opp * g_opp) * exp_s * (1.0 - exp_s)
                    grad_sum += (w_obs / mvs_obs) * g_opp * (s_val - exp_s)

                if inv_v > 1e-12:
                    v = 1.0 / inv_v
                    delta = v * grad_sum
                    sigma_new = _glicko2_solve_volatility(st.phi, st.sigma, delta, v, seg_cfg.tau)
                    phi_star = math.sqrt(st.phi * st.phi + sigma_new * sigma_new)
                    phi_new = 1.0 / math.sqrt((1.0 / (phi_star * phi_star)) + inv_v)
                    phi_new = min(max(phi_new, min_phi_k), max_phi_k)
                    mu_new = st.mu + (phi_new * phi_new) * grad_sum
                    st.mu = mu_new
                    st.phi = phi_new
                    st.sigma = sigma_new

                st.season_games += len(obs_list)
                st.career_games += len(obs_list)

            for seg, dh in hca_deltas.items():
                sc = self._get_seg_cfg(seg)
                self.seg_hca[seg] = float(
                    min(max(self.seg_hca[seg] + dh, sc.hca_min), sc.hca_max)
                )
            for seg, dhc in covid_hca_deltas.items():
                sc = self._get_seg_cfg(seg)
                self.seg_covid_hca[seg] = float(
                    min(max(self.seg_covid_hca[seg] + dhc, 0.0), sc.hca_max)
                )

            day_start = day_end

        played_out = pd.DataFrame(
            {
                "match_id": played_df["match_id"].values,
                "glicko_home_rating": g_home_r,
                "glicko_away_rating": g_away_r,
                "glicko_home_rd": g_home_rd,
                "glicko_away_rd": g_away_rd,
                "glicko_diff_logit": g_diff_logit,
                "glicko_hca_logit": g_hca_logit,
                "glicko_raw_logit": g_raw_logit,
            },
            index=played_df.index,
        )

        sched_out: Optional[pd.DataFrame] = None
        if scheduled_df is not None and len(scheduled_df) > 0:
            m = len(scheduled_df)
            s_hr = np.empty(m, dtype=np.float64)
            s_ar = np.empty(m, dtype=np.float64)
            s_hrd = np.empty(m, dtype=np.float64)
            s_ard = np.empty(m, dtype=np.float64)
            s_dl = np.empty(m, dtype=np.float64)
            s_hl = np.empty(m, dtype=np.float64)
            s_rl = np.empty(m, dtype=np.float64)

            s_segs = scheduled_df["segment"].tolist()
            s_hids = scheduled_df["home_club_id"].tolist()
            s_aids = scheduled_df["away_club_id"].tolist()
            s_sy = scheduled_df["season_start_year"].to_numpy(dtype=np.int64)
            s_tr = scheduled_df["division_tier"].to_numpy(dtype=np.int64)
            s_neu = scheduled_df["is_neutral_venue"].to_numpy(dtype=bool)
            s_cov = scheduled_df["is_covid_empty_arena"].to_numpy(dtype=bool)

            for i in range(m):
                seg = s_segs[i]
                sy = int(s_sy[i])
                tr = int(s_tr[i])
                sh = self._ensure_team(seg, s_hids[i], sy, tr)
                sa = self._ensure_team(seg, s_aids[i], sy, tr)
                hca_pts = self._get_hca_pts(seg, bool(s_neu[i]), bool(s_cov[i]))
                hca_mu = hca_pts / GLICKO2_SCALE

                s_hr[i] = 1500.0 + sh.mu * GLICKO2_SCALE
                s_ar[i] = 1500.0 + sa.mu * GLICKO2_SCALE
                s_hrd[i] = sh.phi * GLICKO2_SCALE
                s_ard[i] = sa.phi * GLICKO2_SCALE
                g_comb = _glicko2_g(math.sqrt(sh.phi * sh.phi + sa.phi * sa.phi))
                d_l = g_comb * (sh.mu - sa.mu)
                h_l = g_comb * hca_mu
                s_dl[i] = d_l
                s_hl[i] = h_l
                s_rl[i] = d_l + h_l

            sched_out = pd.DataFrame(
                {
                    "match_id": scheduled_df["match_id"].values,
                    "glicko_home_rating": s_hr,
                    "glicko_away_rating": s_ar,
                    "glicko_home_rd": s_hrd,
                    "glicko_away_rd": s_ard,
                    "glicko_diff_logit": s_dl,
                    "glicko_hca_logit": s_hl,
                    "glicko_raw_logit": s_rl,
                },
                index=scheduled_df.index,
            )

        return played_out, sched_out


def _fit_logistic_calibrator(
    diff_logit: np.ndarray,
    hca_logit: np.ndarray,
    is_neutral: np.ndarray,
    y_home: np.ndarray,
    mode: str = "platt_sym",
    reg: float = 0.01,
    default_slope: float = 1.45,
    default_hca_slope: float = 1.45,
    min_samples: int = 120,
    prior_n: Optional[float] = None,
    c_prior: float = 1.0,
    c_reg_mult: float = 0.15,
) -> Dict[str, float]:
    """
    Fit strictly pre-season probability calibrator on historical `< S` matches.
    Modes:
      - "temp":       logit = a * (diff_logit + hca_logit)
      - "platt_sym":  logit = a * diff_logit + c * hca_logit  (exact 0.5 symmetry on neutral!)
      - "platt_full": logit = a * diff_logit + c * hca_logit + b * (1 - is_neutral)

    When `prior_n` is set (Stage 3 fix 1A), L2 penalty scales as `prior_n / max(n, 50)`
    so prior bias vanishes asymptotically and `c` is not artificially pulled toward 1.45.
    """
    valid = np.isfinite(diff_logit) & np.isfinite(hca_logit) & np.isfinite(y_home)
    d = diff_logit[valid]
    h = hca_logit[valid]
    neu = is_neutral[valid].astype(np.float64)
    y = y_home[valid]

    if len(y) < min_samples:
        return {"a": default_slope, "c": default_hca_slope, "b": 0.0, "n": int(len(y))}

    non_neu = 1.0 - neu
    raw = d + h
    if prior_n is not None:
        lam_a = float(prior_n) / max(float(len(y)), 50.0)
        lam_c = lam_a * float(c_reg_mult)
        c_tgt = float(c_prior)
    else:
        lam_a = float(reg)
        lam_c = float(reg)
        c_tgt = float(default_hca_slope)

    if mode == "temp":
        def obj_t(params: np.ndarray) -> float:
            a = float(params[0])
            z = a * raw
            nll = float(np.mean(np.logaddexp(0.0, z) - y * z))
            pen = lam_a * (a - default_slope) ** 2
            return nll + pen

        res = minimize(obj_t, x0=np.array([default_slope]), bounds=[(0.2, 4.0)], method="L-BFGS-B")
        a_opt = float(res.x[0]) if np.isfinite(res.x[0]) else default_slope
        return {"a": a_opt, "c": a_opt, "b": 0.0, "n": int(len(y))}

    if mode == "platt_sym":
        def obj_s(params: np.ndarray) -> float:
            a, c = float(params[0]), float(params[1])
            z = a * d + c * h
            nll = float(np.mean(np.logaddexp(0.0, z) - y * z))
            pen = lam_a * ((a - default_slope) ** 2) + lam_c * ((c - c_tgt) ** 2)
            return nll + pen

        res = minimize(
            obj_s,
            x0=np.array([default_slope, c_tgt]),
            bounds=[(0.2, 4.0), (0.0, 4.0)],
            method="L-BFGS-B",
        )
        a_opt = float(res.x[0]) if np.isfinite(res.x[0]) else default_slope
        c_opt = float(res.x[1]) if np.isfinite(res.x[1]) else c_tgt
        return {"a": a_opt, "c": c_opt, "b": 0.0, "n": int(len(y))}

    # platt_full (intercept only applied on non-neutral venues to preserve neutral symmetry)
    def obj_f(params: np.ndarray) -> float:
        a, c, b = float(params[0]), float(params[1]), float(params[2])
        z = a * d + c * h + b * non_neu
        nll = float(np.mean(np.logaddexp(0.0, z) - y * z))
        pen = lam_a * ((a - default_slope) ** 2) + lam_c * ((c - c_tgt) ** 2) + 2.0 * lam_a * b * b
        return nll + pen

    res = minimize(
        obj_f,
        x0=np.array([default_slope, c_tgt, 0.0]),
        bounds=[(0.2, 4.0), (0.0, 4.0), (-0.6, 0.6)],
        method="L-BFGS-B",
    )
    a_opt = float(res.x[0]) if np.isfinite(res.x[0]) else default_slope
    c_opt = float(res.x[1]) if np.isfinite(res.x[1]) else c_tgt
    b_opt = float(res.x[2]) if np.isfinite(res.x[2]) else 0.0
    return {"a": a_opt, "c": c_opt, "b": b_opt, "n": int(len(y))}


def fit_causal_tail_alpha(
    cal_logit: np.ndarray,
    y_home: np.ndarray,
    *,
    tail_thr: float = 1.3862943611198906,
    prior_alpha: float = 0.06,
    reg: float = 0.008,
    min_samples: int = 350,
    max_alpha: float = 0.22,
) -> float:
    """
    Strictly causal walk-forward fitter for 80%+ tail overconfidence compression (`tail_alpha`).
    Minimizes L2-regularized NLL on historical `< S` calibrated logits while leaving `|z| <= tail_thr` untouched.
    """
    z = np.asarray(cal_logit, dtype=np.float64)
    y = np.asarray(y_home, dtype=np.float64)
    valid = np.isfinite(z) & np.isfinite(y)
    z, y = z[valid], y[valid]
    if len(y) < min_samples or int(np.sum(np.abs(z) > tail_thr)) < 50:
        return float(prior_alpha)

    az = np.abs(z)
    sgn = np.sign(z)
    exc_pow = np.power(np.maximum(0.0, az - float(tail_thr)), 1.35)

    def _obj(params: np.ndarray) -> float:
        a = float(params[0])
        zc = sgn * (az - a * exc_pow)
        nll = float(np.mean(np.logaddexp(0.0, zc) - y * zc))
        return nll + float(reg) * ((a - float(prior_alpha)) ** 2)

    res = minimize(_obj, x0=np.array([float(prior_alpha)]), bounds=[(0.0, float(max_alpha))], method="L-BFGS-B")
    return round(float(res.x[0]) if np.isfinite(res.x[0]) else float(prior_alpha), 4)


def _apply_calibrator(
    diff_logit: np.ndarray,
    hca_logit: np.ndarray,
    is_neutral: np.ndarray,
    params: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray]:
    non_neu = 1.0 - is_neutral.astype(np.float64)
    cal_hca = params["c"] * hca_logit + params["b"] * non_neu
    cal_logit = params["a"] * diff_logit + cal_hca
    tail_alpha = float(params.get("tail_alpha", 0.0) or 0.0)
    if tail_alpha > 0.0:
        # Strictly pre-season calibrated 80%+ tail overconfidence compression (verified on PL_M Val + Holdout)
        thr = float(params.get("tail_thr", 1.3862943611198906))  # logit(0.80)
        az = np.abs(cal_logit)
        excess = np.maximum(0.0, az - thr)
        cal_logit = np.sign(cal_logit) * (az - tail_alpha * np.power(excess, 1.35))
    return cal_logit, cal_hca


def _fit_ensemble_weight(
    elo_logit: np.ndarray,
    glicko_logit: np.ndarray,
    y_home: np.ndarray,
    reg: float = 0.005,
    min_samples: int = 200,
    prior_n: Optional[float] = None,
) -> float:
    """Learn strictly causal convex blend weight `w_elo in [0, 1]` on prior seasons `< S`."""
    valid = np.isfinite(elo_logit) & np.isfinite(glicko_logit) & np.isfinite(y_home)
    el = elo_logit[valid]
    gl = glicko_logit[valid]
    y = y_home[valid]
    if len(y) < min_samples:
        return 0.50

    lam = (float(prior_n) / max(float(len(y)), 50.0)) if prior_n is not None else float(reg)

    def obj(params: np.ndarray) -> float:
        w = float(params[0])
        z = w * el + (1.0 - w) * gl
        nll = float(np.mean(np.logaddexp(0.0, z) - y * z))
        return nll + lam * (w - 0.5) ** 2

    res = minimize(obj, x0=np.array([0.5]), bounds=[(0.0, 1.0)], method="L-BFGS-B")
    return float(res.x[0]) if np.isfinite(res.x[0]) else 0.50


def run_walkforward_calibration_and_sets(
    played_df: pd.DataFrame,
    elo_played: pd.DataFrame,
    glicko_played: pd.DataFrame,
    cfg: CoreConfig,
    scheduled_df: Optional[pd.DataFrame] = None,
    elo_sched: Optional[pd.DataFrame] = None,
    glicko_sched: Optional[pd.DataFrame] = None,
    fit_set_model: bool = True,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
    """
    Expanding-season walk-forward pre-season calibration + CoherentBo5SetModel fitting.

    For every `(segment, season S)`:
      1. Fit Elo calibrator, Glicko-2 calibrator, and optional Ensemble weight ONLY on seasons `< S`.
      2. Score season S with those pre-season calibrators.
      3. Fit `CoherentBo5SetModel` ONLY on seasons `< S` (using strictly `< S` calibrated p_home)
         and generate coherent exact-score & handicap probabilities for season S.
    For `scheduled_df` (e.g. PL_M 2026-27), reuses the exact pre-season calibrator & set model
    fitted on seasons `< 2026-27`!
    """
    n = len(played_df)
    elo_cal_logit = np.empty(n, dtype=np.float64)
    elo_cal_hca = np.empty(n, dtype=np.float64)
    glicko_cal_logit = np.empty(n, dtype=np.float64)
    glicko_cal_hca = np.empty(n, dtype=np.float64)
    ens_cal_logit = np.empty(n, dtype=np.float64)
    ens_cal_hca = np.empty(n, dtype=np.float64)

    core_p_exact = np.empty((n, 6), dtype=np.float64)
    core_p_home_out = np.empty(n, dtype=np.float64)
    core_p_hm15 = np.empty(n, dtype=np.float64)
    core_p_am15 = np.empty(n, dtype=np.float64)
    core_p_3s = np.empty(n, dtype=np.float64)
    core_p_4s = np.empty(n, dtype=np.float64)
    core_p_5s = np.empty(n, dtype=np.float64)

    e_diff = elo_played["elo_diff_logit"].to_numpy(dtype=np.float64)
    e_hca = elo_played["elo_hca_logit"].to_numpy(dtype=np.float64)
    g_diff = glicko_played["glicko_diff_logit"].to_numpy(dtype=np.float64)
    g_hca = glicko_played["glicko_hca_logit"].to_numpy(dtype=np.float64)
    g_rd_rss = np.hypot(
        glicko_played["glicko_home_rd"].to_numpy(dtype=np.float64),
        glicko_played["glicko_away_rd"].to_numpy(dtype=np.float64),
    )
    neu = played_df["is_neutral_venue"].to_numpy(dtype=bool)
    tiers = played_df["division_tier"].to_numpy(dtype=np.int64)
    y_home = played_df["y_home"].to_numpy(dtype=np.float64)
    y_exact = played_df["y_exact_idx"].to_numpy(dtype=np.int64)
    segs = played_df["segment"].to_numpy()
    seasons = played_df["season"].astype(str).to_numpy()

    def _fit_tier_aware_cal(
        d_arr: np.ndarray,
        h_arr: np.ndarray,
        hist_m: np.ndarray,
    ) -> Dict[str, Any]:
        base_cal = _fit_logistic_calibrator(
            d_arr[hist_m],
            h_arr[hist_m],
            neu[hist_m],
            y_home[hist_m],
            mode=cfg.calibration_mode,
            reg=cfg.cal_reg,
            default_slope=cfg.cal_default_slope,
            default_hca_slope=cfg.cal_default_hca_slope,
            min_samples=cfg.cal_min_samples,
            prior_n=cfg.cal_prior_n,
            c_prior=cfg.cal_c_prior,
            c_reg_mult=cfg.cal_c_reg_mult,
        )
        if not cfg.cal_tier_split:
            return {"base": base_cal, "t1": None, "t2p": None}
        hm_t1 = hist_m & (tiers == 1)
        hm_t2p = hist_m & (tiers >= 2)
        t1_cal = (
            _fit_logistic_calibrator(
                d_arr[hm_t1],
                h_arr[hm_t1],
                neu[hm_t1],
                y_home[hm_t1],
                mode=cfg.calibration_mode,
                reg=cfg.cal_reg,
                default_slope=base_cal["a"],
                default_hca_slope=base_cal["c"],
                min_samples=150,
                prior_n=cfg.cal_prior_n,
                c_prior=base_cal["c"],
                c_reg_mult=cfg.cal_c_reg_mult,
            )
            if int(hm_t1.sum()) >= 150
            else None
        )
        t2p_cal = (
            _fit_logistic_calibrator(
                d_arr[hm_t2p],
                h_arr[hm_t2p],
                neu[hm_t2p],
                y_home[hm_t2p],
                mode=cfg.calibration_mode,
                reg=cfg.cal_reg,
                default_slope=base_cal["a"],
                default_hca_slope=base_cal["c"],
                min_samples=150,
                prior_n=cfg.cal_prior_n,
                c_prior=base_cal["c"],
                c_reg_mult=cfg.cal_c_reg_mult,
            )
            if int(hm_t2p.sum()) >= 150
            else None
        )
        return {"base": base_cal, "t1": t1_cal, "t2p": t2p_cal}

    def _apply_tier_aware_cal(
        d_sub: np.ndarray,
        h_sub: np.ndarray,
        neu_sub: np.ndarray,
        tier_sub: np.ndarray,
        cal_bundle: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray]:
        z_out, h_out = _apply_calibrator(d_sub, h_sub, neu_sub, cal_bundle["base"])
        if cal_bundle.get("t1") is not None:
            m1 = tier_sub == 1
            if np.any(m1):
                z1, h1 = _apply_calibrator(d_sub[m1], h_sub[m1], neu_sub[m1], cal_bundle["t1"])
                z_out[m1], h_out[m1] = z1, h1
        if cal_bundle.get("t2p") is not None:
            m2 = tier_sub >= 2
            if np.any(m2):
                z2, h2 = _apply_calibrator(d_sub[m2], h_sub[m2], neu_sub[m2], cal_bundle["t2p"])
                z_out[m2], h_out[m2] = z2, h2
        return z_out, h_out

    cal_log: Dict[str, Any] = {}
    # Store season-level pre-season fitted artifacts so scheduled matches reuse exact `< S` fit
    fitted_artifacts: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for seg in sorted(pd.unique(segs)):
        seg_mask = segs == seg
        seg_seasons = sorted(pd.unique(seasons[seg_mask]))
        cal_log[seg] = {}

        for s_idx, sea in enumerate(seg_seasons):
            cur_mask = seg_mask & (seasons == sea)
            if cfg.cal_window_seasons is not None and s_idx > cfg.cal_window_seasons:
                prior_seas = seg_seasons[s_idx - cfg.cal_window_seasons : s_idx]
            else:
                prior_seas = seg_seasons[:s_idx]

            if len(prior_seas) > 0:
                hist_mask = seg_mask & np.isin(seasons, prior_seas)
            else:
                hist_mask = np.zeros(n, dtype=bool)

            # 1. Fit pre-season probability calibrators strictly on `< sea`
            elo_cal_b = _fit_tier_aware_cal(e_diff, e_hca, hist_mask)
            glicko_cal_b = _fit_tier_aware_cal(g_diff, g_hca, hist_mask)
            elo_cal = elo_cal_b["base"]
            glicko_cal = glicko_cal_b["base"]

            # 2. Ensemble weight (fixed or strictly causal `< sea` fit)
            if cfg.ensemble_w_elo is not None:
                w_elo = float(cfg.ensemble_w_elo)
            else:
                if hist_mask.sum() >= cfg.cal_min_samples:
                    w_elo = _fit_ensemble_weight(
                        elo_cal_logit[hist_mask],
                        glicko_cal_logit[hist_mask],
                        y_home[hist_mask],
                        prior_n=cfg.cal_prior_n,
                    )
                else:
                    w_elo = 0.50

            # Score current season S
            el_z, el_h = _apply_tier_aware_cal(
                e_diff[cur_mask], e_hca[cur_mask], neu[cur_mask], tiers[cur_mask], elo_cal_b
            )
            gl_z, gl_h = _apply_tier_aware_cal(
                g_diff[cur_mask], g_hca[cur_mask], neu[cur_mask], tiers[cur_mask], glicko_cal_b
            )
            en_z = w_elo * el_z + (1.0 - w_elo) * gl_z
            en_h = w_elo * el_h + (1.0 - w_elo) * gl_h

            elo_cal_logit[cur_mask] = el_z
            elo_cal_hca[cur_mask] = el_h
            glicko_cal_logit[cur_mask] = gl_z
            glicko_cal_hca[cur_mask] = gl_h
            ens_cal_logit[cur_mask] = en_z
            ens_cal_hca[cur_mask] = en_h

            # Select active model logit for set-score projection
            if cfg.active_model == "elo":
                active_z_cur, active_h_cur = el_z, el_h
                active_hist_z = elo_cal_logit[hist_mask]
                active_hist_h = elo_cal_hca[hist_mask]
            elif cfg.active_model == "glicko2":
                active_z_cur, active_h_cur = gl_z, gl_h
                active_hist_z = glicko_cal_logit[hist_mask]
                active_hist_h = glicko_cal_hca[hist_mask]
            else:
                active_z_cur, active_h_cur = en_z, en_h
                active_hist_z = ens_cal_logit[hist_mask]
                active_hist_h = ens_cal_hca[hist_mask]

            # 3. Fit CoherentBo5SetModel strictly on prior seasons `< sea`
            set_mdl = CoherentBo5SetModel()
            if fit_set_model:
                n_hist = int(hist_mask.sum())
                if n_hist >= cfg.set_model_min_samples:
                    ph_hist = _sigmoid_arr(active_hist_z)
                    ye_hist = y_exact[hist_mask]
                    ha_hist = active_hist_h
                    rd_hist = g_rd_rss[hist_mask] if cfg.use_rd_set_model else None
                    set_mdl.fit(
                        ph_hist,
                        ye_hist,
                        hca_match_logit=ha_hist,
                        rd_rss=rd_hist,
                        max_samples=cfg.set_model_max_samples,
                        fit_c_rd=cfg.use_rd_set_model,
                    )
                set_pred = set_mdl.predict_from_match_prob(
                    _sigmoid_arr(active_z_cur),
                    hca_match_logit=active_h_cur,
                    rd_rss=g_rd_rss[cur_mask] if cfg.use_rd_set_model else None,
                )
                core_p_exact[cur_mask] = set_pred["p_exact"]
                core_p_home_out[cur_mask] = set_pred["p_home"]
                core_p_hm15[cur_mask] = set_pred["p_home_m15"]
                core_p_am15[cur_mask] = set_pred["p_away_m15"]
                core_p_3s[cur_mask] = set_pred["p_3sets"]
                core_p_4s[cur_mask] = set_pred["p_4sets"]
                core_p_5s[cur_mask] = set_pred["p_5sets"]
            else:
                core_p_home_out[cur_mask] = _sigmoid_arr(active_z_cur)
                core_p_exact[cur_mask] = np.nan
                core_p_hm15[cur_mask] = np.nan
                core_p_am15[cur_mask] = np.nan
                core_p_3s[cur_mask] = np.nan
                core_p_4s[cur_mask] = np.nan
                core_p_5s[cur_mask] = np.nan

            artifact = {
                "elo_cal": elo_cal,
                "glicko_cal": glicko_cal,
                "elo_cal_bundle": elo_cal_b,
                "glicko_cal_bundle": glicko_cal_b,
                "w_elo": w_elo,
                "set_model": set_mdl,
            }
            fitted_artifacts[(seg, sea)] = artifact
            cal_log[seg][sea] = {
                "elo_cal": elo_cal,
                "glicko_cal": glicko_cal,
                "glicko_cal_t1": glicko_cal_b["t1"],
                "glicko_cal_t2p": glicko_cal_b["t2p"],
                "w_elo": round(w_elo, 6),
                "set_model": set_mdl.to_dict(),
            }

    # Assemble played prediction frame
    if cfg.active_model == "elo":
        core_raw_logit = elo_played["elo_raw_logit"].to_numpy(dtype=np.float64)
        core_cal_logit = elo_cal_logit
        core_hca_logit = elo_cal_hca
        core_hr = elo_played["elo_home_rating"].to_numpy(dtype=np.float64)
        core_ar = elo_played["elo_away_rating"].to_numpy(dtype=np.float64)
    elif cfg.active_model == "glicko2":
        core_raw_logit = glicko_played["glicko_raw_logit"].to_numpy(dtype=np.float64)
        core_cal_logit = glicko_cal_logit
        core_hca_logit = glicko_cal_hca
        core_hr = glicko_played["glicko_home_rating"].to_numpy(dtype=np.float64)
        core_ar = glicko_played["glicko_away_rating"].to_numpy(dtype=np.float64)
    else:
        w_fixed = cfg.ensemble_w_elo if cfg.ensemble_w_elo is not None else 0.50
        core_raw_logit = ens_cal_logit
        core_cal_logit = ens_cal_logit
        core_hca_logit = ens_cal_hca
        core_hr = (
            w_fixed * elo_played["elo_home_rating"].to_numpy(dtype=np.float64)
            + (1.0 - w_fixed) * glicko_played["glicko_home_rating"].to_numpy(dtype=np.float64)
        )
        core_ar = (
            w_fixed * elo_played["elo_away_rating"].to_numpy(dtype=np.float64)
            + (1.0 - w_fixed) * glicko_played["glicko_away_rating"].to_numpy(dtype=np.float64)
        )

    meta_cols = [
        "match_id",
        "date",
        "season",
        "season_start_year",
        "country",
        "gender",
        "segment",
        "league",
        "phase",
        "division_tier",
        "split",
        "is_oos",
        "home_club_id",
        "away_club_id",
        "home_team",
        "away_team",
        "is_neutral_venue",
        "is_home_cup",
        "is_covid_empty_arena",
        "is_post_covid",
        "is_playoff",
        "boxscore_valid",
        "set_scores_valid",
        "y_home",
        "home_sets",
        "away_sets",
        "total_sets",
        "y_home_m15",
        "y_away_m15",
        "y_exact_idx",
        "total_points_true",
    ]
    keep_meta = [c for c in meta_cols if c in played_df.columns]
    played_out = played_df[keep_meta].copy()

    # Core standardized output columns
    played_out["core_raw_logit"] = core_raw_logit
    played_out["core_cal_logit"] = core_cal_logit
    played_out["core_p_home"] = core_p_home_out
    played_out["core_hca_logit"] = core_hca_logit
    played_out["core_home_rating"] = core_hr
    played_out["core_away_rating"] = core_ar
    played_out["core_home_rd"] = glicko_played["glicko_home_rd"].to_numpy(dtype=np.float64)
    played_out["core_away_rd"] = glicko_played["glicko_away_rd"].to_numpy(dtype=np.float64)
    played_out["home_season_games"] = elo_played["home_season_games"].to_numpy(dtype=np.int64)
    played_out["away_season_games"] = elo_played["away_season_games"].to_numpy(dtype=np.int64)
    played_out["core_p_home_m15"] = core_p_hm15
    played_out["core_p_away_m15"] = core_p_am15
    played_out["core_p_3_0"] = core_p_exact[:, 0]
    played_out["core_p_3_1"] = core_p_exact[:, 1]
    played_out["core_p_3_2"] = core_p_exact[:, 2]
    played_out["core_p_2_3"] = core_p_exact[:, 3]
    played_out["core_p_1_3"] = core_p_exact[:, 4]
    played_out["core_p_0_3"] = core_p_exact[:, 5]
    played_out["core_p_3sets"] = core_p_3s
    played_out["core_p_4sets"] = core_p_4s
    played_out["core_p_5sets"] = core_p_5s

    # Individual model columns for A/B comparison & downstream feature stacking
    played_out["elo_raw_logit"] = elo_played["elo_raw_logit"].to_numpy(dtype=np.float64)
    played_out["elo_diff_logit"] = e_diff
    played_out["elo_hca_logit"] = e_hca
    played_out["elo_cal_logit"] = elo_cal_logit
    played_out["elo_cal_hca_logit"] = elo_cal_hca
    played_out["elo_p_home"] = _sigmoid_arr(elo_cal_logit)
    played_out["elo_home_rating"] = elo_played["elo_home_rating"].to_numpy(dtype=np.float64)
    played_out["elo_away_rating"] = elo_played["elo_away_rating"].to_numpy(dtype=np.float64)

    played_out["glicko_raw_logit"] = glicko_played["glicko_raw_logit"].to_numpy(dtype=np.float64)
    played_out["glicko_diff_logit"] = g_diff
    played_out["glicko_hca_logit"] = g_hca
    played_out["glicko_cal_logit"] = glicko_cal_logit
    played_out["glicko_cal_hca_logit"] = glicko_cal_hca
    played_out["glicko_p_home"] = _sigmoid_arr(glicko_cal_logit)
    played_out["glicko_home_rating"] = glicko_played["glicko_home_rating"].to_numpy(dtype=np.float64)
    played_out["glicko_away_rating"] = glicko_played["glicko_away_rating"].to_numpy(dtype=np.float64)
    played_out["glicko_home_rd"] = glicko_played["glicko_home_rd"].to_numpy(dtype=np.float64)
    played_out["glicko_away_rd"] = glicko_played["glicko_away_rd"].to_numpy(dtype=np.float64)

    played_out["ensemble_cal_logit"] = ens_cal_logit
    played_out["ensemble_cal_hca_logit"] = ens_cal_hca
    played_out["ensemble_p_home"] = _sigmoid_arr(ens_cal_logit)

    # Score scheduled matches using strictly pre-season `< S` artifacts!
    sched_out: Optional[pd.DataFrame] = None
    if (
        scheduled_df is not None
        and len(scheduled_df) > 0
        and elo_sched is not None
        and glicko_sched is not None
    ):
        m = len(scheduled_df)
        s_el_z = np.empty(m, dtype=np.float64)
        s_el_h = np.empty(m, dtype=np.float64)
        s_gl_z = np.empty(m, dtype=np.float64)
        s_gl_h = np.empty(m, dtype=np.float64)
        s_en_z = np.empty(m, dtype=np.float64)
        s_en_h = np.empty(m, dtype=np.float64)
        s_pex = np.empty((m, 6), dtype=np.float64)
        s_ph = np.empty(m, dtype=np.float64)
        s_hm15 = np.empty(m, dtype=np.float64)
        s_am15 = np.empty(m, dtype=np.float64)
        s_3s = np.empty(m, dtype=np.float64)
        s_4s = np.empty(m, dtype=np.float64)
        s_5s = np.empty(m, dtype=np.float64)

        se_d = elo_sched["elo_diff_logit"].to_numpy(dtype=np.float64)
        se_h = elo_sched["elo_hca_logit"].to_numpy(dtype=np.float64)
        sg_d = glicko_sched["glicko_diff_logit"].to_numpy(dtype=np.float64)
        sg_h = glicko_sched["glicko_hca_logit"].to_numpy(dtype=np.float64)
        s_neu = scheduled_df["is_neutral_venue"].to_numpy(dtype=bool)
        s_tiers = scheduled_df["division_tier"].to_numpy(dtype=np.int64)
        s_segs = scheduled_df["segment"].to_numpy()
        s_seas = scheduled_df["season"].astype(str).to_numpy()
        s_rd_rss = np.hypot(
            glicko_sched["glicko_home_rd"].to_numpy(dtype=np.float64),
            glicko_sched["glicko_away_rd"].to_numpy(dtype=np.float64),
        )

        for seg in sorted(pd.unique(s_segs)):
            for sea in sorted(pd.unique(s_seas[s_segs == seg])):
                mask = (s_segs == seg) & (s_seas == sea)
                art = fitted_artifacts.get((seg, sea))
                if art is None:
                    # Strictly use all historical seasons `< sea` from played_df
                    hist_mask = (segs == seg) & (seasons < sea)
                    elo_cal_b = _fit_tier_aware_cal(e_diff, e_hca, hist_mask)
                    glicko_cal_b = _fit_tier_aware_cal(g_diff, g_hca, hist_mask)
                    w_elo = float(cfg.ensemble_w_elo) if cfg.ensemble_w_elo is not None else 0.50
                    set_mdl = CoherentBo5SetModel()
                    if fit_set_model and int(hist_mask.sum()) >= cfg.set_model_min_samples:
                        hist_z = (
                            elo_cal_logit[hist_mask] if cfg.active_model == "elo"
                            else glicko_cal_logit[hist_mask] if cfg.active_model == "glicko2"
                            else ens_cal_logit[hist_mask]
                        )
                        hist_h = (
                            elo_cal_hca[hist_mask] if cfg.active_model == "elo"
                            else glicko_cal_hca[hist_mask] if cfg.active_model == "glicko2"
                            else ens_cal_hca[hist_mask]
                        )
                        ph_h = _sigmoid_arr(hist_z)
                        ye_h = y_exact[hist_mask]
                        rd_h = g_rd_rss[hist_mask] if cfg.use_rd_set_model else None
                        set_mdl.fit(
                            ph_h,
                            ye_h,
                            hca_match_logit=hist_h,
                            rd_rss=rd_h,
                            max_samples=cfg.set_model_max_samples,
                            fit_c_rd=cfg.use_rd_set_model,
                        )
                else:
                    elo_cal_b = art["elo_cal_bundle"]
                    glicko_cal_b = art["glicko_cal_bundle"]
                    w_elo = art["w_elo"]
                    set_mdl = art["set_model"]

                ez, eh = _apply_tier_aware_cal(se_d[mask], se_h[mask], s_neu[mask], s_tiers[mask], elo_cal_b)
                gz, gh = _apply_tier_aware_cal(sg_d[mask], sg_h[mask], s_neu[mask], s_tiers[mask], glicko_cal_b)
                nz = w_elo * ez + (1.0 - w_elo) * gz
                nh = w_elo * eh + (1.0 - w_elo) * gh

                s_el_z[mask], s_el_h[mask] = ez, eh
                s_gl_z[mask], s_gl_h[mask] = gz, gh
                s_en_z[mask], s_en_h[mask] = nz, nh

                az = ez if cfg.active_model == "elo" else gz if cfg.active_model == "glicko2" else nz
                ah = eh if cfg.active_model == "elo" else gh if cfg.active_model == "glicko2" else nh
                if fit_set_model:
                    sp = set_mdl.predict_from_match_prob(
                        _sigmoid_arr(az),
                        hca_match_logit=ah,
                        rd_rss=s_rd_rss[mask] if cfg.use_rd_set_model else None,
                    )
                    s_pex[mask] = sp["p_exact"]
                    s_ph[mask] = sp["p_home"]
                    s_hm15[mask] = sp["p_home_m15"]
                    s_am15[mask] = sp["p_away_m15"]
                    s_3s[mask] = sp["p_3sets"]
                    s_4s[mask] = sp["p_4sets"]
                    s_5s[mask] = sp["p_5sets"]
                else:
                    s_ph[mask] = _sigmoid_arr(az)
                    s_pex[mask] = np.nan
                    s_hm15[mask] = np.nan
                    s_am15[mask] = np.nan
                    s_3s[mask] = np.nan
                    s_4s[mask] = np.nan
                    s_5s[mask] = np.nan

        if cfg.active_model == "elo":
            s_core_raw = elo_sched["elo_raw_logit"].to_numpy(dtype=np.float64)
            s_core_cal = s_el_z
            s_core_hca = s_el_h
            s_core_hr = elo_sched["elo_home_rating"].to_numpy(dtype=np.float64)
            s_core_ar = elo_sched["elo_away_rating"].to_numpy(dtype=np.float64)
        elif cfg.active_model == "glicko2":
            s_core_raw = glicko_sched["glicko_raw_logit"].to_numpy(dtype=np.float64)
            s_core_cal = s_gl_z
            s_core_hca = s_gl_h
            s_core_hr = glicko_sched["glicko_home_rating"].to_numpy(dtype=np.float64)
            s_core_ar = glicko_sched["glicko_away_rating"].to_numpy(dtype=np.float64)
        else:
            w_fixed = cfg.ensemble_w_elo if cfg.ensemble_w_elo is not None else 0.50
            s_core_raw = s_en_z
            s_core_cal = s_en_z
            s_core_hca = s_en_h
            s_core_hr = (
                w_fixed * elo_sched["elo_home_rating"].to_numpy(dtype=np.float64)
                + (1.0 - w_fixed) * glicko_sched["glicko_home_rating"].to_numpy(dtype=np.float64)
            )
            s_core_ar = (
                w_fixed * elo_sched["elo_away_rating"].to_numpy(dtype=np.float64)
                + (1.0 - w_fixed) * glicko_sched["glicko_away_rating"].to_numpy(dtype=np.float64)
            )

        s_meta = [c for c in meta_cols if c in scheduled_df.columns]
        sched_out = scheduled_df[s_meta].copy()
        sched_out["core_raw_logit"] = s_core_raw
        sched_out["core_cal_logit"] = s_core_cal
        sched_out["core_p_home"] = s_ph
        sched_out["core_hca_logit"] = s_core_hca
        sched_out["core_home_rating"] = s_core_hr
        sched_out["core_away_rating"] = s_core_ar
        sched_out["core_home_rd"] = glicko_sched["glicko_home_rd"].to_numpy(dtype=np.float64)
        sched_out["core_away_rd"] = glicko_sched["glicko_away_rd"].to_numpy(dtype=np.float64)
        sched_out["home_season_games"] = elo_sched["home_season_games"].to_numpy(dtype=np.int64)
        sched_out["away_season_games"] = elo_sched["away_season_games"].to_numpy(dtype=np.int64)
        sched_out["core_p_home_m15"] = s_hm15
        sched_out["core_p_away_m15"] = s_am15
        sched_out["core_p_3_0"] = s_pex[:, 0]
        sched_out["core_p_3_1"] = s_pex[:, 1]
        sched_out["core_p_3_2"] = s_pex[:, 2]
        sched_out["core_p_2_3"] = s_pex[:, 3]
        sched_out["core_p_1_3"] = s_pex[:, 4]
        sched_out["core_p_0_3"] = s_pex[:, 5]
        sched_out["core_p_3sets"] = s_3s
        sched_out["core_p_4sets"] = s_4s
        sched_out["core_p_5sets"] = s_5s

        sched_out["elo_raw_logit"] = elo_sched["elo_raw_logit"].to_numpy(dtype=np.float64)
        sched_out["elo_diff_logit"] = se_d
        sched_out["elo_hca_logit"] = se_h
        sched_out["elo_cal_logit"] = s_el_z
        sched_out["elo_cal_hca_logit"] = s_el_h
        sched_out["elo_p_home"] = _sigmoid_arr(s_el_z)
        sched_out["elo_home_rating"] = elo_sched["elo_home_rating"].to_numpy(dtype=np.float64)
        sched_out["elo_away_rating"] = elo_sched["elo_away_rating"].to_numpy(dtype=np.float64)

        sched_out["glicko_raw_logit"] = glicko_sched["glicko_raw_logit"].to_numpy(dtype=np.float64)
        sched_out["glicko_diff_logit"] = sg_d
        sched_out["glicko_hca_logit"] = sg_h
        sched_out["glicko_cal_logit"] = s_gl_z
        sched_out["glicko_cal_hca_logit"] = s_gl_h
        sched_out["glicko_p_home"] = _sigmoid_arr(s_gl_z)
        sched_out["glicko_home_rating"] = glicko_sched["glicko_home_rating"].to_numpy(dtype=np.float64)
        sched_out["glicko_away_rating"] = glicko_sched["glicko_away_rating"].to_numpy(dtype=np.float64)
        sched_out["glicko_home_rd"] = glicko_sched["glicko_home_rd"].to_numpy(dtype=np.float64)
        sched_out["glicko_away_rd"] = glicko_sched["glicko_away_rd"].to_numpy(dtype=np.float64)

        sched_out["ensemble_cal_logit"] = s_en_z
        sched_out["ensemble_cal_hca_logit"] = s_en_h
        sched_out["ensemble_p_home"] = _sigmoid_arr(s_en_z)

    return played_out, sched_out, cal_log


class CoreEnsemble:
    """Model C: Unified Core Layer combining HybridMarginElo + Glicko2ContinuousMargin + SetModel."""

    def __init__(self, config: Optional[CoreConfig] = None) -> None:
        self.config = config or CoreConfig()
        self.elo_engine = HybridMarginElo(self.config.elo)
        self.glicko_engine = Glicko2ContinuousMargin(
            self.config.glicko2,
            segment_overrides=self.config.segment_glicko_overrides,
        )
        self.calibration_log: Dict[str, Any] = {}

    def run(
        self,
        played_df: pd.DataFrame,
        scheduled_df: Optional[pd.DataFrame] = None,
        fit_set_model: bool = True,
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        elo_played, elo_sched = self.elo_engine.run_causal(played_df, scheduled_df)
        glicko_played, glicko_sched = self.glicko_engine.run_causal(played_df, scheduled_df)
        played_out, sched_out, cal_log = run_walkforward_calibration_and_sets(
            played_df=played_df,
            elo_played=elo_played,
            glicko_played=glicko_played,
            cfg=self.config,
            scheduled_df=scheduled_df,
            elo_sched=elo_sched,
            glicko_sched=glicko_sched,
            fit_set_model=fit_set_model,
        )
        self.calibration_log = cal_log
        return played_out, sched_out


def generate_core_for_played_and_scheduled(
    played_df: pd.DataFrame,
    scheduled_df: Optional[pd.DataFrame] = None,
    config: Optional[CoreConfig] = None,
    fit_set_model: bool = True,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Public API scoring both played (strictly causal walk-forward) and scheduled
    upcoming matches (using state strictly after the final played date and the
    pre-season `< S` calibrator & CoherentBo5SetModel).
    """
    model = CoreEnsemble(config=config)
    return model.run(played_df=played_df, scheduled_df=scheduled_df, fit_set_model=fit_set_model)
