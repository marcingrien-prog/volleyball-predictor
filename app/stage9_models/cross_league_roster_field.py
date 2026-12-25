"""
CrossLeagueRosterField — Cross-League (IT_M SuperLega <-> PL_M PlusLiga) Strictly Causal
Player Career Field, Biological Aging Trajectory, Role-Bottleneck Topology & Roster-Shock Entropy.

100% Original Volleyball-Native Physics & Structural Topology
(ZERO Elo, ZERO Glicko, ZERO Bradley-Terry, ZERO Poisson, ZERO sklearn/ML, ZERO data leakage):

1. Cross-League Career Portability (IT_M SuperLega <-> PL_M PlusLiga):
   - Pre-indexes IT_M and PL_M player boxscores (`player_match_stats_clean.parquet`, read-only)
     joined with chronological match dates from `matches_clean.parquet`.
   - Maintains a monotonic strictly causal cursor `_it_cursor` that ingests all IT_M SuperLega
     matches with `it_date < current_plm_match_date` BEFORE predicting a PL_M match day.
   - Normalizes per-set player production within each league's own causal running standardizer
     and applies a SuperLega-to-PlusLiga strength translation factor (gamma_IT_to_PL > 1.0,
     delta_IT_to_PL > 0) so players transferring between Italy and Poland carry calibrated
     cross-league career skill vectors into their new club on Day 1.
   - PL_M player boxscores are NEVER read inside `predict(match)` — ONLY inside `update(match)`
     strictly after the match completes.

2. Volleyball Biological Aging Trajectory (Strictly Static Biometrics):
   - Loads ONLY time-invariant physical traits (`birth_year`, `height_cm`) per canonical player
     name from `rosters_clean.parquet` (NEVER reading `club_id` or `season`!).
   - Applies a smooth volleyball athletic curve g(age) (growth ages 19-25, prime plateau 25-31,
     gradual decay 32+) to project offseason skill carryover across idle gaps and seasons.

3. 4-Pillar Non-Linear Role-Bottleneck Topology & Matchup Vulnerability:
   - Decomposes each club's strictly prior known active roster (`last K prior matches`) into:
       (0) Reception / Libero Stability Shield (R_rec)
       (1) Primary Scoring / Attack Efficiency Core (R_att)
       (2) Serve-Pressure & Net Block Wall (R_srvblk)
       (3) Court Floor / Setter & Cohesion (R_flr)
   - Aggregates via a CES Weakest-Link Bottleneck operator (rho = -1.6) AND explicit cross-team
     matchup vulnerability (opponent serve-block wall vs club reception shield + attack synergy).

4. Squad Continuity & Roster-Shock Entropy (H_churn):
   - Computes Bhattacharyya overlap between each club's current causal lineup distribution and
     its prior-season / trailing lineup distribution.
   - High roster churn (H_churn -> 1) simultaneously:
       (a) widens epistemic match-day dispersion in the Absorbing Rally Markov Chain, and
       (b) shifts predictive trust from stale club-level continuity core toward the
           cross-league player roster field (and accelerates club-core adaptation).

5. Unified Adaptive Club-Continuity Core + Day-Batched 1D Thermodynamic Temperature beta_t:
   - Dual-timescale Bayesian-physics club continuity core ensures graceful performance in eras
     without player boxscores (e.g., 2008-10, 2024-25, 2026-27).
   - Strictly causal day-batched 1D damped Newton-Raphson thermodynamic temperature beta_t
     projected back into coherent 6-way Bo5 set probabilities {3:0, 3:1, 3:2, 2:3, 1:3, 0:3}
     in O(1) time via 5 cached Gauss-Hermite Absorbing Rally Markov Chain node set-logits.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import (
    EXACT_SCORE_KEYS,
    _GH5_W,
    _GH5_Z,
    NovelVolleyballModel,
    extract_point_share,
    is_neutral_match,
    is_playoff_match,
    logit,
    parse_match_date,
    safe_bool,
    safe_float,
    sigmoid,
    solve_set_markov_chain,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_CLEAN_DIR = PROJECT_ROOT / "data_clean"
DEFAULT_PMS_PARQUET = DEFAULT_DATA_CLEAN_DIR / "player_match_stats_clean.parquet"
DEFAULT_MATCHES_PARQUET = DEFAULT_DATA_CLEAN_DIR / "matches_clean.parquet"
DEFAULT_ROSTERS_PARQUET = DEFAULT_DATA_CLEAN_DIR / "rosters_clean.parquet"

_U0 = math.log1p(math.exp(1.6))
_TB_LOGIT_SCALE: float = math.sqrt(15.0 / 25.0)


def _softplus(x: float) -> float:
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _canonicalize_player_name(raw: Optional[str], cache: Optional[Dict[str, str]] = None) -> str:
    """Accent-insensitive lowercase canonical player key for IT_M <-> PL_M linking."""
    if not raw:
        return ""
    if cache is not None and raw in cache:
        return cache[raw]
    s = str(raw).strip()
    if not s:
        return ""
    # Handle Polish ł/Ł explicitly since NFKD does not decompose U+0142
    s = s.replace("ł", "l").replace("Ł", "L")
    norm = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    out = " ".join(norm.lower().split())
    if cache is not None:
        cache[raw] = out
    return out


def _bio_aging_curve(age: float) -> float:
    """
    Smooth physical volleyball aging curve g(age) in [0.78, 1.0]:
      - Growth phase: ages 19-25 (rapid neuromuscular & technical maturation)
      - Prime plateau: ages 25-31 (peak vertical power + volleyball IQ)
      - Gradual athletic decay: ages 32+ (smooth jump/recovery decline)
    """
    if age < 25.0:
        d = max(0.0, 25.0 - age) / 6.0
        val = 1.0 - 0.14 * (d ** 1.6)
    elif age <= 31.0:
        val = 1.0
    else:
        d = (age - 31.0) / 9.0
        val = 1.0 - 0.16 * (d ** 1.5)
    return min(max(val, 0.78), 1.0)


def _integrate_bo5_from_node_logits(
    l25_nodes: Tuple[float, ...],
    l15_nodes: Tuple[float, ...],
    delta_shift: float = 0.0,
    hysteresis_logit: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """
    Fast O(1) exact Bo5 6-way integration across 5 precomputed Gauss-Hermite Markov node
    set-logits (zero extra 25x25 DP calls). Returns (p_home, probs_6way).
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
        else:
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
    p_home = float(acc[0] + acc[1] + acc[2])
    return min(max(p_home, 1e-5), 1.0 - 1e-5), acc


class _CausalRunningStat:
    """Strictly causal exponentially-weighted mean & variance tracker per league & metric."""

    __slots__ = ("mean", "var", "inv_std", "decay", "n")

    def __init__(self, prior_mean: float, prior_std: float, decay: float = 0.9985) -> None:
        self.mean = float(prior_mean)
        self.var = float(prior_std * prior_std)
        self.inv_std = 1.0 / math.sqrt(max(self.var, 1e-6))
        self.decay = float(decay)
        self.n = 0

    def zscore(self, x: float) -> float:
        z = (x - self.mean) * self.inv_std
        if z > 3.2:
            return 3.2
        if z < -3.2:
            return -3.2
        return z

    def update(self, x: float) -> None:
        self.n += 1
        alpha = max(1.0 - self.decay, 1.0 / (self.n + 60.0))
        diff = x - self.mean
        self.mean += alpha * diff
        self.var = (1.0 - alpha) * self.var + alpha * (diff * diff)
        self.inv_std = 1.0 / math.sqrt(max(self.var, 1e-6))


@dataclass(slots=True)
class _PlayerCareerState:
    # 4-pillar portable skill potentials (standardized in PL_M-equivalent units):
    #   rec    : Reception / Libero Stability Shield
    #   att    : Primary Scoring / Attack Efficiency Core
    #   srvblk : Serve-Pressure & Net Block Wall
    #   flr    : Court Floor / Setter & Cohesion
    rec: float = 0.0
    att: float = 0.0
    srvblk: float = 0.0
    flr: float = 0.0

    # Causal role affinity distribution (sums to 1.0)
    w_rec: float = 0.25
    w_att: float = 0.25
    w_srvblk: float = 0.25
    w_flr: float = 0.25

    # Career sample size & cross-league provenance
    sets_total: float = 0.0
    it_sets: float = 0.0
    pl_sets: float = 0.0
    last_date_ord: int = 0
    last_league: str = ""
    last_pl_club_id: Optional[str] = None
    last_season: Optional[str] = None


@dataclass(slots=True)
class _ClubFieldState:
    # Active causal roster map from strictly prior matches: player_key -> decayed playing-time weight
    lineup_weights: Dict[str, float] = field(default_factory=dict)
    # Prior-season normalized lineup distribution (for offseason roster-shock entropy)
    prev_season_dist: Dict[str, float] = field(default_factory=dict)
    # Current-season accumulated playing-time distribution (becomes prev_season_dist at season end)
    cur_season_weights: Dict[str, float] = field(default_factory=dict)
    # Instantaneous lineup-shock tracker (decays over recent matches)
    roster_shock_entropy: float = 0.35

    # Dual-timescale Bayesian-physics club continuity core
    mu_slow: float = 0.0
    mu_fast: float = 0.0
    v_mu: float = 1.60
    resid_vol: float = 0.30
    fortress_resid: float = 0.0

    # Causal PMS recency & match counters
    pms_recency: float = 0.0
    last_match_date_ord: int = 0
    matches_season: int = 0
    matches_total: int = 0


# Compact player-match tuple layout (avoids dict allocation overhead for ~300k rows):
# (club_id, player_key, is_libero, sets_played, earned_or_bal,
#  serve_total, serve_aces, serve_errors,
#  rec_total, rec_errors, rec_pos_pct, rec_perf_pct,
#  att_total, att_points, att_errors, att_blocked,
#  blk_points, blk_touches)
_PmsTuple = Tuple[
    str, str, bool, float, float,
    float, float, float,
    float, float, float, float,
    float, float, float, float,
    float, float,
]

# Compact IT_M chronological event:
# (date_ord, match_id, home_club_id, away_club_id, obs_bal, tot_sets, player_tuples)
_ItEvent = Tuple[int, str, str, str, float, int, List[_PmsTuple]]


def _normalize_dist(weights: Dict[str, float]) -> Dict[str, float]:
    tot = sum(w for w in weights.values() if w > 0.0)
    if tot <= 1e-9:
        return {}
    inv = 1.0 / tot
    return {k: w * inv for k, w in weights.items() if w > 0.0}


def _bhattacharyya_overlap(d1: Dict[str, float], d2: Dict[str, float]) -> float:
    """Bhattacharyya coefficient BC(d1, d2) = sum_u sqrt(p_u * q_u) in [0, 1]."""
    if not d1 or not d2:
        return 0.5
    if len(d1) > len(d2):
        d1, d2 = d2, d1
    bc = 0.0
    for k, p in d1.items():
        q = d2.get(k)
        if q is not None and q > 0.0 and p > 0.0:
            bc += math.sqrt(p * q)
    return min(max(bc, 0.0), 1.0)


_BIOMETRICS_CACHE: Dict[str, Dict[str, Tuple[Optional[int], Optional[float]]]] = {}


def load_static_player_biometrics(
    rosters_parquet: Path = DEFAULT_ROSTERS_PARQUET,
) -> Dict[str, Tuple[Optional[int], Optional[float]]]:
    """
    Load STRICTLY TIME-INVARIANT physical biometrics (`birth_year`, `height_cm`)
    keyed by canonical player name (module-cached across PL_M & IT_M).
    NEVER reads `club_id`, `season`, or any time-varying roster assignment!
    """
    ck = str(rosters_parquet)
    if ck in _BIOMETRICS_CACHE:
        return _BIOMETRICS_CACHE[ck]
    if not rosters_parquet.exists():
        return {}
    import pandas as pd
    import pyarrow.parquet as pq

    schema_cols = set(pq.read_schema(rosters_parquet).names)
    name_col = "player_name_canonical" if "player_name_canonical" in schema_cols else None
    if name_col is None:
        return {}
    want = [name_col]
    has_by = "birth_year" in schema_cols
    has_ht = "height_cm" in schema_cols
    if has_by:
        want.append("birth_year")
    if has_ht:
        want.append("height_cm")
    if len(want) == 1:
        return {}

    df = pd.read_parquet(rosters_parquet, columns=want)
    cache: Dict[str, str] = {}
    by_acc: Dict[str, List[int]] = {}
    ht_acc: Dict[str, List[float]] = {}

    names_arr = df[name_col].to_numpy()
    by_arr = df["birth_year"].to_numpy() if has_by else None
    ht_arr = df["height_cm"].to_numpy() if has_ht else None

    for i in range(len(names_arr)):
        raw_n = names_arr[i]
        if raw_n is None or (isinstance(raw_n, float) and math.isnan(raw_n)):
            continue
        pk = _canonicalize_player_name(str(raw_n), cache)
        if not pk:
            continue
        if by_arr is not None:
            v = safe_float(by_arr[i])
            if v is not None and 1965.0 <= v <= 2012.0:
                by_acc.setdefault(pk, []).append(int(round(v)))
        if ht_arr is not None:
            h = safe_float(ht_arr[i])
            if h is not None and 165.0 <= h <= 225.0:
                ht_acc.setdefault(pk, []).append(float(h))

    out: Dict[str, Tuple[Optional[int], Optional[float]]] = {}
    all_keys = set(by_acc.keys()) | set(ht_acc.keys())
    for pk in all_keys:
        by_list = by_acc.get(pk)
        ht_list = ht_acc.get(pk)
        by_med = int(round(float(np.median(by_list)))) if by_list else None
        ht_med = float(np.median(ht_list)) if ht_list else None
        out[pk] = (by_med, ht_med)
    _BIOMETRICS_CACHE[ck] = out
    return out


_CROSS_LEAGUE_PMS_CACHE: Dict[Tuple[str, str, str], Tuple[Dict[str, List[_PmsTuple]], List[_ItEvent]]] = {}
_RAW_PMS_BY_COUNTRY_CACHE: Dict[str, Dict[str, Dict[str, List[_PmsTuple]]]] = {}


def load_cross_league_pms_data(
    pms_parquet: Path = DEFAULT_PMS_PARQUET,
    matches_parquet: Path = DEFAULT_MATCHES_PARQUET,
    target_league: str = "PL_M",
) -> Tuple[Dict[str, List[_PmsTuple]], List[_ItEvent]]:
    """
    Load PL_M and IT_M player match stats from `player_match_stats_clean.parquet` (read-only)
    and external-league match chronology from `matches_clean.parquet` (read-only).

    When `target_league == "PL_M"` (default): target is PL_M, external feed is IT_M.
    When `target_league == "IT_M"`: target is IT_M, external feed is PL_M.

    Returns:
      - target_pms_by_match: dict[match_id -> list[_PmsTuple]]  (ONLY accessed inside update()!)
      - ext_timeline: date-sorted list[_ItEvent]               (ONLY consumed with ext_date < cur_date!)
    """
    t_league = str(target_league)
    cache_key = (str(pms_parquet), str(matches_parquet), t_league)
    if cache_key in _CROSS_LEAGUE_PMS_CACHE:
        return _CROSS_LEAGUE_PMS_CACHE[cache_key]
    if not pms_parquet.exists():
        return {}, []

    target_country = "IT" if t_league == "IT_M" else "PL"
    ext_country = "PL" if t_league == "IT_M" else "IT"
    ext_league = "PL_M" if t_league == "IT_M" else "IT_M"

    import pandas as pd
    import pyarrow.parquet as pq

    pms_ck = str(pms_parquet)
    if pms_ck in _RAW_PMS_BY_COUNTRY_CACHE:
        by_ctry = _RAW_PMS_BY_COUNTRY_CACHE[pms_ck]
        pl_pms_by_match = by_ctry.get(target_country, {})
        it_pms_by_match = by_ctry.get(ext_country, {})
    else:
        pms_schema = set(pq.read_schema(pms_parquet).names)
        desired_cols = [
            "match_id",
            "club_id",
            "country",
            "gender",
            "player_token_key",
            "player_name_canonical",
            "is_libero",
            "played_in_match",
            "sets_played",
            "earned_points",
            "points_balance",
            "serve_total",
            "serve_aces",
            "serve_errors",
            "reception_total",
            "reception_errors",
            "reception_pos_pct",
            "reception_perf_pct",
            "attack_total",
            "attack_points",
            "attack_errors",
            "attack_blocked",
            "block_points",
            "block_touches",
        ]
        avail_cols = [c for c in desired_cols if c in pms_schema]

        filters = []
        if "gender" in pms_schema:
            filters.append(("gender", "==", "M"))
        if "country" in pms_schema:
            filters.append(("country", "in", ["PL", "IT"]))

        df = pd.read_parquet(
            pms_parquet,
            columns=avail_cols,
            filters=filters if filters else None,
        )

        # Vectorized pre-filter: only players who actually stepped on court
        if "played_in_match" in df.columns:
            mask = df["played_in_match"].fillna(False).astype(bool)
        else:
            mask = pd.Series(True, index=df.index)
        if "sets_played" in df.columns:
            sp_s = pd.to_numeric(df["sets_played"], errors="coerce").fillna(0.0)
            mask = mask & (sp_s > 0.0)
        df = df.loc[mask].reset_index(drop=True)

        n = len(df)
        if n == 0:
            return {}, []

        def _num_arr(col: str, fill: float = 0.0) -> np.ndarray:
            if col in df.columns:
                return pd.to_numeric(df[col], errors="coerce").fillna(fill).to_numpy(dtype=np.float64)
            return np.full(n, fill, dtype=np.float64)

        mid_arr = df["match_id"].astype(str).to_numpy()
        cid_arr = df["club_id"].astype(str).to_numpy()
        ctry_arr = df["country"].astype(str).to_numpy() if "country" in df.columns else np.full(n, "PL")
        can_arr = df["player_name_canonical"].to_numpy() if "player_name_canonical" in df.columns else np.full(n, None)
        tok_arr = df["player_token_key"].to_numpy() if "player_token_key" in df.columns else np.full(n, None)
        lib_arr = df["is_libero"].fillna(False).astype(bool).to_numpy() if "is_libero" in df.columns else np.zeros(n, dtype=bool)

        sp_arr = _num_arr("sets_played", 1.0)
        pb_arr = _num_arr("points_balance", float("nan"))
        ep_arr = _num_arr("earned_points", float("nan"))
        pb_valid = ~np.isnan(pb_arr)
        ep_valid = ~np.isnan(ep_arr)
        score_arr = np.where(
            pb_valid & ep_valid,
            0.65 * pb_arr + 0.35 * (ep_arr - 1.5 * sp_arr),
            np.where(pb_valid, pb_arr, np.where(ep_valid, ep_arr - 1.5 * sp_arr, 0.0)),
        )

        srv_tot = _num_arr("serve_total", 0.0)
        srv_ace = _num_arr("serve_aces", 0.0)
        srv_err = _num_arr("serve_errors", 0.0)
        rec_tot = _num_arr("reception_total", 0.0)
        rec_err = _num_arr("reception_errors", 0.0)
        rec_pos = _num_arr("reception_pos_pct", -1.0)
        rec_prf = _num_arr("reception_perf_pct", -1.0)
        att_tot = _num_arr("attack_total", 0.0)
        att_pts = _num_arr("attack_points", 0.0)
        att_err = _num_arr("attack_errors", 0.0)
        att_blk = _num_arr("attack_blocked", 0.0)
        blk_pts = _num_arr("block_points", 0.0)
        blk_tch = _num_arr("block_touches", 0.0)

        name_cache: Dict[str, str] = {}
        by_ctry: Dict[str, Dict[str, List[_PmsTuple]]] = {"PL": {}, "IT": {}}

        for i in range(n):
            raw_can = can_arr[i]
            pk = ""
            if raw_can is not None and not (isinstance(raw_can, float) and math.isnan(raw_can)):
                pk = _canonicalize_player_name(str(raw_can), name_cache)
            if not pk:
                raw_tok = tok_arr[i]
                if raw_tok is not None and not (isinstance(raw_tok, float) and math.isnan(raw_tok)):
                    pk = _canonicalize_player_name(str(raw_tok), name_cache)
            if not pk:
                continue
            ct = ctry_arr[i]
            if ct not in by_ctry:
                continue
            rec: _PmsTuple = (
                cid_arr[i],
                pk,
                bool(lib_arr[i]),
                float(sp_arr[i]),
                float(score_arr[i]),
                float(srv_tot[i]),
                float(srv_ace[i]),
                float(srv_err[i]),
                float(rec_tot[i]),
                float(rec_err[i]),
                float(rec_pos[i]),
                float(rec_prf[i]),
                float(att_tot[i]),
                float(att_pts[i]),
                float(att_err[i]),
                float(att_blk[i]),
                float(blk_pts[i]),
                float(blk_tch[i]),
            )
            by_ctry[ct].setdefault(mid_arr[i], []).append(rec)
        _RAW_PMS_BY_COUNTRY_CACHE[pms_ck] = by_ctry
        pl_pms_by_match = by_ctry.get(target_country, {})
        it_pms_by_match = by_ctry.get(ext_country, {})

    # Build date-ordered external-league timeline from matches_clean.parquet
    it_timeline: List[_ItEvent] = []
    if it_pms_by_match and matches_parquet.exists():
        m_schema = set(pq.read_schema(matches_parquet).names)
        m_want = [
            c
            for c in (
                "match_id",
                "date",
                "home_club_id",
                "away_club_id",
                "home_sets",
                "away_sets",
                "home_points_est",
                "away_points_est",
                "home_point_share",
            )
            if c in m_schema
        ]
        m_filters = []
        if "country" in m_schema and "gender" in m_schema:
            m_filters = [("country", "==", ext_country), ("gender", "==", "M")]
        elif "league_id" in m_schema:
            m_filters = [("league_id", "==", ext_league)]

        mdf = pd.read_parquet(
            matches_parquet,
            columns=m_want,
            filters=m_filters if m_filters else None,
        )
        for r in mdf.itertuples(index=False):
            mid = str(r.match_id)
            p_rows = it_pms_by_match.get(mid)
            if not p_rows:
                continue
            dt = parse_match_date(getattr(r, "date", None))
            if dt is None:
                continue
            hs = safe_float(getattr(r, "home_sets", None))
            as_ = safe_float(getattr(r, "away_sets", None))
            if hs is None or as_ is None:
                continue
            hs_i, as_i = int(round(hs)), int(round(as_))
            tot_sets = max(hs_i + as_i, 3)

            hps = safe_float(getattr(r, "home_point_share", None))
            if hps is None or not (0.05 < hps < 0.95):
                hp = safe_float(getattr(r, "home_points_est", None))
                ap = safe_float(getattr(r, "away_points_est", None))
                if hp is not None and ap is not None and (hp + ap) > 30.0:
                    hps = hp / (hp + ap)
                else:
                    hps = None
            obs_set_share = hs_i / float(tot_sets)
            set_equiv_pt = 0.5 + 0.16 * (obs_set_share - 0.5)
            obs_bal = (0.65 * hps + 0.35 * set_equiv_pt) if hps is not None else set_equiv_pt

            it_timeline.append(
                (
                    dt.toordinal(),
                    mid,
                    str(r.home_club_id),
                    str(r.away_club_id),
                    float(obs_bal),
                    tot_sets,
                    p_rows,
                )
            )
        it_timeline.sort(key=lambda ev: (ev[0], ev[1]))

    _CROSS_LEAGUE_PMS_CACHE[cache_key] = (pl_pms_by_match, it_timeline)
    return pl_pms_by_match, it_timeline


class CrossLeagueRosterField(NovelVolleyballModel):
    """
    Stage 9 Wave 2 — Cross-League (IT_M <-> PL_M) Strictly Causal Player Career Field
    with Biological Aging Trajectory, 4-Pillar Non-Linear Role-Bottleneck Topology,
    Squad Roster-Shock Entropy, and Day-Batched 1D Thermodynamic Temperature.
    """

    name = "cross_league_roster_field"

    def __init__(
        self,
        # Optional preloaded data caches (for fast repeated runs / ablations)
        pl_pms_by_match: Optional[Dict[str, List[_PmsTuple]]] = None,
        it_timeline: Optional[List[_ItEvent]] = None,
        player_biometrics: Optional[Dict[str, Tuple[Optional[int], Optional[float]]]] = None,
        auto_load_data: bool = True,
        pms_parquet_path: Path = DEFAULT_PMS_PARQUET,
        matches_parquet_path: Path = DEFAULT_MATCHES_PARQUET,
        rosters_parquet_path: Path = DEFAULT_ROSTERS_PARQUET,
        # Cross-league portability physics (defaults: IT_M->PL_M = 1.12/+0.14; PL_M->IT_M = 0.89/-0.12)
        gamma_it_to_pl: Optional[float] = None,
        delta_it_to_pl: Optional[float] = None,
        # Base volleyball rally physics
        base_sideout_prob: float = 0.655,
        home_venue_logit: float = 0.022,
        covid_venue_mult: float = 0.25,
        # 4-pillar CES role-bottleneck & matchup vulnerability
        ces_rho: float = -1.6,
        role_weights: Tuple[float, float, float, float] = (0.24, 0.34, 0.24, 0.18),
        gamma_serve_vs_rec: float = 0.55,
        kappa_vuln: float = 0.055,
        kappa_synergy: float = 0.032,
        w_matchup: float = 0.030,
        # Player & lineup dynamics
        player_lr_pl: float = 0.145,
        player_lr_it: float = 0.125,
        lineup_decay: float = 0.68,
        season_player_carryover: float = 0.86,
        # Club-continuity Bayesian-physics core
        v_init_mu: float = 1.65,
        v_min_mu: float = 0.20,
        v_max: float = 2.40,
        r_obs_mu: float = 2.60,
        eta_opp_mu: float = 0.35,
        q_drift_mu_per_day: float = 0.0036,
        gamma_var_shrink_mu: float = 0.44,
        alpha_fast_form: float = 0.22,
        fast_form_lr: float = 0.26,
        tau_form_days: float = 28.0,
        season_club_carryover: float = 0.66,
        v_offseason_mu: float = 0.60,
        promoted_mu_prior: float = -0.30,
        fortress_lr: float = 0.009,
        # Unified sideout scaling & epistemic dispersion
        tensor_scale_logit: float = 0.175,
        core_scale_logit: float = 0.205,
        sigma_base: float = 0.145,
        c_epi_mu: float = 0.018,
        c_churn_disp: float = 0.032,
        c_vol: float = 0.014,
        playoff_disp_mult: float = 1.08,
        hysteresis_logit: float = 0.055,
        # Strictly causal day-batched 1D thermodynamic temperature beta_t
        temp_lr_damp: float = 0.80,
        temp_decay: float = 0.996,
        temp_prior_hess: float = 18.0,
        temp_beta_min: float = 0.55,
        temp_beta_max: float = 3.0,
        target_league: str = "PL_M",
    ) -> None:
        super().__init__()
        self.target_league = str(target_league)
        self._target_country = "IT" if self.target_league == "IT_M" else "PL"
        self._ext_country = "PL" if self.target_league == "IT_M" else "IT"

        if pl_pms_by_match is not None and it_timeline is not None:
            self._pl_pms_by_match = pl_pms_by_match
            self._it_timeline = it_timeline
        elif auto_load_data:
            self._pl_pms_by_match, self._it_timeline = load_cross_league_pms_data(
                pms_parquet=pms_parquet_path,
                matches_parquet=matches_parquet_path,
                target_league=self.target_league,
            )
        else:
            self._pl_pms_by_match = {}
            self._it_timeline = []

        if player_biometrics is not None:
            self._biometrics = player_biometrics
        elif auto_load_data:
            self._biometrics = load_static_player_biometrics(rosters_parquet_path)
        else:
            self._biometrics = {}

        self._it_cursor: int = 0
        self._it_matches_ingested: int = 0
        self._it_club_core: Dict[str, float] = {}

        # Parameters
        if gamma_it_to_pl is None:
            gamma_val = 0.89 if self.target_league == "IT_M" else 1.12
        else:
            gamma_val = float(gamma_it_to_pl)
        if delta_it_to_pl is None:
            delta_val = -0.12 if self.target_league == "IT_M" else 0.14
        else:
            delta_val = float(delta_it_to_pl)
        self.gamma_it_to_pl = gamma_val
        self.delta_it_to_pl = delta_val
        self.gamma_transfer = gamma_val
        self.delta_transfer = delta_val
        self.theta_0 = logit(base_sideout_prob)
        self.home_venue_logit = float(home_venue_logit)
        self.covid_venue_mult = float(covid_venue_mult)

        self.ces_rho = float(ces_rho)
        w_sum = sum(role_weights)
        self.role_weights = tuple(w / w_sum for w in role_weights)
        self.gamma_serve_vs_rec = float(gamma_serve_vs_rec)
        self.kappa_vuln = float(kappa_vuln)
        self.kappa_synergy = float(kappa_synergy)
        self.w_matchup = float(w_matchup)

        self.player_lr_pl = float(player_lr_pl)
        self.player_lr_it = float(player_lr_it)
        self.lineup_decay = float(lineup_decay)
        self.season_player_carryover = float(season_player_carryover)

        self.v_init_mu = float(v_init_mu)
        self.v_min_mu = float(v_min_mu)
        self.v_max = float(v_max)
        self.r_obs_mu = float(r_obs_mu)
        self.eta_opp_mu = float(eta_opp_mu)
        self.q_drift_mu_per_day = float(q_drift_mu_per_day)
        self.gamma_var_shrink_mu = float(gamma_var_shrink_mu)
        self.alpha_fast_form = float(alpha_fast_form)
        self.fast_form_lr = float(fast_form_lr)
        self.tau_form_days = float(tau_form_days)
        self.season_club_carryover = float(season_club_carryover)
        self.v_offseason_mu = float(v_offseason_mu)
        self.promoted_mu_prior = float(promoted_mu_prior)
        self.fortress_lr = float(fortress_lr)

        self.tensor_scale_logit = float(tensor_scale_logit)
        self.core_scale_logit = float(core_scale_logit)
        self.sigma_base = float(sigma_base)
        self.c_epi_mu = float(c_epi_mu)
        self.c_churn_disp = float(c_churn_disp)
        self.c_vol = float(c_vol)
        self.playoff_disp_mult = float(playoff_disp_mult)
        self.hysteresis_logit = float(hysteresis_logit)

        # Strictly causal day-batched 1D thermodynamic temperature beta_t
        self.beta_temp: float = 1.0
        self.temp_lr_damp = float(temp_lr_damp)
        self.temp_decay = float(temp_decay)
        self.temp_cum_hess: float = float(temp_prior_hess)
        self.temp_beta_min = float(temp_beta_min)
        self.temp_beta_max = float(temp_beta_max)
        self._pending_temp_date: Optional[str] = None
        self._pending_grad_sum: float = 0.0
        self._pending_hess_sum: float = 0.0

        # Per-league strictly causal running stat normalizers (rec, att, srvblk, score)
        self._league_stats: Dict[str, Tuple[_CausalRunningStat, ...]] = {
            "PL": (
                _CausalRunningStat(0.38, 0.14),   # reception quality
                _CausalRunningStat(0.85, 0.95),   # net attack per set
                _CausalRunningStat(0.45, 0.55),   # serve+block index per set
                _CausalRunningStat(0.40, 1.85),   # points_balance / earned_points per set
            ),
            "IT": (
                _CausalRunningStat(0.39, 0.14),
                _CausalRunningStat(0.90, 0.95),
                _CausalRunningStat(0.48, 0.55),
                _CausalRunningStat(0.45, 1.85),
            ),
        }

        # State dictionaries
        self.players: Dict[str, _PlayerCareerState] = {}
        self.clubs: Dict[str, _ClubFieldState] = {}
        self._seasons_seen: int = 0
        self._kickoff_cache: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
        self._kickoff_cache_date: Optional[str] = None

    # ------------------------------------------------------------------
    # State Helpers & Biological Aging Projection
    # ------------------------------------------------------------------
    def _get_club(self, club_id: str) -> _ClubFieldState:
        cid = str(club_id)
        if cid not in self.clubs:
            init_mu = self.promoted_mu_prior if self._seasons_seen >= 2 else 0.0
            self.clubs[cid] = _ClubFieldState(mu_slow=init_mu, v_mu=self.v_init_mu)
        return self.clubs[cid]

    def _get_player(self, player_key: str) -> _PlayerCareerState:
        pk = str(player_key)
        pst = self.players.get(pk)
        if pst is None:
            pst = _PlayerCareerState()
            # Gentle static biometric role-affinity prior (strictly time-invariant height_cm)
            bio = self._biometrics.get(pk)
            if bio is not None and bio[1] is not None:
                ht = bio[1]
                if ht >= 202.0:
                    pst.w_rec, pst.w_att, pst.w_srvblk, pst.w_flr = 0.10, 0.30, 0.42, 0.18
                elif ht <= 187.0:
                    pst.w_rec, pst.w_att, pst.w_srvblk, pst.w_flr = 0.48, 0.14, 0.12, 0.26
            self.players[pk] = pst
        return pst

    def _bio_age_ratio(self, player_key: str, prev_date_ord: int, cur_date_ord: int) -> float:
        """
        Compute causal biological aging multiplier g(age_now) / g(age_prev) across an
        offseason or long idle gap (> 60 days). Returns 1.0 if birth_year is unknown.
        """
        if prev_date_ord <= 0 or cur_date_ord <= prev_date_ord + 60:
            return 1.0
        bio = self._biometrics.get(player_key)
        if bio is None or bio[0] is None:
            return 1.0
        birth_year = bio[0]
        # Approximate fractional age using ordinal year
        age_prev = (prev_date_ord / 365.2425) + 1.0 - float(birth_year)
        age_cur = (cur_date_ord / 365.2425) + 1.0 - float(birth_year)
        if age_prev < 15.0 or age_cur > 48.0:
            return 1.0
        g_prev = _bio_aging_curve(age_prev)
        g_cur = _bio_aging_curve(age_cur)
        return min(max(g_cur / max(g_prev, 0.5), 0.88), 1.12)

    def _flush_temp_if_new_date(self, date_key: Optional[str]) -> None:
        """Flush accumulated previous-day 1D Newton gradient strictly BEFORE predicting a new date."""
        if date_key is None:
            return
        if self._pending_temp_date is not None and date_key != self._pending_temp_date:
            if self._pending_hess_sum > 0.0:
                self.temp_cum_hess = self.temp_decay * self.temp_cum_hess + self._pending_hess_sum
                step = self.temp_lr_damp * self._pending_grad_sum / max(self.temp_cum_hess, 1.0)
                self.beta_temp = min(max(self.beta_temp + step, self.temp_beta_min), self.temp_beta_max)
            self._pending_grad_sum = 0.0
            self._pending_hess_sum = 0.0
            self._pending_temp_date = date_key
        elif self._pending_temp_date is None:
            self._pending_temp_date = date_key

    def on_new_season(self, new_season: str, season_meta: Optional[Dict[str, Any]] = None) -> None:
        self._seasons_seen += 1
        gp = self.season_player_carryover
        for pst in self.players.values():
            pst.rec *= gp
            pst.att *= gp
            pst.srvblk *= gp
            pst.flr *= gp

        gc = self.season_club_carryover
        gc2 = gc * gc
        for cst in self.clubs.values():
            cst.mu_slow *= gc
            cst.mu_fast = 0.0
            cst.v_mu = min(self.v_max, gc2 * cst.v_mu + self.v_offseason_mu)
            cst.fortress_resid *= 0.82
            cst.resid_vol = 0.70 * cst.resid_vol + 0.30 * 0.30

            # Snapshot completed season's normalized lineup for next-season churn entropy
            if cst.cur_season_weights:
                cst.prev_season_dist = _normalize_dist(cst.cur_season_weights)
                cst.cur_season_weights = {}
            elif cst.lineup_weights:
                cst.prev_season_dist = _normalize_dist(cst.lineup_weights)

            # Softly carry over prior lineup weights until new-season lineups are observed;
            # transferred players are detached immediately on their first match for a new club.
            cst.lineup_weights = {
                pk: 0.42 * w for pk, w in cst.lineup_weights.items() if w > 0.14
            }
            cst.roster_shock_entropy = max(cst.roster_shock_entropy, 0.42)
            cst.pms_recency *= 0.45
            cst.matches_season = 0

    # ------------------------------------------------------------------
    # Strictly Causal Cross-League IT_M Ingestion Cursor (it_date < cur_date)
    # ------------------------------------------------------------------
    def _ingest_player_record(
        self,
        rec: _PmsTuple,
        league: str,
        opp_core: float,
        team_margin_bonus: float,
        tot_sets: int,
        match_date_ord: int,
        season: Optional[str],
    ) -> None:
        (
            cid, pk, is_lib, sp_raw, score_raw,
            srv_tot, srv_ace, srv_err,
            rec_tot, rec_err, rec_pos, rec_prf,
            att_tot, att_pts, att_err, att_blk,
            blk_pts, blk_tch,
        ) = rec

        sp = max(sp_raw, 1.0)
        pst = self._get_player(pk)

        # Apply biological aging projection across offseason / long idle gaps before updating
        if match_date_ord > 0 and pst.last_date_ord > 0 and match_date_ord > pst.last_date_ord + 60:
            bio_r = self._bio_age_ratio(pk, pst.last_date_ord, match_date_ord)
            if abs(bio_r - 1.0) > 1e-4:
                pst.rec *= bio_r
                pst.att *= bio_r
                pst.srvblk *= bio_r
                pst.flr *= bio_r

        # Causal league running normalizers (read BEFORE updating standardizer!)
        st_rec, st_att, st_sb, st_sc = self._league_stats[league]

        # 1. Infer functional role affinities from observed volleyball actions
        blk_act = blk_pts + 0.35 * blk_tch
        raw_rec = (4.2 if is_lib else 0.0) + 0.18 * (rec_tot / sp)
        raw_att = 0.24 * (att_tot / sp) + 0.10 * (srv_ace / sp)
        raw_sb = (0.0 if is_lib else 0.85 * (blk_act / sp)) + 0.20 * (srv_tot / sp) + (
            0.30 if (not is_lib and rec_tot <= 1.0 and blk_act >= 1.0) else 0.0
        )
        raw_flr = 0.60 if (not is_lib and att_tot / sp < 1.5 and rec_tot / sp < 1.0) else 0.20
        r_sum = max(raw_rec + raw_att + raw_sb + raw_flr, 1e-6)
        aff = (raw_rec / r_sum, raw_att / r_sum, raw_sb / r_sum, raw_flr / r_sum)

        a_lr = 0.25 if pst.sets_total < 20.0 else 0.08
        pst.w_rec = (1.0 - a_lr) * pst.w_rec + a_lr * aff[0]
        pst.w_att = (1.0 - a_lr) * pst.w_att + a_lr * aff[1]
        pst.w_srvblk = (1.0 - a_lr) * pst.w_srvblk + a_lr * aff[2]
        pst.w_flr = (1.0 - a_lr) * pst.w_flr + a_lr * aff[3]

        # 2. League-normalized per-set production (opponent-adjusted)
        opp_adj = 0.28 * opp_core
        sc_ps = max(min(score_raw / sp, 5.5), -5.5)
        z_sc = st_sc.zscore(sc_ps)

        # Reception / Libero Shield observation
        if rec_tot >= 3.0:
            r_err_rate = rec_err / rec_tot
            if rec_pos >= 0.0 and rec_prf >= 0.0:
                rec_metric = (0.5 * rec_pos + 0.5 * rec_prf) / 100.0 - 1.35 * r_err_rate
            else:
                rec_metric = 0.42 - 1.55 * r_err_rate
            z_rec = st_rec.zscore(rec_metric)
            st_rec.update(rec_metric)
            obs_rec = 0.80 * z_rec + 0.25 * team_margin_bonus + opp_adj
        else:
            obs_rec = 0.45 * z_sc + 0.35 * team_margin_bonus + opp_adj

        # Primary Scoring / Attack Efficiency Core observation
        att_net_ps = (att_pts - att_err - att_blk) / sp
        z_att = st_att.zscore(att_net_ps)
        if att_tot >= 3.0:
            st_att.update(att_net_ps)
            att_eff = (att_pts - att_err - att_blk) / att_tot
            obs_att = 0.60 * z_att + 0.30 * (att_eff - 0.28) * 3.5 + 0.25 * z_sc + opp_adj
        else:
            obs_att = 0.50 * z_att + 0.35 * z_sc + opp_adj

        # Serve-Pressure & Net Block Wall observation
        srv_net_ps = (srv_ace - 0.35 * srv_err) / sp
        sb_metric = 0.65 * (blk_act / sp) + 0.55 * srv_net_ps
        z_sb = st_sb.zscore(sb_metric)
        if srv_tot >= 2.0 or blk_act > 0.0:
            st_sb.update(sb_metric)
        obs_sb = 0.75 * z_sb + 0.25 * z_sc + opp_adj

        # Court Floor / Setter & Cohesion observation
        obs_flr = 0.65 * team_margin_bonus + 0.35 * z_sc + opp_adj

        st_sc.update(sc_ps)

        # 3. Cross-league strength translation (external league -> target league skill units)
        if league == self._ext_country:
            g = self.gamma_transfer
            # Full-time external-league contributors earn calibrated league-strength translation
            play_share = min(1.0, sp / float(max(tot_sets, 3)))
            d = self.delta_transfer * play_share
            obs_rec = g * obs_rec + d
            obs_att = g * obs_att + d
            obs_sb = g * obs_sb + d
            obs_flr = g * obs_flr + d
            base_lr = self.player_lr_it
        else:
            base_lr = self.player_lr_pl

        if league == "IT":
            pst.it_sets += sp
        else:
            pst.pl_sets += sp

        lr = base_lr * min(1.0, sp / 3.0)
        pst.rec = max(min(pst.rec + lr * (max(min(obs_rec, 2.6), -2.6) - pst.rec), 2.4), -2.4)
        pst.att = max(min(pst.att + lr * (max(min(obs_att, 2.6), -2.6) - pst.att), 2.4), -2.4)
        pst.srvblk = max(min(pst.srvblk + lr * (max(min(obs_sb, 2.6), -2.6) - pst.srvblk), 2.4), -2.4)
        pst.flr = max(min(pst.flr + lr * (max(min(obs_flr, 2.6), -2.6) - pst.flr), 2.4), -2.4)

        pst.sets_total += sp
        if match_date_ord > pst.last_date_ord:
            pst.last_date_ord = match_date_ord
        pst.last_league = league
        if season is not None:
            pst.last_season = season

    def _advance_it_cursor(self, target_date_ord: int) -> None:
        """
        Strictly causal cross-league cursor: ingests all IT_M SuperLega matches with
        `it_date_ord < target_date_ord` (STRICT inequality: zero same-day or future leakage!).
        """
        timeline = self._it_timeline
        n_it = len(timeline)
        idx = self._it_cursor
        while idx < n_it and timeline[idx][0] < target_date_ord:
            ev_date_ord, _mid, hid, aid, obs_bal, tot_sets, p_rows = timeline[idx]
            h_core = self._it_club_core.get(hid, 0.0)
            a_core = self._it_club_core.get(aid, 0.0)

            # Ingest IT_M players using strictly pre-match IT_M opponent cores
            for rec in p_rows:
                cid = rec[0]
                if cid == hid:
                    opp_c = a_core
                    t_bonus = (obs_bal - 0.5) * 3.5
                elif cid == aid:
                    opp_c = h_core
                    t_bonus = (0.5 - obs_bal) * 3.5
                else:
                    continue
                self._ingest_player_record(
                    rec=rec,
                    league=self._ext_country,
                    opp_core=opp_c,
                    team_margin_bonus=t_bonus,
                    tot_sets=tot_sets,
                    match_date_ord=ev_date_ord,
                    season=None,
                )

            # Update lightweight causal IT_M club strength tracker AFTER player ingestion
            exp_bal = sigmoid(0.16 * (h_core - a_core) + 0.08)
            err = max(min(obs_bal - (0.5 + 0.16 * (exp_bal - 0.5)), 0.18), -0.18)
            delta = 0.72 * err
            self._it_club_core[hid] = max(min(h_core + delta, 2.2), -2.2)
            self._it_club_core[aid] = max(min(a_core - delta, 2.2), -2.2)

            idx += 1
            self._it_matches_ingested += 1
        self._it_cursor = idx

    # ------------------------------------------------------------------
    # Club Roster Topology & Kickoff Physics
    # ------------------------------------------------------------------
    def _compute_club_roster_field(
        self,
        club_id: str,
        cur_date_ord: int,
        explicit_lineup: Optional[List[str]] = None,
    ) -> Tuple[float, float, Tuple[float, float, float, float], int]:
        """
        Compute club's 4-pillar CES Bottleneck Potential T_c, causal coverage confidence,
        role vector (R_rec, R_att, R_srvblk, R_flr), and count of active IT_M-experienced players.
        Uses ONLY strictly prior causal lineup weights (or optional pre-match announced lineup).
        """
        cst = self._get_club(club_id)
        if explicit_lineup:
            weights = {_canonicalize_player_name(pk): 1.0 for pk in explicit_lineup if pk}
        else:
            weights = cst.lineup_weights

        if not weights:
            return 0.0, 0.0, (0.0, 0.0, 0.0, 0.0), 0

        num = [0.0, 0.0, 0.0, 0.0]
        den = [0.0, 0.0, 0.0, 0.0]
        known_weight = 0.0
        total_weight = 0.0
        it_exp_players = 0

        for pk, lw in weights.items():
            if lw <= 1e-4:
                continue
            total_weight += lw
            pst = self.players.get(pk)
            if pst is None or pst.sets_total < 1.0:
                continue

            ext_sets = pst.pl_sets if self._ext_country == "PL" else pst.it_sets
            if ext_sets >= 10.0:
                it_exp_players += 1

            # Bayesian sample-size shrinkage + causal biological aging projection
            shrink = pst.sets_total / (pst.sets_total + 12.0)
            bio_r = self._bio_age_ratio(pk, pst.last_date_ord, cur_date_ord) if cur_date_ord > 0 else 1.0
            eff_scale = shrink * bio_r

            known_weight += lw * shrink
            role_aff = (pst.w_rec, pst.w_att, pst.w_srvblk, pst.w_flr)
            role_val = (pst.rec, pst.att, pst.srvblk, pst.flr)
            for r in range(4):
                eff_w = lw * role_aff[r]
                num[r] += eff_w * (role_val[r] * eff_scale)
                den[r] += eff_w

        if total_weight <= 1e-6 or known_weight <= 1e-6:
            return 0.0, 0.0, (0.0, 0.0, 0.0, 0.0), it_exp_players

        roles = [
            num[r] / (den[r] + 0.35) if den[r] > 0.0 else 0.0
            for r in range(4)
        ]

        # Non-linear CES Weakest-Link Bottleneck Potential (rho = -1.6)
        rho = self.ces_rho
        ces_acc = 0.0
        for r in range(4):
            u_r = max(_softplus(1.6 + roles[r]), 0.05)
            ces_acc += self.role_weights[r] * (u_r ** rho)
        t_c = (ces_acc ** (1.0 / rho)) - _U0

        cov_lineup = min(1.0, known_weight / max(total_weight, 1e-6))
        cov_recency = min(1.0, cst.pms_recency / 1.5)
        confidence = cov_lineup * (0.35 + 0.65 * cov_recency)
        return float(t_c), float(confidence), (roles[0], roles[1], roles[2], roles[3]), it_exp_players

    def _venue_logit(self, h_club: _ClubFieldState, match: Dict[str, Any]) -> float:
        if is_neutral_match(match):
            return 0.0
        base = self.home_venue_logit + h_club.fortress_resid
        if safe_bool(match.get("is_covid_empty_arena"), False):
            return base * self.covid_venue_mult
        return base

    def _compute_kickoff_physics(self, match: Dict[str, Any]) -> Dict[str, Any]:
        hid = str(match["home_club_id"])
        aid = str(match["away_club_id"])
        h_club = self._get_club(hid)
        a_club = self._get_club(aid)

        dt = parse_match_date(match.get("date"))
        cur_date_ord = dt.toordinal() if dt is not None else 0

        # Strictly causal idle-time epistemic drift & fast-form decay (read-only snapshot)
        def _drift_snapshot(cst: _ClubFieldState) -> Tuple[float, float]:
            if cur_date_ord > 0 and cst.last_match_date_ord > 0 and cur_date_ord > cst.last_match_date_ord:
                dt_days = min(float(cur_date_ord - cst.last_match_date_ord), 90.0)
            else:
                dt_days = 0.0
            v_mu = min(self.v_max, cst.v_mu + self.q_drift_mu_per_day * dt_days)
            mu_fast = cst.mu_fast * math.exp(-dt_days / self.tau_form_days) if dt_days > 0.0 else cst.mu_fast
            return v_mu, mu_fast

        h_vmu, h_muf = _drift_snapshot(h_club)
        a_vmu, a_muf = _drift_snapshot(a_club)

        # Compute 4-pillar Cross-League Roster Field potentials
        pm_lineup = match.get("prematch_lineup") or {}
        t_h, conf_h, roles_h, it_h = self._compute_club_roster_field(hid, cur_date_ord, pm_lineup.get("home"))
        t_a, conf_a, roles_a, it_a = self._compute_club_roster_field(aid, cur_date_ord, pm_lineup.get("away"))
        conf = math.sqrt(max(0.0, conf_h * conf_a))

        # Roster-Shock Entropy (offseason + intra-season lineup churn)
        churn_h = h_club.roster_shock_entropy
        churn_a = a_club.roster_shock_entropy
        mean_churn = 0.5 * (churn_h + churn_a)

        # Dynamic trust blending: high roster churn & early season shift trust toward Roster Field!
        min_sg = min(h_club.matches_season, a_club.matches_season)
        early_boost = 0.24 * math.exp(-min_sg / 4.5)
        churn_boost = 0.20 * mean_churn
        base_tensor_share = min(0.76, 0.34 + early_boost + churn_boost)
        w_tensor = conf * base_tensor_share

        # Club-continuity core differential
        h_mu_eff = h_club.mu_slow + self.alpha_fast_form * h_muf
        a_mu_eff = a_club.mu_slow + self.alpha_fast_form * a_muf
        mu_diff = h_mu_eff - a_mu_eff

        diff_tensor = self.tensor_scale_logit * (t_h - t_a)
        diff_core = self.core_scale_logit * mu_diff
        net_diff = w_tensor * diff_tensor + (1.0 - w_tensor) * diff_core

        # Asymmetric Cross-Team Role Matchup Interaction (Reception Shield vs Serve-Block Wall + Attack Synergy)
        # roles = (R_rec, R_att, R_srvblk, R_flr)
        vuln_h = max(0.0, roles_a[2] - roles_h[0])
        q_rec_h = roles_h[0] - self.gamma_serve_vs_rec * roles_a[2] - self.kappa_vuln * (vuln_h * vuln_h)
        syn_h = self.kappa_synergy * math.tanh(q_rec_h) * roles_h[1]

        vuln_a = max(0.0, roles_h[2] - roles_a[0])
        q_rec_a = roles_a[0] - self.gamma_serve_vs_rec * roles_h[2] - self.kappa_vuln * (vuln_a * vuln_a)
        syn_a = self.kappa_synergy * math.tanh(q_rec_a) * roles_a[1]

        matchup_h = conf * (self.w_matchup * q_rec_h + syn_h)
        matchup_a = conf * (self.w_matchup * q_rec_a + syn_a)

        venue_logit = self._venue_logit(h_club, match)

        p_so_h = min(max(sigmoid(self.theta_0 + venue_logit + net_diff + matchup_h), 0.42), 0.85)
        p_so_a = min(max(sigmoid(self.theta_0 - venue_logit - net_diff + matchup_a), 0.42), 0.85)

        # Epistemic + Roster-Shock Entropy driven match-day dispersion
        disp_sq = (
            self.sigma_base * self.sigma_base
            + self.c_epi_mu * (h_vmu + a_vmu)
            + self.c_churn_disp * (churn_h + churn_a) * (1.0 - 0.35 * conf)
            + self.c_vol * (h_club.resid_vol + a_club.resid_vol)
        )
        disp = math.sqrt(max(disp_sq, 1e-4))
        if is_playoff_match(match):
            disp *= self.playoff_disp_mult
        disp = min(max(disp, 0.11), 0.44)

        # Solve exact Absorbing Rally Markov Chain across 5 Gauss-Hermite nodes
        l_h0 = logit(p_so_h, eps=1e-4)
        l_a0 = logit(p_so_a, eps=1e-4)
        l25_list: List[float] = []
        l15_list: List[float] = []
        for z_k in _GH5_Z:
            shock = disp * z_k
            psh = sigmoid(l_h0 + shock)
            psa = sigmoid(l_a0 - shock)
            p25 = solve_set_markov_chain(psh, psa, target_pts=25)
            p15 = solve_set_markov_chain(psh, psa, target_pts=15)
            l25_list.append(logit(p25, eps=1e-5))
            l15_list.append(logit(p15, eps=1e-5))

        l25_nodes = tuple(l25_list)
        l15_nodes = tuple(l15_list)
        p_home_raw, probs_raw = _integrate_bo5_from_node_logits(
            l25_nodes, l15_nodes, delta_shift=0.0, hysteresis_logit=self.hysteresis_logit
        )

        return {
            "p_home_raw": p_home_raw,
            "probs_raw": probs_raw,
            "l25_nodes": l25_nodes,
            "l15_nodes": l15_nodes,
            "p_so_h": p_so_h,
            "p_so_a": p_so_a,
            "t_h": t_h,
            "t_a": t_a,
            "mu_diff": mu_diff,
            "conf": conf,
            "w_tensor": w_tensor,
            "churn_h": churn_h,
            "churn_a": churn_a,
            "it_h": it_h,
            "it_a": it_a,
            "roles_h": roles_h,
            "roles_a": roles_a,
            "disp": disp,
            "h_vmu": h_vmu,
            "a_vmu": a_vmu,
            "h_muf": h_muf,
            "a_muf": a_muf,
            "venue_logit": venue_logit,
        }

    def _project_calibrated_set_probs(
        self,
        p_home_cal: float,
        l25_nodes: Tuple[float, ...],
        l15_nodes: Tuple[float, ...],
        probs_raw: np.ndarray,
        p_home_raw: float,
    ) -> np.ndarray:
        """
        Project calibrated p_home_cal into coherent 6-way Bo5 set probabilities via
        11-step bisection on the 5 cached Gauss-Hermite Markov node logits (O(1)).
        """
        if abs(p_home_cal - p_home_raw) < 1e-4:
            return probs_raw

        lo, hi = -3.5, 3.5
        best_probs = probs_raw
        for _ in range(13):
            mid = 0.5 * (lo + hi)
            p_mid, probs_mid = _integrate_bo5_from_node_logits(
                l25_nodes, l15_nodes, delta_shift=mid, hysteresis_logit=self.hysteresis_logit
            )
            best_probs = probs_mid
            if p_mid < p_home_cal:
                lo = mid
            else:
                hi = mid

        h_sum = float(best_probs[0] + best_probs[1] + best_probs[2])
        a_sum = float(best_probs[3] + best_probs[4] + best_probs[5])
        out = best_probs.copy()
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
        raw_season = match.get("season")
        season = str(raw_season).strip() if raw_season is not None else ""
        if season and season.lower() != "none":
            self.maybe_transition_season(season)

        dt = parse_match_date(match.get("date"))
        date_key = dt.isoformat() if dt is not None else None
        self._flush_temp_if_new_date(date_key)

        if dt is not None:
            # Advance IT_M SuperLega cursor strictly BEFORE current PL_M match date (<)
            self._advance_it_cursor(dt.toordinal())

        phys = self._compute_kickoff_physics(match)

        # Cache kickoff physics for same-day update() (avoids redundant 5-node DP in update)
        mid = str(match.get("match_id", ""))
        if mid and date_key is not None:
            if self._kickoff_cache_date != date_key:
                self._kickoff_cache.clear()
                self._kickoff_cache_date = date_key
            h_cur = self._get_club(match["home_club_id"])
            a_cur = self._get_club(match["away_club_id"])
            self._kickoff_cache[(mid, date_key, h_cur.matches_total, a_cur.matches_total)] = phys

        p_home_raw = phys["p_home_raw"]
        z_raw = logit(min(max(p_home_raw, 1e-4), 1.0 - 1e-4), eps=1e-6)
        p_home_cal = min(max(sigmoid(self.beta_temp * z_raw), 1e-5), 1.0 - 1e-5)

        if compute_set_probs:
            probs_cal = self._project_calibrated_set_probs(
                p_home_cal=p_home_cal,
                l25_nodes=phys["l25_nodes"],
                l15_nodes=phys["l15_nodes"],
                probs_raw=phys["probs_raw"],
                p_home_raw=p_home_raw,
            )
        else:
            probs_cal = phys["probs_raw"]

        return {
            "p_home": float(p_home_cal),
            "set_probs": {k: float(probs_cal[i]) for i, k in enumerate(EXACT_SCORE_KEYS)},
            "diagnostics": {
                "p_home_raw": round(p_home_raw, 4),
                "beta_temp": round(self.beta_temp, 4),
                "tensor_home": round(phys["t_h"], 4),
                "tensor_away": round(phys["t_a"], 4),
                "mu_diff": round(phys["mu_diff"], 4),
                "pms_confidence": round(phys["conf"], 4),
                "w_tensor": round(phys["w_tensor"], 4),
                "churn_home": round(phys["churn_h"], 3),
                "churn_away": round(phys["churn_a"], 3),
                "it_exp_home": phys["it_h"],
                "it_exp_away": phys["it_a"],
                "it_matches_ingested": self._it_matches_ingested,
                "dispersion": round(phys["disp"], 4),
                "roles_home": [round(x, 3) for x in phys["roles_h"]],
                "roles_away": [round(x, 3) for x in phys["roles_a"]],
            },
        }

    def update(self, match: Dict[str, Any]) -> None:
        raw_season = match.get("season")
        season = str(raw_season).strip() if raw_season is not None else ""
        if season and season.lower() != "none":
            self.maybe_transition_season(season)

        dt = parse_match_date(match.get("date"))
        date_key = dt.isoformat() if dt is not None else None
        self._flush_temp_if_new_date(date_key)

        cur_date_ord = dt.toordinal() if dt is not None else 0
        if cur_date_ord > 0:
            self._advance_it_cursor(cur_date_ord)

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
        h_club = self._get_club(hid)
        a_club = self._get_club(aid)

        # Retrieve or compute strictly pre-match kickoff state
        mid = str(match.get("match_id", ""))
        cache_key = (mid, date_key, h_club.matches_total, a_club.matches_total) if (mid and date_key) else None
        phys = self._kickoff_cache.pop(cache_key, None) if cache_key is not None else None
        if phys is None:
            phys = self._compute_kickoff_physics(match)

        # 1. Accumulate day-batched 1D thermodynamic temperature Newton gradient & Hessian
        p_home_raw = phys["p_home_raw"]
        z_raw = logit(min(max(p_home_raw, 1e-4), 1.0 - 1e-4), eps=1e-6)
        p_cal = min(max(sigmoid(self.beta_temp * z_raw), 1e-5), 1.0 - 1e-5)
        self._pending_grad_sum += (y_home - p_cal) * z_raw
        self._pending_hess_sum += p_cal * (1.0 - p_cal) * (z_raw * z_raw)

        # 2. Update Bayesian-physics club-continuity core
        h_vmu = phys["h_vmu"]
        a_vmu = phys["a_vmu"]
        h_muf = phys["h_muf"]
        a_muf = phys["a_muf"]
        h_mu_pre = h_club.mu_slow
        a_mu_pre = a_club.mu_slow

        p_so_h = phys["p_so_h"]
        p_so_a = phys["p_so_a"]
        exp_pt_share = p_so_h / (p_so_h + p_so_a)

        obs_pt_share = extract_point_share(match)
        obs_set_share = hs_i / float(tot_sets)
        set_equiv_pt = 0.5 + 0.16 * (obs_set_share - 0.5)
        obs_bal = (0.65 * obs_pt_share + 0.35 * set_equiv_pt) if obs_pt_share is not None else set_equiv_pt
        bal_err = max(min(obs_bal - exp_pt_share, 0.18), -0.18)

        # Precision-sharing Kalman-physics gain (amplified by roster-shock churn!)
        h_churn_boost = 1.0 + 0.45 * h_club.roster_shock_entropy
        a_churn_boost = 1.0 + 0.45 * a_club.roster_shock_entropy
        k_h = min(0.55, (h_vmu * h_churn_boost) / (h_vmu + self.eta_opp_mu * a_vmu + self.r_obs_mu))
        k_a = min(0.55, (a_vmu * a_churn_boost) / (a_vmu + self.eta_opp_mu * h_vmu + self.r_obs_mu))

        delta_mu = 6.6 * bal_err
        h_club.mu_slow = max(min(h_club.mu_slow + k_h * delta_mu, 2.8), -2.8)
        a_club.mu_slow = max(min(a_club.mu_slow - k_a * delta_mu, 2.8), -2.8)

        h_club.mu_fast = max(min((1.0 - self.fast_form_lr) * h_muf + self.fast_form_lr * delta_mu, 2.0), -2.0)
        a_club.mu_fast = max(min((1.0 - self.fast_form_lr) * a_muf - self.fast_form_lr * delta_mu, 2.0), -2.0)

        h_club.v_mu = max(self.v_min_mu, h_vmu * (1.0 - self.gamma_var_shrink_mu * k_h))
        a_club.v_mu = max(self.v_min_mu, a_vmu * (1.0 - self.gamma_var_shrink_mu * k_a))

        # Residual volatility EWMA
        abs_err_scaled = min(abs(bal_err) * 4.0, 1.2)
        h_club.resid_vol = 0.88 * h_club.resid_vol + 0.12 * abs_err_scaled
        a_club.resid_vol = 0.88 * a_club.resid_vol + 0.12 * abs_err_scaled

        # Club-specific Home Fortress Resonance residual update (non-neutral, non-COVID only)
        if not is_neutral_match(match) and not safe_bool(match.get("is_covid_empty_arena"), False):
            h_club.fortress_resid = max(
                min(h_club.fortress_resid + self.fortress_lr * bal_err * 3.0, 0.045),
                -0.030,
            )

        # 3. Strictly post-match PL_M player ingestion & Roster-Shock Entropy update
        pms_rows = self._pl_pms_by_match.get(mid)
        if pms_rows:
            # Snapshot pre-match normalized lineups for intra-season shock calculation
            pre_dist_h = _normalize_dist(h_club.lineup_weights)
            pre_dist_a = _normalize_dist(a_club.lineup_weights)

            for cid in (hid, aid):
                cst = self._get_club(cid)
                cst.lineup_weights = {
                    pk: w * self.lineup_decay
                    for pk, w in cst.lineup_weights.items()
                    if w * self.lineup_decay > 0.08
                }
                cst.pms_recency = min(3.0, cst.pms_recency * 0.85 + 1.0)

            match_lineup_h: Dict[str, float] = {}
            match_lineup_a: Dict[str, float] = {}

            for rec in pms_rows:
                cid = rec[0]
                if cid not in (hid, aid):
                    continue
                pk = rec[1]
                sp = max(rec[3], 1.0)
                opp_core = a_mu_pre if cid == hid else h_mu_pre
                team_margin_bonus = (obs_bal - 0.5) * (1.0 if cid == hid else -1.0) * 3.5

                pst = self._get_player(pk)
                # Transfer detection: if player moved to a new PL_M club, immediately detach from old club!
                if pst.last_pl_club_id is not None and pst.last_pl_club_id != cid:
                    old_club = self.clubs.get(pst.last_pl_club_id)
                    if old_club is not None and pk in old_club.lineup_weights:
                        del old_club.lineup_weights[pk]
                pst.last_pl_club_id = cid

                cst = self._get_club(cid)
                play_share = min(1.0, sp / float(tot_sets))
                cst.lineup_weights[pk] = cst.lineup_weights.get(pk, 0.0) + play_share
                cst.cur_season_weights[pk] = cst.cur_season_weights.get(pk, 0.0) + play_share
                if cid == hid:
                    match_lineup_h[pk] = match_lineup_h.get(pk, 0.0) + play_share
                else:
                    match_lineup_a[pk] = match_lineup_a.get(pk, 0.0) + play_share

                self._ingest_player_record(
                    rec=rec,
                    league=self._target_country,
                    opp_core=opp_core,
                    team_margin_bonus=team_margin_bonus,
                    tot_sets=tot_sets,
                    match_date_ord=cur_date_ord,
                    season=season,
                )

            # Update Roster-Shock Entropy for both clubs from offseason + intra-season overlap
            for cst, pre_d, m_raw in (
                (h_club, pre_dist_h, match_lineup_h),
                (a_club, pre_dist_a, match_lineup_a),
            ):
                m_dist = _normalize_dist(m_raw)
                if not m_dist:
                    continue
                cur_dist = _normalize_dist(cst.lineup_weights)
                # Offseason continuity vs previous season (decays in relevance as season matures)
                off_churn = (
                    1.0 - _bhattacharyya_overlap(cur_dist, cst.prev_season_dist)
                    if cst.prev_season_dist
                    else 0.45
                )
                # Intra-season match-to-match lineup shock (injury / rotation / mid-season signing)
                intra_churn = 1.0 - _bhattacharyya_overlap(m_dist, pre_d) if pre_d else 0.35
                season_maturity = math.exp(-cst.matches_season / 6.0)
                obs_churn = season_maturity * off_churn + (1.0 - season_maturity) * intra_churn
                cst.roster_shock_entropy = min(
                    max(0.65 * cst.roster_shock_entropy + 0.35 * obs_churn, 0.05),
                    0.95,
                )
        else:
            # No PMS data for this match (e.g. 2008-10, 2024-25, 2026-27): gently decay recency
            h_club.pms_recency *= 0.82
            a_club.pms_recency *= 0.82
            h_club.roster_shock_entropy = 0.88 * h_club.roster_shock_entropy + 0.12 * 0.28
            a_club.roster_shock_entropy = 0.88 * a_club.roster_shock_entropy + 0.12 * 0.28

        if cur_date_ord > 0:
            h_club.last_match_date_ord = max(h_club.last_match_date_ord, cur_date_ord)
            a_club.last_match_date_ord = max(a_club.last_match_date_ord, cur_date_ord)
        h_club.matches_season += 1
        h_club.matches_total += 1
        a_club.matches_season += 1
        a_club.matches_total += 1


__all__ = [
    "CrossLeagueRosterField",
    "load_cross_league_pms_data",
    "load_static_player_biometrics",
]
