"""
Layer 3: Strictly Causal Cold-Start Player-Continuity Prior (Rounds 1-5)
and Pre-Match Star-Absence Shock Module.

ZERO LEAKAGE DESIGN:
  - `rosters_clean.parquet` carries `is_end_of_season_snapshot == True` (may contain
    mid-season transfers). We NEVER read season-S roster membership for pre-match features!
  - Instead, Cold-Start player strength is computed strictly from `player_match_stats_clean`
    (`has_match_record == True`, `played_in_match == True`) with daily barrier `date < cur_date`:
      * Each player accumulates a causal prior-season (`< S`) performance rating
        (points/set, attack eff, serve eff, blocks/set, win contribution, Bayesian-shrunk).
      * Known PL_W homonyms (`dominika nowakowska`, `marta wojcik`) are excluded from
        cross-club identity linking to prevent player conflation.
      * During early season S (e.g. rounds 2-8, after a club has >= 1 played match with PMS),
        we aggregate the prior-season individual ratings of players ALREADY observed playing
        for that club strictly before `cur_date`, plus `roster_continuity` (fraction of
        observed season-S sets played by returning players from the same club in S-1).
      * When season-S PMS is unavailable (`PL_M 2024-25`, `PL_M 2026-27`), `coldstart_gate`
        cleanly equals `0.0`!

PRE-MATCH SHOCK MODULE (`PreMatchShockAdjuster`):
  - Implements calibrated logit-space adjustments for known pre-match star absences
    in live forecasting (`PL_M 2026-27` CLI), grounded in Stage 1 empirical effect sizes:
      * Top-1 star absence: -9.63 pp (Men) / -7.98 pp (Women) at p=0.50
        -> logit shift -0.390 (M) / -0.322 (W).
      * Top-2 player absence: ~60% of Top-1 (-0.234 M / -0.193 W).
      * Named player lookup: optional automatic shock scaling from 2025-26 PMS usage/value
        when a specific player name is supplied.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

# Known true homonyms in PL_W 2013-22 (from HANDOFF_STAGE2.md QA audit)
EXCLUDED_HOMONYMS: Set[Tuple[str, str]] = {
    ("PL_W", "dominika nowakowska"),
    ("PL_W", "nowakowska dominika"),
    ("PL_W", "marta wojcik"),
    ("PL_W", "wojcik marta"),
}

# Empirically calibrated star-absence logit shifts (Stage 3 Red-Team audited on dev+oos_val)
# At p=0.50: M top1 (-0.350 -> -8.7 pp), top1_dominant (>=22% pts share: -0.430 -> -10.6 pp),
# top1_balanced (<22%: -0.200 -> -5.0 pp); libero M ~0 (-0.050), setter M (-0.220), oh (-0.220).
SHOCK_PRESETS_LOGIT: Dict[str, Dict[str, float]] = {
    "M": {
        "top1": -0.350,
        "top1_dominant": -0.430,
        "top1_balanced": -0.200,
        "top2": -0.195,
        "setter_elite": -0.260,
        "setter": -0.220,
        "setter_backup": -0.090,
        "opposite": -0.220,
        "oh": -0.220,
        "starter": -0.150,
        "libero": -0.050,
    },
    "W": {
        "top1": -0.420,
        "top1_dominant": -0.450,
        "top1_balanced": -0.220,
        "top2": -0.150,
        "setter": -0.180,
        "opposite": -0.220,
        "oh": -0.180,
        "starter": -0.140,
        "libero": -0.170,
    },
}


@dataclass
class _PlayerSeasonPerf:
    sets_sum: float = 0.0
    score_sum: float = 0.0
    matches: int = 0
    last_club_id: Optional[str] = None
    last_season_year: Optional[int] = None


def build_causal_coldstart_features(
    played: pd.DataFrame,
    pms: pd.DataFrame,
    scheduled: Optional[pd.DataFrame] = None,
    early_season_decay_games: float = 8.0,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Build strictly causal (`date < current_date`) player-continuity and prior-season
    lineup quality features for early-season Cold-Start correction (rounds 2-8).

    Never reads `rosters_clean` for club membership (0% end-of-season snapshot leakage).
    """
    # Filter PMS to played appearances only and precompute a clean per-match player impact score
    p = pms.loc[pms["played_in_match"].fillna(False).astype(bool)].copy()
    sets = pd.to_numeric(p["sets_played"], errors="coerce").fillna(1.0).clip(lower=1.0).to_numpy(dtype=np.float64)
    pts = pd.to_numeric(p["earned_points"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    att_eff = pd.to_numeric(p["attack_eff_pct"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    srv_eff = pd.to_numeric(p["serve_eff_pct"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    blk = pd.to_numeric(p["block_points"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    rec_pos = pd.to_numeric(p["reception_pos_pct"], errors="coerce").fillna(45.0).to_numpy(dtype=np.float64)
    is_lib = p["is_libero"].fillna(False).to_numpy(dtype=bool)

    # Composite per-set individual performance index (standardized roughly to [-2, +2])
    pts_per_set = pts / sets
    blk_per_set = blk / sets
    non_lib_score = (
        0.45 * ((pts_per_set - 2.6) / 1.8)
        + 0.30 * ((att_eff - 22.0) / 22.0)
        + 0.15 * ((blk_per_set - 0.45) / 0.55)
        + 0.10 * (srv_eff / 15.0)
    )
    lib_score = 0.65 * ((rec_pos - 52.0) / 18.0)
    raw_perf = np.clip(np.where(is_lib, lib_score, non_lib_score), -3.0, 3.0)
    p["perf_score"] = raw_perf
    p["sets_w"] = sets

    # Group PMS rows by match_id for fast O(1) lookup during daily walk
    pms_by_match: Dict[str, List[Tuple[str, str, float, float]]] = defaultdict(list)
    for row in p[
        ["match_id", "club_id", "player_token_key", "sets_w", "perf_score", "segment"]
    ].itertuples(index=False):
        if (row.segment, row.player_token_key) in EXCLUDED_HOMONYMS:
            continue
        pms_by_match[row.match_id].append(
            (row.club_id, row.player_token_key, float(row.sets_w), float(row.perf_score))
        )

    # State maintained strictly causally (`date < cur_date`):
    # 1. Prior-season finalized player ratings: prior_player_rating[(seg, token_key)] -> (rating, last_club_id, last_year)
    prior_player: Dict[Tuple[str, str], Tuple[float, str, int]] = {}
    # 2. Current-season accumulating player stats (flushed into prior_player when season advances!)
    cur_season_player: Dict[Tuple[str, str], _PlayerSeasonPerf] = {}
    seg_active_season: Dict[str, int] = {}

    # 3. Within-season observed lineup per (seg, club_id): token_key -> sets_played_so_far_in_season
    club_season_players: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(dict)
    club_season_games: Dict[Tuple[str, str], int] = defaultdict(int)
    club_season_pms_games: Dict[Tuple[str, str], int] = defaultdict(int)
    # 4. Prior-season club rosters (from S-1 PMS): (seg, club_id) -> set of token_keys
    prior_club_players: Dict[Tuple[str, str], Set[str]] = defaultdict(set)

    def flush_segment_season(seg: str, prev_year: int) -> None:
        """Promote completed season `prev_year` player stats into `prior_player`."""
        to_del = []
        # Rebuild prior_club_players for this segment from the completed season
        for k in list(prior_club_players.keys()):
            if k[0] == seg:
                del prior_club_players[k]

        for (s, tok), perf in cur_season_player.items():
            if s != seg:
                continue
            to_del.append((s, tok))
            if perf.sets_sum >= 3.0 and perf.last_club_id is not None:
                # Bayesian shrinkage toward 0 (prior weight = 12 sets)
                shrunk_rating = perf.score_sum / (perf.sets_sum + 12.0)
                prior_player[(seg, tok)] = (shrunk_rating, perf.last_club_id, prev_year)
                if perf.sets_sum >= 8.0:
                    prior_club_players[(seg, perf.last_club_id)].add(tok)
        for k in to_del:
            del cur_season_player[k]

        for k in list(club_season_players.keys()):
            if k[0] == seg:
                del club_season_players[k]
        for k in list(club_season_games.keys()):
            if k[0] == seg:
                del club_season_games[k]
        for k in list(club_season_pms_games.keys()):
            if k[0] == seg:
                del club_season_pms_games[k]

    def get_club_coldstart_profile(seg: str, club_id: str, cur_year: int) -> Tuple[float, float, float]:
        """
        Return (lineup_prior_rating, roster_continuity, coverage_ratio) strictly from
        players ALREADY observed playing for `club_id` in season `cur_year` before `cur_date`.
        """
        obs_players = club_season_players.get((seg, club_id))
        if not obs_players:
            return 0.0, 0.5, 0.0

        tot_sets = sum(obs_players.values())
        if tot_sets <= 0:
            return 0.0, 0.5, 0.0

        matched_sets = 0.0
        weighted_rating = 0.0
        returning_sets = 0.0
        prev_roster = prior_club_players.get((seg, club_id), set())

        for tok, s_w in obs_players.items():
            info = prior_player.get((seg, tok))
            if info is not None:
                r_val, prev_club, last_yr = info
                gap = max(1, cur_year - last_yr)
                if gap <= 2:
                    decay = 0.85 ** (gap - 1)
                    weighted_rating += s_w * (r_val * decay)
                    matched_sets += s_w
            if tok in prev_roster:
                returning_sets += s_w

        coverage = matched_sets / tot_sets
        continuity = returning_sets / tot_sets if prev_roster else 0.5
        if matched_sets > 0:
            # Shrink by coverage so partial matches don't overreact
            lineup_rating = (weighted_rating / matched_sets) * min(1.0, coverage / 0.50)
        else:
            lineup_rating = 0.0
        return float(lineup_rating), float(continuity), float(coverage)

    dates = played["date"].astype(str).tolist()
    match_ids = played["match_id"].tolist()
    segs = played["segment"].tolist()
    home_ids = played["home_club_id"].tolist()
    away_ids = played["away_club_id"].tolist()
    s_years = played["season_start_year"].tolist()

    n = len(played)
    records: List[Dict[str, float]] = [None] * n  # type: ignore

    day_start = 0
    while day_start < n:
        cur_date_str = dates[day_start]
        day_end = day_start + 1
        while day_end < n and dates[day_end] == cur_date_str:
            day_end += 1

        # Advance seasons cleanly BEFORE scoring any match on cur_date
        for i in range(day_start, day_end):
            seg = segs[i]
            yr = int(s_years[i])
            prev_yr = seg_active_season.get(seg)
            if prev_yr is None:
                seg_active_season[seg] = yr
            elif yr > prev_yr:
                flush_segment_season(seg, prev_yr)
                seg_active_season[seg] = yr

        # 1. Score ALL matches on cur_date strictly from state BEFORE cur_date
        for i in range(day_start, day_end):
            seg = segs[i]
            yr = int(s_years[i])
            h_id = home_ids[i]
            a_id = away_ids[i]

            h_r, h_cont, h_cov = get_club_coldstart_profile(seg, h_id, yr)
            a_r, a_cont, a_cov = get_club_coldstart_profile(seg, a_id, yr)
            h_g = club_season_games[(seg, h_id)]
            a_g = club_season_games[(seg, a_id)]
            h_pms_g = club_season_pms_games[(seg, h_id)]
            a_pms_g = club_season_pms_games[(seg, a_id)]

            min_cov = min(h_cov, a_cov)
            min_pms_g = min(h_pms_g, a_pms_g)
            # Cold-start gate: peaks in early season (rounds 2..6 when PMS exists),
            # decays smoothly as season games grow (once Core Elo catches up), and = 0 when no PMS!
            avg_g = 0.5 * (h_g + a_g)
            early_decay = math.exp(-avg_g / early_season_decay_games) if min_pms_g >= 1 else 0.0
            cs_gate = float(early_decay * min(1.0, min_cov / 0.40))

            records[i] = {
                "cs_home_lineup_prior": h_r,
                "cs_away_lineup_prior": a_r,
                "cs_diff_lineup_prior": h_r - a_r,
                "cs_home_continuity": h_cont,
                "cs_away_continuity": a_cont,
                "cs_diff_continuity": h_cont - a_cont,
                "cs_min_coverage": min_cov,
                "cs_gate_weight": cs_gate,
            }

        # 2. Commit today's match appearances strictly AFTER scoring
        for i in range(day_start, day_end):
            seg = segs[i]
            yr = int(s_years[i])
            mid = match_ids[i]
            h_id = home_ids[i]
            a_id = away_ids[i]
            club_season_games[(seg, h_id)] += 1
            club_season_games[(seg, a_id)] += 1

            entries = pms_by_match.get(mid)
            if entries:
                seen_clubs = set()
                for cid, tok, s_w, sc in entries:
                    seen_clubs.add(cid)
                    club_season_players[(seg, cid)][tok] = (
                        club_season_players[(seg, cid)].get(tok, 0.0) + s_w
                    )
                    perf = cur_season_player.get((seg, tok))
                    if perf is None:
                        perf = _PlayerSeasonPerf()
                        cur_season_player[(seg, tok)] = perf
                    perf.sets_sum += s_w
                    perf.score_sum += s_w * sc
                    perf.matches += 1
                    perf.last_club_id = cid
                    perf.last_season_year = yr
                for cid in seen_clubs:
                    club_season_pms_games[(seg, cid)] += 1

        day_start = day_end

    played_cs = pd.DataFrame(records, index=played.index)
    played_cs.insert(0, "match_id", played["match_id"].values)

    sched_cs: Optional[pd.DataFrame] = None
    if scheduled is not None and len(scheduled) > 0:
        s_recs = []
        for row in scheduled.itertuples(index=False):
            seg = row.segment
            yr = int(row.season_start_year)
            h_r, h_cont, h_cov = get_club_coldstart_profile(seg, row.home_club_id, yr)
            a_r, a_cont, a_cov = get_club_coldstart_profile(seg, row.away_club_id, yr)
            min_pms_g = min(
                club_season_pms_games[(seg, row.home_club_id)],
                club_season_pms_games[(seg, row.away_club_id)],
            )
            avg_g = 0.5 * (
                club_season_games[(seg, row.home_club_id)]
                + club_season_games[(seg, row.away_club_id)]
            )
            early_decay = math.exp(-avg_g / early_season_decay_games) if min_pms_g >= 1 else 0.0
            cs_gate = float(early_decay * min(1.0, min(h_cov, a_cov) / 0.40))
            s_recs.append(
                {
                    "cs_home_lineup_prior": h_r,
                    "cs_away_lineup_prior": a_r,
                    "cs_diff_lineup_prior": h_r - a_r,
                    "cs_home_continuity": h_cont,
                    "cs_away_continuity": a_cont,
                    "cs_diff_continuity": h_cont - a_cont,
                    "cs_min_coverage": min(h_cov, a_cov),
                    "cs_gate_weight": cs_gate,
                }
            )
        sched_cs = pd.DataFrame(s_recs, index=scheduled.index)
        sched_cs.insert(0, "match_id", scheduled["match_id"].values)

    return played_cs, sched_cs


_PLAYER_SHOCK_CACHE: Dict[Tuple[str, str], Dict[str, Dict[str, object]]] = {}


def _normalize_player_query(name: str) -> str:
    import unicodedata

    raw = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    tokens = [t for t in raw.lower().replace("-", " ").split() if t]
    return " ".join(tokens)


def _load_prior_season_player_shock_index(
    gender: str = "M",
    prior_season_max: str = "2025-26",
) -> Dict[str, Dict[str, object]]:
    """
    Build strictly pre-season (`season <= prior_season_max`) player usage & role index
    from `player_match_stats_clean.parquet` (`has_match_record == True`, `played_in_match == True`).
    Does NOT filter by old club_id so summer transfers resolve cleanly.
    """
    key = (gender, prior_season_max)
    if key in _PLAYER_SHOCK_CACHE:
        return _PLAYER_SHOCK_CACHE[key]

    from pathlib import Path
    from src.stage2.data_loader import DATA_CLEAN_DIR

    pms_path = Path(DATA_CLEAN_DIR) / "player_match_stats_clean.parquet"
    if not pms_path.exists():
        _PLAYER_SHOCK_CACHE[key] = {}
        return {}

    cols = [
        "match_id",
        "season",
        "country",
        "gender",
        "club_id",
        "player_name_canonical",
        "player_token_key",
        "is_libero",
        "played_in_match",
        "has_match_record",
        "sets_played",
        "earned_points",
        "attack_total",
        "reception_total",
        "block_points",
    ]
    pms = pd.read_parquet(
        pms_path,
        columns=cols,
        filters=[
            ("has_match_record", "==", True),
            ("played_in_match", "==", True),
            ("gender", "==", gender),
            ("season", "<=", prior_season_max),
        ],
    )
    if len(pms) == 0:
        _PLAYER_SHOCK_CACHE[key] = {}
        return {}

    # Compute team earned points per (match_id, club_id) to measure player usage share
    pms["earned_points"] = pd.to_numeric(pms["earned_points"], errors="coerce").fillna(0.0)
    pms["sets_played"] = pd.to_numeric(pms["sets_played"], errors="coerce").fillna(1.0).clip(lower=1.0)
    pms["attack_total"] = pd.to_numeric(pms["attack_total"], errors="coerce").fillna(0.0)
    pms["reception_total"] = pd.to_numeric(pms["reception_total"], errors="coerce").fillna(0.0)
    pms["block_points"] = pd.to_numeric(pms["block_points"], errors="coerce").fillna(0.0)
    pms["is_libero"] = pms["is_libero"].fillna(False).astype(bool)

    # Keep latest season per player (preferring prior_season_max / recent 2 seasons)
    team_pts = pms.groupby(["match_id", "club_id"], sort=False)["earned_points"].transform("sum").clip(lower=1.0)
    pms["pts_share"] = (pms["earned_points"] / team_pts).clip(0.0, 0.70)

    # Aggregate per (player_name_canonical, season), then pick each player's latest active season (>= 3 matches)
    agg = (
        pms.groupby(["player_name_canonical", "player_token_key", "season"], sort=False)
        .agg(
            matches=("match_id", "count"),
            sets_sum=("sets_played", "sum"),
            pts_share_mean=("pts_share", "mean"),
            att_per_set=("attack_total", "sum"),
            rec_per_set=("reception_total", "sum"),
            blk_per_set=("block_points", "sum"),
            lib_rate=("is_libero", "mean"),
            last_club=("club_id", "last"),
        )
        .reset_index()
    )
    agg = agg.loc[agg["matches"] >= 3].sort_values("season")
    agg["att_per_set"] = agg["att_per_set"] / agg["sets_sum"].clip(lower=1.0)
    agg["rec_per_set"] = agg["rec_per_set"] / agg["sets_sum"].clip(lower=1.0)
    agg["blk_per_set"] = agg["blk_per_set"] / agg["sets_sum"].clip(lower=1.0)

    index: Dict[str, Dict[str, object]] = {}
    for r in agg.itertuples(index=False):
        name_c = str(r.player_name_canonical)
        tok_k = str(r.player_token_key)
        seg_check = f"PL_{gender}"
        if (seg_check, name_c) in EXCLUDED_HOMONYMS or (seg_check, tok_k) in EXCLUDED_HOMONYMS:
            continue
        if r.lib_rate >= 0.5:
            role = "L"
            shock = SHOCK_PRESETS_LOGIT[gender]["libero"]
        elif r.att_per_set < 1.3 and r.rec_per_set < 0.6 and r.blk_per_set < 0.7:
            role = "S"
            # VORP starter-vs-backup setter scaling based on prior-season set volume
            if gender == "M":
                if r.sets_sum >= 85.0:
                    shock = -0.260
                elif r.sets_sum >= 45.0:
                    shock = -0.215
                else:
                    shock = -0.095
            else:
                shock = SHOCK_PRESETS_LOGIT[gender]["setter"]
        else:
            if r.rec_per_set >= 2.5:
                role = "OH"
            elif r.blk_per_set >= 0.45 and r.att_per_set < 4.5:
                role = "MB"
            else:
                role = "OP"
            sh = float(r.pts_share_mean)
            # Continuous usage-share curve grounded in empirical dev+oos_val shock audit
            if gender == "M":
                if sh < 0.14:
                    shock = -0.10
                elif sh < 0.22:
                    shock = -0.10 - ((sh - 0.14) / 0.08) * 0.16  # -0.10 .. -0.26
                elif sh < 0.28:
                    shock = -0.26 - ((sh - 0.22) / 0.06) * 0.19  # -0.26 .. -0.45
                else:
                    shock = max(-0.52, -0.45 - (sh - 0.28) * 1.2)
            else:
                if sh < 0.14:
                    shock = -0.10
                elif sh < 0.22:
                    shock = -0.10 - ((sh - 0.14) / 0.08) * 0.20  # -0.10 .. -0.30
                elif sh < 0.28:
                    shock = -0.30 - ((sh - 0.22) / 0.06) * 0.17  # -0.30 .. -0.47
                else:
                    shock = max(-0.54, -0.47 - (sh - 0.28) * 1.2)
            if role == "OH":
                shock = min(shock, -0.18)

        entry = {
            "player_name": name_c,
            "token_key": tok_k,
            "season": str(r.season),
            "role": role,
            "pts_share": round(float(r.pts_share_mean), 4),
            "matches": int(r.matches),
            "shock_logit": round(float(shock), 4),
        }
        index[name_c] = entry
        index[tok_k] = entry

    _PLAYER_SHOCK_CACHE[key] = index
    return index


class PreMatchShockAdjuster:
    """
    Applies calibrated pre-match star-absence shocks in logit space before generating
    coherent set-score (`3:0..0:3`), handicap (`±1.5`), and 3-modal Total Points outputs.
    Supports:
      - Role presets: top1, top1_dominant, top1_balanced, top2, setter, opposite, oh, starter, libero
      - Named-player lookup from prior-season PMS (`player:<Name>` or full name; ignores old club)
      - Explicit numeric logit shifts (e.g. `-0.25`)
      - Automatic double-counting guard for `top1*` + `opposite`.
    """

    def __init__(self, gender: str = "M", prior_season_max: str = "2025-26") -> None:
        self.gender = "W" if str(gender).upper() == "W" else "M"
        self.presets = SHOCK_PRESETS_LOGIT[self.gender]
        self.prior_season_max = prior_season_max
        self.last_warnings: List[str] = []
        self.last_resolved: List[Dict[str, object]] = []

    def resolve_tag(self, raw_tag: str) -> Tuple[str, float, Optional[Dict[str, object]]]:
        t = str(raw_tag).strip()
        tl = t.lower()
        if tl in self.presets:
            return tl, float(self.presets[tl]), None
        if tl.startswith("player:"):
            query = _normalize_player_query(t.split(":", 1)[1])
            return self._lookup_named_player(query, raw_tag)
        try:
            val = float(tl)
            return f"numeric:{val:.3f}", -abs(val), None
        except ValueError:
            # Try named-player lookup directly (e.g., "Wilfredo Leon")
            query = _normalize_player_query(t)
            if " " in query:
                return self._lookup_named_player(query, raw_tag)
            raise ValueError(
                f"Unknown absence tag {raw_tag!r}. Valid presets: {sorted(self.presets.keys())}, "
                "float shift, or 'player:<First Last>'."
            )

    def _lookup_named_player(self, query: str, raw_tag: str) -> Tuple[str, float, Dict[str, object]]:
        idx = _load_prior_season_player_shock_index(self.gender, self.prior_season_max)
        tok_query = " ".join(sorted(query.split()))
        hit = idx.get(query) or idx.get(tok_query)
        if hit is None:
            # Substring / token-subset fallback, deduplicated by order-invariant token_key
            q_toks = set(query.split())
            cands = [
                v for k, v in idx.items()
                if query in k or q_toks.issubset(set(str(v.get("token_key", k)).split()))
            ]
            uniq: Dict[str, Dict[str, object]] = {}
            for c in cands:
                tk = str(c.get("token_key", c["player_name"]))
                if tk not in uniq or str(c["season"]) >= str(uniq[tk]["season"]):
                    uniq[tk] = c
            if len(uniq) == 1:
                hit = next(iter(uniq.values()))
            elif len(uniq) > 1:
                raise ValueError(
                    f"Ambiguous player {raw_tag!r}: matches {sorted(v['player_name'] for v in uniq.values())[:5]}. Use full name."
                )
            else:
                raise ValueError(
                    f"Player {raw_tag!r} not found in <= {self.prior_season_max} PMS ({self.gender}). "
                    f"Use a role preset: {sorted(self.presets.keys())}."
                )
        return f"player:{hit['player_name']}", float(hit["shock_logit"]), hit

    def shock_logit_for_tags(
        self,
        absent_tags: List[str],
        allow_top1_opposite_stack: bool = False,
    ) -> float:
        """
        Compute cumulative logit penalty (<= 0) for a team's absent players.
        Multiple absences apply slight diminishing returns (0.85x for 2nd+, capped at -0.85).
        Includes automatic double-counting guard when `top1*` and `opposite` are combined.
        """
        self.last_warnings = []
        self.last_resolved = []
        if not absent_tags:
            return 0.0

        cleaned = [str(x).strip() for x in absent_tags if str(x).strip()]
        lower_set = {x.lower() for x in cleaned}
        has_top1 = any(t in lower_set for t in ("top1", "top1_dominant", "top1_balanced"))
        if has_top1 and "opposite" in lower_set and not allow_top1_opposite_stack:
            self.last_warnings.append(
                "Double-counting guard: dropped 'opposite' because 'top1*' is already present "
                "(pass allow_top1_opposite_stack=True only if two distinct players are absent)."
            )
            cleaned = [x for x in cleaned if x.lower() != "opposite"]

        penalties: List[float] = []
        for raw in cleaned:
            label, pen, meta = self.resolve_tag(raw)
            penalties.append(pen)
            self.last_resolved.append({"tag": label, "shock_logit": pen, "meta": meta})

        if not penalties:
            return 0.0
        # Sort strongest absence first; apply 0.85 diminishing multiplier for additional absences
        penalties.sort()  # most negative first
        total = penalties[0]
        for idx, pen in enumerate(penalties[1:], start=1):
            total += pen * (0.85 ** idx)
        return float(max(total, -0.85))

    def adjust_match_prob(
        self,
        p_home: float,
        home_absent: Optional[List[str]] = None,
        away_absent: Optional[List[str]] = None,
        allow_top1_opposite_stack: bool = False,
    ) -> Tuple[float, float]:
        """
        Return `(adjusted_p_home, delta_logit)` where `delta_logit = pen_home - pen_away`.
        """
        p_clip = float(np.clip(p_home, 1e-6, 1.0 - 1e-6))
        base_logit = math.log(p_clip / (1.0 - p_clip))
        pen_home = self.shock_logit_for_tags(
            home_absent or [], allow_top1_opposite_stack=allow_top1_opposite_stack
        )
        warns_h = list(self.last_warnings)
        res_h = list(self.last_resolved)
        pen_away = self.shock_logit_for_tags(
            away_absent or [], allow_top1_opposite_stack=allow_top1_opposite_stack
        )
        self.last_warnings = warns_h + list(self.last_warnings)
        self.last_resolved = res_h + list(self.last_resolved)
        delta_logit = pen_home - pen_away
        adj_logit = float(np.clip(base_logit + delta_logit, -10.0, 10.0))
        adj_p = 1.0 / (1.0 + math.exp(-adj_logit))
        return float(adj_p), float(delta_logit)
