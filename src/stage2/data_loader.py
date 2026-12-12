"""
Strict leakage-free data loader for Stage 2 modeling and walk-forward backtests.

Enforces all Stage 1 QA & domain boundary conditions:
- Played training matches: `match_format == 'bo5' AND winner IS NOT NULL` (25,073 rows)
- Scheduled live fixtures: `match_format == 'scheduled'` (110 PL_M 2026-27 rows)
- PMS rows: `has_match_record == True` (605,879 rows)
- Deterministic pre-match cup split: `is_neutral_venue` (HCA = 0) vs `is_home_cup` (HCA preserved)
- Chronological splits: `dev`, `oos_val`, `oos_holdout` (with `is_oos` matching HANDOFF_STAGE2.md 1:1)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.stage2.metrics import EXACT_SCORE_TO_IDX

PROJECT_ROOT = Path(r"C:\Users\Cinek\.gemini\antigravity\scratch\volleyball-predictor")
DATA_CLEAN_DIR = PROJECT_ROOT / "data_clean"

NEUTRAL_FINAL_RE = re.compile(
    r"(final_four|final_six|3rd.?place|3rd/4th|3rd_-_4th|1st.?2nd|\bfinal\b)",
    re.IGNORECASE,
)
COPPA_DI_LEGA_RE = re.compile(r"coppa_di_lega", re.IGNORECASE)
TIM_TROPHY_RE = re.compile(r"tim_trophy", re.IGNORECASE)
SUPERCOPPA_RE = re.compile(r"supercoppa", re.IGNORECASE)
EARLY_CUP_ROUND_RE = re.compile(r"(quarter|8th|16th)", re.IGNORECASE)
A2_LEAGUE_RE = re.compile(r"\ba2\b|a2/a3", re.IGNORECASE)

BOXSCORE_STAT_FIELDS: Tuple[str, ...] = (
    "points_total",
    "earned_points",
    "break_points",
    "points_balance",
    "serve_total",
    "serve_errors",
    "serve_aces",
    "serve_eff_pct",
    "reception_total",
    "reception_errors",
    "reception_pos_pct",
    "reception_perf_pct",
    "attack_total",
    "attack_errors",
    "attack_blocked",
    "attack_points",
    "attack_pct",
    "attack_eff_pct",
    "block_points",
    "block_touches",
)

# Verified benchmark targets from HANDOFF_STAGE2.md (Clean Core Walk-Forward OOS)
HANDOFF_BENCHMARKS: Dict[str, Dict[str, float]] = {
    "IT_M": {"n": 5982, "acc": 0.693, "log_loss": 0.5770, "brier": 0.1974, "auc": 0.7496},
    "IT_M_A1": {"n": 1749, "acc": 0.738, "log_loss": 0.5257, "brier": 0.1757, "auc": 0.8092},
    "IT_W": {"n": 4194, "acc": 0.720, "log_loss": 0.5476, "brier": 0.1849, "auc": 0.7864},
    "IT_W_A1": {"n": 1710, "acc": 0.758, "log_loss": 0.4949, "brier": 0.1633, "auc": 0.8374},
    "PL_M": {"n": 1922, "acc": 0.727, "log_loss": 0.5561, "brier": 0.1869, "auc": 0.7886},
    "PL_M_2024_25": {"n": 264, "acc": 0.746, "log_loss": 0.5221, "auc": 0.8153},
    "PL_M_2026_27": {"n": 72, "acc": 0.736, "log_loss": 0.5301, "auc": 0.8222},
    "PL_W": {"n": 611, "acc": 0.738, "log_loss": 0.5149, "brier": 0.1730, "auc": 0.8243},
}


def compute_is_neutral_venue(
    is_neutral_or_cup: bool, league: Optional[str], phase: Optional[str]
) -> bool:
    """
    Strictly pre-match deterministic split of Italian cup matches into:
      - True: neutral-venue finals / Final Four / Supercoppa (HCA = 0)
      - False: home-court cup rounds (quarterfinals, A2 semifinals, Coppa di Lega)
    Verified empirically on OOS cup n=400 (-0.0061 LL vs all-neutral, -0.0066 vs all-HCA).
    """
    if not is_neutral_or_cup:
        return False
    lg = str(league or "")
    ph = str(phase or "")
    if COPPA_DI_LEGA_RE.search(lg):
        return False
    if TIM_TROPHY_RE.search(lg):
        return True
    if SUPERCOPPA_RE.search(lg):
        return not bool(EARLY_CUP_ROUND_RE.search(ph))
    if NEUTRAL_FINAL_RE.search(ph):
        return True
    if ph.strip().lower() == "semifinal" and not A2_LEAGUE_RE.search(lg):
        return True
    return False


def _assign_split(segment: str, season: str) -> str:
    if segment == "PL_W":
        if season <= "2017-18":
            return "dev"
        if season <= "2020-21":
            return "oos_val"
        return "oos_holdout"
    if season <= "2016-17":
        return "dev"
    if season <= "2022-23":
        return "oos_val"
    return "oos_holdout"


def _flatten_boxscore_structs(df: pd.DataFrame) -> pd.DataFrame:
    """Extract `home_stats` and `away_stats` structs into flat float64 columns."""
    out = df.copy()
    for prefix, col_name in (("h_", "home_stats"), ("a_", "away_stats")):
        if col_name not in out.columns:
            continue
        series = out[col_name]
        # Convert array of dicts/None into DataFrame in one shot
        records = [x if isinstance(x, dict) else {} for x in series.tolist()]
        flat = pd.DataFrame(records, index=out.index)
        for field in BOXSCORE_STAT_FIELDS:
            if field in flat.columns:
                out[f"{prefix}{field}"] = pd.to_numeric(flat[field], errors="coerce").astype(
                    "float64"
                )
            else:
                out[f"{prefix}{field}"] = np.nan
    return out


def _enrich_match_frame(df: pd.DataFrame, is_played: bool) -> pd.DataFrame:
    out = df.copy()
    out["segment"] = out["country"].astype(str) + "_" + out["gender"].astype(str)
    out["season_start_year"] = out["season"].astype(str).str.slice(0, 4).astype("int64")
    out["is_neutral_or_cup"] = out["is_neutral_or_cup"].fillna(False).astype(bool)
    out["is_covid_empty_arena"] = out["is_covid_empty_arena"].fillna(False).astype(bool)
    out["boxscore_valid"] = out["boxscore_valid"].fillna(False).astype(bool)
    out["set_scores_valid"] = out["set_scores_valid"].fillna(False).astype(bool)
    out["has_player_stats"] = out["has_player_stats"].fillna(False).astype(bool)
    out["division_tier"] = out["division_tier"].fillna(1).astype("int64")

    out["is_neutral_venue"] = [
        compute_is_neutral_venue(c, lg, ph)
        for c, lg, ph in zip(
            out["is_neutral_or_cup"].tolist(),
            out["league"].tolist(),
            out["phase"].tolist(),
        )
    ]
    out["is_home_cup"] = out["is_neutral_or_cup"] & (~out["is_neutral_venue"])
    out["is_post_covid"] = out["season"].astype(str) >= "2021-22"

    # Pre-match Play-Off flag (strictly for error slice analysis, NOT for artificial HCA bonus)
    ph_str = out["phase"].fillna("").astype(str)
    out["is_playoff"] = ph_str.str.contains(
        r"play.?off|play.?out|scudetto|final|semifinal|quarter",
        case=False,
        regex=True,
    )

    out["split"] = [
        _assign_split(seg, sea)
        for seg, sea in zip(out["segment"].tolist(), out["season"].tolist())
    ]
    out["is_oos"] = out["split"].isin(["oos_val", "oos_holdout"])

    if is_played:
        out["y_home"] = (out["winner"] == "home").astype("float64")
        hs = pd.to_numeric(out["home_sets"], errors="coerce").astype("int64")
        as_ = pd.to_numeric(out["away_sets"], errors="coerce").astype("int64")
        out["home_sets"] = hs
        out["away_sets"] = as_
        out["total_sets"] = (hs + as_).astype("int64")
        out["y_home_m15"] = ((hs == 3) & (as_ <= 1)).astype("float64")
        out["y_away_m15"] = ((as_ == 3) & (hs <= 1)).astype("float64")
        out["y_exact_idx"] = [
            EXACT_SCORE_TO_IDX.get((int(h), int(a)), -1)
            for h, a in zip(hs.tolist(), as_.tolist())
        ]
        out["home_set_share"] = hs / np.maximum(hs + as_, 1)
        hp = pd.to_numeric(out["home_points_est"], errors="coerce").astype("float64")
        ap = pd.to_numeric(out["away_points_est"], errors="coerce").astype("float64")
        tot_p = hp + ap
        out["total_points_true"] = tot_p
        out["home_point_share"] = np.where(
            np.isfinite(tot_p) & (tot_p > 0), hp / tot_p, np.nan
        )
    else:
        out["y_home"] = np.nan
        out["total_sets"] = np.nan
        out["y_home_m15"] = np.nan
        out["y_away_m15"] = np.nan
        out["y_exact_idx"] = -1
        out["home_set_share"] = np.nan
        out["total_points_true"] = np.nan
        out["home_point_share"] = np.nan

    # Deterministic strict chronological ordering
    out = out.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)
    return out


def load_matches(
    flatten_boxscores: bool = True,
    data_dir: Path = DATA_CLEAN_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load clean played (`bo5` + `winner IS NOT NULL`) and scheduled (`PL_M 2026-27`) matches.
    """
    raw = pd.read_parquet(data_dir / "matches_clean.parquet")
    played_mask = (raw["match_format"] == "bo5") & raw["winner"].notna()
    sched_mask = raw["match_format"] == "scheduled"

    played = raw.loc[played_mask].copy()
    scheduled = raw.loc[sched_mask].copy()

    if flatten_boxscores:
        played = _flatten_boxscore_structs(played)
        scheduled = _flatten_boxscore_structs(scheduled)

    played = _enrich_match_frame(played, is_played=True)
    scheduled = _enrich_match_frame(scheduled, is_played=False)

    # Drop heavy nested raw columns from memory after flattening (keep set_scores_valid & points_source)
    drop_nested = [c for c in ("home_stats", "away_stats", "set_scores", "set_scores_raw_invalid") if c in played.columns]
    played = played.drop(columns=drop_nested)
    scheduled = scheduled.drop(columns=[c for c in drop_nested if c in scheduled.columns])
    return played, scheduled


def load_pms(data_dir: Path = DATA_CLEAN_DIR) -> pd.DataFrame:
    """
    Load valid player-match stats strictly filtered to `has_match_record == True`.
    """
    pms = pd.read_parquet(data_dir / "player_match_stats_clean.parquet")
    pms = pms.loc[pms["has_match_record"].fillna(False).astype(bool)].copy()
    pms["segment"] = pms["country"].astype(str) + "_" + pms["gender"].astype(str)
    pms["played_in_match"] = pms["played_in_match"].fillna(False).astype(bool)
    pms = pms.sort_values(["date", "match_id", "club_id", "player_name_canonical"], kind="mergesort").reset_index(drop=True)
    return pms


def load_rosters_biometrics(data_dir: Path = DATA_CLEAN_DIR) -> pd.DataFrame:
    """
    Load ONLY strictly time-invariant player biometrics/positions from `rosters_clean.parquet`.
    NEVER returns season-club roster membership to prevent `is_end_of_season_snapshot` leakage!
    """
    ros = pd.read_parquet(
        data_dir / "rosters_clean.parquet",
        columns=[
            "country",
            "gender",
            "player_name_canonical",
            "player_token_key",
            "position_canonical",
            "birth_year",
            "height_cm",
        ],
    )
    ros["segment"] = ros["country"].astype(str) + "_" + ros["gender"].astype(str)
    # Deduplicate to one time-invariant profile per (segment, player_token_key)
    agg = (
        ros.groupby(["segment", "player_token_key"], as_index=False)
        .agg(
            position_canonical=("position_canonical", lambda s: s.mode().iloc[0] if len(s.mode()) else "U"),
            birth_year=("birth_year", "median"),
            height_cm=("height_cm", "median"),
        )
    )
    return agg


def build_team_match_long(played: pd.DataFrame) -> pd.DataFrame:
    """
    Convert match-level played DataFrame into a long team-match DataFrame (2 rows per match)
    suitable for `CausalBoxscoreStandardizer.transform_dataframe(...)`.
    """
    common_cols = [
        "match_id",
        "date",
        "season",
        "country",
        "gender",
        "segment",
        "division_tier",
        "boxscore_valid",
        "points_source",
        "total_sets",
    ]
    home_rows = played[common_cols].copy()
    home_rows["club_id"] = played["home_club_id"]
    home_rows["opp_club_id"] = played["away_club_id"]
    home_rows["is_home"] = True
    home_rows["won"] = played["y_home"]
    home_rows["sets_for"] = played["home_sets"]
    home_rows["sets_against"] = played["away_sets"]
    home_rows["points_est"] = pd.to_numeric(played["home_points_est"], errors="coerce")
    home_rows["opp_points_est"] = pd.to_numeric(played["away_points_est"], errors="coerce")
    for f in BOXSCORE_STAT_FIELDS:
        home_rows[f] = played[f"h_{f}"]
        home_rows[f"opp_{f}"] = played[f"a_{f}"]

    away_rows = played[common_cols].copy()
    away_rows["club_id"] = played["away_club_id"]
    away_rows["opp_club_id"] = played["home_club_id"]
    away_rows["is_home"] = False
    away_rows["won"] = 1.0 - played["y_home"]
    away_rows["sets_for"] = played["away_sets"]
    away_rows["sets_against"] = played["home_sets"]
    away_rows["points_est"] = pd.to_numeric(played["away_points_est"], errors="coerce")
    away_rows["opp_points_est"] = pd.to_numeric(played["home_points_est"], errors="coerce")
    for f in BOXSCORE_STAT_FIELDS:
        away_rows[f] = played[f"a_{f}"]
        away_rows[f"opp_{f}"] = played[f"h_{f}"]

    long_df = pd.concat([home_rows, away_rows], ignore_index=True)

    # Derived per-set & rate boxscore indicators (strictly within-match, later aggregated causally)
    ts = np.maximum(long_df["total_sets"].astype("float64"), 1.0)
    st = np.maximum(long_df["serve_total"].astype("float64"), 1.0)
    rt = np.maximum(long_df["reception_total"].astype("float64"), 1.0)
    at = np.maximum(long_df["attack_total"].astype("float64"), 1.0)
    opp_st = np.maximum(long_df["opp_serve_total"].astype("float64"), 1.0)

    long_df["aces_per_serve"] = np.where(long_df["serve_total"] > 0, long_df["serve_aces"] / st, np.nan)
    long_df["serve_err_per_serve"] = np.where(long_df["serve_total"] > 0, long_df["serve_errors"] / st, np.nan)
    long_df["blocks_per_set"] = long_df["block_points"] / ts
    long_df["rec_err_rate"] = np.where(long_df["reception_total"] > 0, long_df["reception_errors"] / rt, np.nan)
    long_df["earned_pts_per_set"] = long_df["earned_points"] / ts
    long_df["attacks_per_set"] = long_df["attack_total"] / ts
    # Side-out proxy: points won when opponent serves = points_est - break_points (or reception efficiency proxy)
    # Break-point rate: break_points / serve_total when break_points is available, else fallback from earned/serve
    bp_valid = long_df["break_points"].notna() & (long_df["serve_total"] > 0)
    long_df["break_point_rate"] = np.where(bp_valid, long_df["break_points"] / st, np.nan)
    # Opponent break-point rate -> team side-out rate = 1 - opp_break_point_rate
    opp_bp_valid = long_df["opp_break_points"].notna() & (long_df["opp_serve_total"] > 0)
    long_df["sideout_rate"] = np.where(
        opp_bp_valid, 1.0 - (long_df["opp_break_points"] / opp_st), np.nan
    )
    # Unforced error differential (opponent errors given to us minus our errors given to opponent)
    our_unforced = np.maximum(0.0, long_df["opp_points_est"] - long_df["opp_earned_points"])
    opp_unforced = np.maximum(0.0, long_df["points_est"] - long_df["earned_points"])
    long_df["unforced_err_diff_per_set"] = (opp_unforced - our_unforced) / ts

    long_df = long_df.sort_values(["date", "match_id", "is_home"], kind="mergesort").reset_index(drop=True)
    return long_df
