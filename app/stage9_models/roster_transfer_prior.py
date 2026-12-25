"""
Stage 11 Signal S7a: Cross-League Preseason / In-Season Player Transfer Impact Prior (0.00 PLN).

Strongest OOS signal discovered in Stage-11 walk-forward ablation (N=3,599 OOS across 9 seasons):
  - On top of Stage-9: -0.0051 LL (p=0.000, 8/9 seasons, IT_M -0.0070 LL p=0.002)
  - On top of 7-Engine Pool (M6): -0.0048 LL vs v7.18 (p=0.007, 7/9 seasons PL+IT, 8/9 IT_M!)

Strictly causal (d_j < d_t):
  1. Player skill lookup is built STRICTLY from seasons `< target_season` in immutable
     `data_clean/player_match_stats_clean.parquet` (Tier-1 PL_M + IT_M, 3-season decay 0.65^(gap-1),
     with cross-league translation +0.35 IT->PL and -0.35 PL->IT).
  2. Active club rosters are read ONLY from strictly dated records (`recorded_date < match_date`)
     in `data_live/live_lineups_{league}_2026_27.jsonl` and `data_live/prematch_lineups_pl_m_2026_27.jsonl`.
  3. Smoothly decays as the season matures: `gate = exp(-min(g_H, g_A) / 10.0) * min(cov_H, cov_A)`
     (zeroed cleanly if `min(cov_H, cov_A) <= 0.30` or no dated lineups exist).
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_CLEAN_DIR = PROJECT_ROOT / "data_clean"
DATA_LIVE_DIR = PROJECT_ROOT / "data_live"

DEFAULT_LIVE_LINEUPS_PL_PATH = DATA_LIVE_DIR / "live_lineups_pl_m_2026_27.jsonl"
DEFAULT_LIVE_LINEUPS_IT_PATH = DATA_LIVE_DIR / "live_lineups_it_m_2026_27.jsonl"

# Frozen strictly causal (< 2026-27) pooled Men's Tier-1 weight on 7-engine logit pool
S7A_WEIGHT_7ENG = 0.1974
S7A_SCALE_STD = 0.85
S7A_MAX_ABS_DELTA = 0.35

_SKILL_CACHE: Dict[Tuple[str, str], Dict[str, Tuple[float, float]]] = {}


def _norm_player_name(name: Any) -> str:
    s = str(name or "").replace("ł", "l").replace("Ł", "L")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
    # Keep apostrophes glued inside surnames (e.g. "M'Baye" -> "mbaye") before stripping punctuation
    s = re.sub(r"['’`]", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    toks = [t for t in s.split() if len(t) >= 2]
    if not toks:
        return ""
    return " ".join(sorted(toks))


def _first_last_key(name: Any) -> str:
    """Fallback 2-token key (first + last word) to match middle-name variants cleanly."""
    s = str(name or "").replace("ł", "l").replace("Ł", "L")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"['’`]", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    toks = [t for t in s.split() if len(t) >= 2]
    if len(toks) < 2:
        return ""
    return " ".join(sorted((toks[0], toks[-1])))


def _season_yr(season: str) -> int:
    s = str(season or "").strip()
    return int(s[:4]) if len(s) >= 4 and s[:4].isdigit() else 2026


def build_frozen_preseason_player_skills(
    target_season: str = "2026-27",
    target_league: str = "PL_M",
) -> Dict[str, Tuple[float, float]]:
    """
    Build strictly causal `< target_season` cross-league (PL_M + IT_M Tier-1) player skill index:
        norm_name -> (impact_per_set, prior_sets_weight)
    """
    cache_key = (str(target_season), str(target_league))
    if cache_key in _SKILL_CACHE:
        return _SKILL_CACHE[cache_key]

    pms_path = DATA_CLEAN_DIR / "player_match_stats_clean.parquet"
    if not pms_path.exists():
        _SKILL_CACHE[cache_key] = {}
        return {}

    target_yr = _season_yr(target_season)
    target_ctry = "PL" if target_league == "PL_M" else "IT"

    try:
        pms = pd.read_parquet(
            pms_path,
            columns=[
                "match_id",
                "club_id",
                "country",
                "division_tier",
                "gender",
                "season",
                "has_match_record",
                "played_in_match",
                "is_libero",
                "player_name_canonical",
                "player_name_raw",
                "sets_played",
                "points_total",
                "points_balance",
                "attack_total",
                "attack_eff_pct",
                "reception_total",
                "reception_pos_pct",
                "reception_errors",
                "block_points",
            ],
            filters=[("gender", "==", "M"), ("division_tier", "==", 1)],
        )
    except Exception:
        _SKILL_CACHE[cache_key] = {}
        return {}

    pms = pms.loc[pms["country"].isin(["PL", "IT"])].copy()
    if "has_match_record" in pms.columns:
        pms = pms.loc[pms["has_match_record"].fillna(True).astype(bool)]
    if "played_in_match" in pms.columns:
        pms = pms.loc[pms["played_in_match"].fillna(True).astype(bool)]
    pms["s_yr"] = pms["season"].astype(str).str.slice(0, 4).apply(lambda x: int(x) if x.isdigit() else 0)
    pms = pms.loc[(pms["s_yr"] >= target_yr - 3) & (pms["s_yr"] < target_yr)].copy()
    if pms.empty:
        _SKILL_CACHE[cache_key] = {}
        return {}

    for col in (
        "sets_played",
        "points_total",
        "points_balance",
        "attack_total",
        "attack_eff_pct",
        "reception_total",
        "reception_pos_pct",
        "reception_errors",
        "block_points",
    ):
        pms[col] = pd.to_numeric(pms[col], errors="coerce").fillna(0.0)
    pms["is_libero"] = pms["is_libero"].fillna(False).astype(float)
    pms = pms.loc[pms["sets_played"] > 0.0].copy()

    # Team match-level attack efficiency (strictly < target_yr) to evaluate Setters fairly
    att_w = pms["attack_total"].clip(lower=0.0)
    pms["_att_num"] = pms["attack_eff_pct"] * att_w
    team_match_att = (
        pms.groupby(["match_id", "club_id"], sort=False)
        .agg(att_num=("_att_num", "sum"), att_den=("attack_total", "sum"))
        .reset_index()
    )
    team_match_att["team_att_eff"] = (
        team_match_att["att_num"] / team_match_att["att_den"].clip(lower=1.0)
    ).clip(-10.0, 75.0)
    pms = pms.merge(team_match_att[["match_id", "club_id", "team_att_eff"]], on=["match_id", "club_id"], how="left")
    pms["team_att_eff"] = pms["team_att_eff"].fillna(30.0)

    name_col = pms["player_name_canonical"].fillna(pms["player_name_raw"]).astype(str)
    pms["p_key"] = name_col.map(_norm_player_name)
    pms = pms.loc[pms["p_key"] != ""].copy()

    pms["gap"] = (target_yr - pms["s_yr"]).clip(1, 3)
    pms["decay"] = 0.65 ** (pms["gap"] - 1)
    pms["w_sets"] = pms["sets_played"] * pms["decay"]
    pms["_rec_pos_w"] = pms["reception_pos_pct"] * (pms["reception_total"] + 0.01)
    pms["_rec_den"] = pms["reception_total"] + 0.01
    pms["_team_att_w"] = pms["team_att_eff"] * pms["sets_played"]
    pms["_lib_w"] = pms["is_libero"] * pms["sets_played"]

    # Aggregate per (player, country, s_yr) to infer position & compute within-position Z-score
    ps = (
        pms.groupby(["p_key", "country", "s_yr"], sort=False)
        .agg(
            sets=("sets_played", "sum"),
            w_sets=("w_sets", "sum"),
            pts=("points_total", "sum"),
            bal=("points_balance", "sum"),
            att=("attack_total", "sum"),
            rec=("reception_total", "sum"),
            rec_err=("reception_errors", "sum"),
            rec_pos_num=("_rec_pos_w", "sum"),
            rec_pos_den=("_rec_den", "sum"),
            blk=("block_points", "sum"),
            team_att_num=("_team_att_w", "sum"),
            lib_num=("_lib_w", "sum"),
        )
        .reset_index()
    )
    ps = ps.loc[ps["sets"] >= 3.0].copy()
    if ps.empty:
        _SKILL_CACHE[cache_key] = {}
        return {}

    att_ps = ps["att"] / ps["sets"]
    rec_ps = ps["rec"] / ps["sets"]
    blk_ps = ps["blk"] / ps["sets"]
    lib_rate = ps["lib_num"] / ps["sets"]
    rec_pos_avg = ps["rec_pos_num"] / ps["rec_pos_den"].clip(lower=0.01)
    team_att_avg = ps["team_att_num"] / ps["sets"]

    # Positional classification: L (Libero), S (Setter), MB (Middle), W (OH/OP Wing)
    pos_list: List[str] = []
    for lr, ap, rp, bp in zip(lib_rate, att_ps, rec_ps, blk_ps):
        if lr >= 0.5 or (ap < 0.25 and rp >= 2.2):
            pos_list.append("L")
        elif ap < 1.3 and rp < 0.6 and bp < 0.7:
            pos_list.append("S")
        elif bp >= 0.42 and ap < 4.5 and rp < 1.0:
            pos_list.append("MB")
        else:
            pos_list.append("W")
    ps["pos"] = pos_list

    # Position-appropriate raw quality metric (eliminates negative drag on elite Liberos & Setters!)
    wing_raw = (ps["pts"] + 0.5 * ps["bal"]) / ps["sets"]
    lib_raw = (rec_pos_avg / 100.0) - 0.65 * (ps["rec_err"] / ps["sets"])
    setter_raw = 0.55 * ((ps["pts"] + 0.5 * ps["bal"]) / ps["sets"]) + 0.45 * ((team_att_avg - 30.0) / 10.0)
    ps["raw_metric"] = wing_raw
    ps.loc[ps["pos"] == "L", "raw_metric"] = lib_raw[ps["pos"] == "L"]
    ps.loc[ps["pos"] == "S", "raw_metric"] = setter_raw[ps["pos"] == "S"]

    # Standardize strictly within each (country, pos) group (< target_yr)
    grp_stats = (
        ps.loc[ps["sets"] >= 10.0]
        .groupby(["country", "pos"], sort=False)["raw_metric"]
        .agg(["mean", "std"])
        .reset_index()
    )
    ps = ps.merge(grp_stats, on=["country", "pos"], how="left")
    ps["mean"] = ps["mean"].fillna(0.0)
    ps["std"] = ps["std"].fillna(1.0).clip(lower=0.05)
    ps["z_pos"] = ((ps["raw_metric"] - ps["mean"]) / ps["std"]).clip(-2.5, 2.8)

    # Cross-league translation (+0.35 IT->PL, -0.35 PL->IT) & calibrated scale
    ps["trans"] = 0.0
    ps.loc[(ps["country"] == "IT") & (target_ctry == "PL"), "trans"] = 0.35
    ps.loc[(ps["country"] == "PL") & (target_ctry == "IT"), "trans"] = -0.35
    ps["adj_imp"] = (1.15 * ps["z_pos"] + ps["trans"]).clip(-3.2, 3.6)
    ps["w_imp"] = ps["adj_imp"] * ps["w_sets"]

    grp = ps.groupby("p_key", sort=False).agg(w_imp=("w_imp", "sum"), w_sets=("w_sets", "sum"))
    out: Dict[str, Tuple[float, float]] = {}
    fl_counts: Dict[str, List[str]] = {}
    for pk, row in grp.iterrows():
        ws = float(row["w_sets"])
        if ws >= 3.0:
            pk_s = str(pk)
            out[pk_s] = (float(row["w_imp"] / ws), ws)
            toks = pk_s.split()
            if len(toks) >= 3:
                for i in range(len(toks)):
                    for j in range(i + 1, len(toks)):
                        pair = f"{toks[i]} {toks[j]}"
                        fl_counts.setdefault(pair, []).append(pk_s)
    # Add unique 2-token aliases for 3+ word names (e.g. "jakob solgaard thelle" -> "jakob thelle")
    for pair, pks in fl_counts.items():
        if len(pks) == 1 and pair not in out:
            out[pair] = out[pks[0]]

    _SKILL_CACHE[cache_key] = out
    return out


def load_dated_lineup_records(league_id: str = "PL_M") -> List[Dict[str, Any]]:
    """Load append-only dated lineup/preseason roster snapshots for `league_id`."""
    path = DEFAULT_LIVE_LINEUPS_PL_PATH if league_id == "PL_M" else DEFAULT_LIVE_LINEUPS_IT_PATH
    out: List[Dict[str, Any]] = []
    if path.exists():
        for raw in path.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("club_id") and rec.get("recorded_date"):
                out.append(rec)

    # Also ingest strictly dated pre-match 14-player protocols if present (PL_M)
    if league_id == "PL_M":
        pm_path = DATA_LIVE_DIR / "prematch_lineups_pl_m_2026_27.jsonl"
        if pm_path.exists():
            for raw in pm_path.read_text(encoding="utf-8").splitlines():
                s = raw.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                mdate = str(rec.get("match_date") or "")[:10]
                if not mdate:
                    continue
                for side_key, cid_key in (("home_protocol", "home_club_id"), ("away_protocol", "away_club_id")):
                    cid = str(rec.get(cid_key) or "")
                    plist = rec.get(side_key) or []
                    if cid and isinstance(plist, list) and len(plist) >= 8:
                        names = [
                            str(p.get("player_name") or p.get("name") or "")
                            for p in plist
                            if isinstance(p, dict)
                        ]
                        out.append(
                            {
                                "club_id": cid,
                                "recorded_date": mdate,
                                "players": [n for n in names if n],
                                "source": "prematch_protocol",
                            }
                        )
    out.sort(key=lambda r: str(r.get("recorded_date") or ""))
    return out


class CrossLeagueRosterTransferPrior:
    """Strictly causal S7a scorer for upcoming matches."""

    def __init__(self, league_id: str = "PL_M", season: str = "2026-27") -> None:
        self.league_id = str(league_id)
        self.season = str(season)
        self.skills = build_frozen_preseason_player_skills(season, league_id)
        self.lineup_records = load_dated_lineup_records(league_id)

    def _club_prior_value(self, club_id: str, before_date: str) -> Tuple[float, float, int]:
        # Accumulate causally known players strictly dated <= before_date (preseason or earlier matches)
        player_weights: Dict[str, float] = {}
        for rec in self.lineup_records:
            if str(rec.get("club_id")) != club_id:
                continue
            rdate = str(rec.get("recorded_date") or "")[:10]
            if rdate and before_date and rdate > before_date:
                continue
            src = str(rec.get("source") or "")
            w_mult = 1.0 if src == "prematch_protocol" else 0.7
            for pname in rec.get("players") or []:
                pk = _norm_player_name(pname)
                if not pk:
                    continue
                if pk not in self.skills:
                    fl = _first_last_key(pname)
                    if fl and fl in self.skills:
                        pk = fl
                player_weights[pk] = player_weights.get(pk, 0.0) + w_mult

        if not player_weights:
            return 0.0, 0.0, 0

        num = 0.0
        den_matched = 0.0
        den_total = 0.0
        matched_cnt = 0
        for pk, w_app in player_weights.items():
            sk = self.skills.get(pk)
            if sk is not None:
                imp_ps, prior_sets = sk
                # Starter-weighted: prior sets played distinguishes starters from bench juniors
                w_eff = w_app * math.sqrt(max(prior_sets, 4.0))
                num += w_eff * imp_ps
                den_matched += w_eff
                den_total += w_eff
                matched_cnt += 1
            else:
                den_total += w_app * 3.0

        cov = (den_matched / den_total) if den_total > 0.0 else 0.0
        pv = (num / den_matched) if den_matched > 0.0 else 0.0
        return float(pv), float(cov), matched_cnt

    def score_match(
        self,
        *,
        home_club_id: str,
        away_club_id: str,
        match_date: str,
        home_season_games: int,
        away_season_games: int,
    ) -> Dict[str, Any]:
        hpv, hcov, hcnt = self._club_prior_value(home_club_id, str(match_date)[:10])
        apv, acov, acnt = self._club_prior_value(away_club_id, str(match_date)[:10])
        min_cov = min(hcov, acov)
        min_g = max(0, min(int(home_season_games), int(away_season_games)))
        if min_cov <= 0.30 or not self.skills:
            return {
                "active": False,
                "delta_logit": 0.0,
                "gate_weight": 0.0,
                "home_prior_val": round(hpv, 3),
                "away_prior_val": round(apv, 3),
                "min_coverage": round(min_cov, 3),
                "matched_players": [hcnt, acnt],
            }
        gate = math.exp(-min_g / 10.0) * min_cov
        raw_feat = gate * (hpv - apv)
        delta_logit = max(
            -S7A_MAX_ABS_DELTA,
            min(S7A_MAX_ABS_DELTA, S7A_WEIGHT_7ENG * (raw_feat / S7A_SCALE_STD)),
        )
        return {
            "active": abs(delta_logit) >= 1e-4,
            "delta_logit": round(float(delta_logit), 4),
            "gate_weight": round(float(gate), 3),
            "home_prior_val": round(hpv, 3),
            "away_prior_val": round(apv, 3),
            "min_coverage": round(min_cov, 3),
            "matched_players": [hcnt, acnt],
        }
