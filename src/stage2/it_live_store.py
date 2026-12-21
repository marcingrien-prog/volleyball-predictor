"""
Immutable Live Results Overlay Store & Bo5 Volleyball Validator for IT_M (SuperLega) 2026-27.

NEVER mutates `data_clean/matches_clean.parquet`.
Loads ALL historical IT_M tiers (T1 SuperLega, T2 Serie A2, T3 Serie A3) from immutable
`matches_clean.parquet` so promoted A2 clubs carry accurate historical Glicko-2 ratings,
and overlays 2026-27 live results / upcoming fixtures from append-only JSONL:
`data_live/live_results_it_m_2026_27.jsonl`.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.stage2.data_loader import (
    DATA_CLEAN_DIR,
    PROJECT_ROOT,
    _enrich_match_frame,
)
from src.stage2.live_store import (
    DATA_LIVE_DIR,
    _norm_ascii,
    file_sha256,
    parse_and_validate_bo5_sets,
    read_live_records,
)
from src.stage2.metrics import EXACT_SCORE_TO_IDX

DEFAULT_IT_LIVE_RESULTS_PATH = DATA_LIVE_DIR / "live_results_it_m_2026_27.jsonl"

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Canonical 12 active SuperLega 2026-27 clubs (fallback registry when JSONL is empty)
IT_M_2026_27_DEFAULT_CLUBS: Dict[str, str] = {
    "it_m_sir_safety_perugia": "Sir Susa Vim Perugia",
    "it_m_itas_trentino": "Itas Trentino",
    "it_m_cucine_lube_civitanova": "Cucine Lube Civitanova",
    "it_m_gas_sales_bluenergy_piacenza": "Gas Sales Bluenergy Piacenza",
    "it_m_powervolley_milano": "Allianz Milano",
    "it_m_verona_volley": "Rana Verona",
    "it_m_modena_volley": "Valsa Group Modena",
    "it_m_vero_volley_monza": "Mint Vero Volley Monza",
    "it_m_pallavolo_padova": "Sonepar Padova",
    "it_m_top_volley_latina_cisterna_volley": "Cisterna Volley",
    "it_m_cuneo_volley": "MA Acqua S.Bernardo Cuneo",
    "it_m_tinet_prata_di_pordenone": "Tinet Prata di Pordenone",
}

# Friendly Italian aliases -> canonical IT_M club_ids
IT_M_2026_27_ALIASES: Dict[str, str] = {
    "perugia": "it_m_sir_safety_perugia",
    "sir": "it_m_sir_safety_perugia",
    "sir safety": "it_m_sir_safety_perugia",
    "trento": "it_m_itas_trentino",
    "trentino": "it_m_itas_trentino",
    "itas": "it_m_itas_trentino",
    "civitanova": "it_m_cucine_lube_civitanova",
    "lube": "it_m_cucine_lube_civitanova",
    "piacenza": "it_m_gas_sales_bluenergy_piacenza",
    "gas sales": "it_m_gas_sales_bluenergy_piacenza",
    "milano": "it_m_powervolley_milano",
    "allianz": "it_m_powervolley_milano",
    "powervolley": "it_m_powervolley_milano",
    "verona": "it_m_verona_volley",
    "rana": "it_m_verona_volley",
    "modena": "it_m_modena_volley",
    "valsa": "it_m_modena_volley",
    "monza": "it_m_vero_volley_monza",
    "vero volley": "it_m_vero_volley_monza",
    "padova": "it_m_pallavolo_padova",
    "sonepar": "it_m_pallavolo_padova",
    "cisterna": "it_m_top_volley_latina_cisterna_volley",
    "latina": "it_m_top_volley_latina_cisterna_volley",
    "cuneo": "it_m_cuneo_volley",
    "prata": "it_m_tinet_prata_di_pordenone",
    "pordenone": "it_m_tinet_prata_di_pordenone",
    "tinet": "it_m_tinet_prata_di_pordenone",
    "prata di pordenone": "it_m_tinet_prata_di_pordenone",
    "grottazzolina": "it_m_m_g_grottazzolina",
    "yuasa": "it_m_m_g_grottazzolina",
    "taranto": "it_m_prisma_taranto_volley",
    "prisma": "it_m_prisma_taranto_volley",
    "ravenna": "it_m_porto_robur_costa_ravenna",
    "brescia": "it_m_atlantide_pallavolo_brescia",
    "siena": "it_m_emma_villas_siena",
}


def load_it_m_base_frames() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """
    Fast PyArrow pushdown load of ALL IT_M matches (T1/T2/T3) from immutable `matches_clean.parquet`.
    Keeping T2/T3 ensures promoted Serie A2 clubs carry accurate historical ratings into SuperLega.
    Returns `(played_itm, scheduled_itm, club_id_to_name_map)`.
    """
    pq_path = DATA_CLEAN_DIR / "matches_clean.parquet"
    cols = [
        "match_id",
        "country",
        "gender",
        "season",
        "league",
        "division_tier",
        "phase",
        "round",
        "date",
        "time",
        "home_club_id",
        "home_club_name",
        "home_team_raw",
        "away_club_id",
        "away_club_name",
        "away_team_raw",
        "is_neutral_or_cup",
        "is_covid_empty_arena",
        "home_sets",
        "away_sets",
        "winner",
        "match_format",
        "set_scores_valid",
        "home_points_est",
        "away_points_est",
        "points_source",
        "boxscore_valid",
        "has_player_stats",
    ]
    raw = pd.read_parquet(
        pq_path,
        columns=cols,
        filters=[("country", "==", "IT"), ("gender", "==", "M")],
    )
    played_raw = raw.loc[
        (raw["match_format"] == "bo5") & raw["winner"].notna()
    ].copy()
    sched_raw = raw.loc[raw["match_format"] == "scheduled"].copy()

    played = _enrich_match_frame(played_raw, is_played=True)
    sched = _enrich_match_frame(sched_raw, is_played=False)
    for frame in (played, sched):
        frame["home_team"] = frame["home_team_raw"].fillna(frame["home_club_name"]).astype(str)
        frame["away_team"] = frame["away_team_raw"].fillna(frame["away_club_name"]).astype(str)

    played = played.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)
    sched = sched.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)

    # Active 2026-27 registry: start from canonical 12-club default, override with any 2026-27 data
    club_map: Dict[str, str] = dict(IT_M_2026_27_DEFAULT_CLUBS)
    s26 = pd.concat(
        [
            played.loc[
                played["season"] == "2026-27",
                ["home_club_id", "home_team", "away_club_id", "away_team"],
            ],
            sched.loc[
                sched["season"] == "2026-27",
                ["home_club_id", "home_team", "away_club_id", "away_team"],
            ],
        ],
        ignore_index=True,
    )
    for r in s26.itertuples(index=False):
        club_map[str(r.home_club_id)] = str(r.home_team)
        club_map[str(r.away_club_id)] = str(r.away_team)

    return played, sched, club_map


def resolve_it_m_club(query: str, club_map: Optional[Dict[str, str]] = None) -> str:
    """Resolve club_id, alias, or unambiguous team name substring to canonical IT_M club_id."""
    cmap = club_map if club_map is not None else IT_M_2026_27_DEFAULT_CLUBS
    q_raw = str(query).strip()
    if q_raw in cmap:
        return q_raw
    qn = _norm_ascii(q_raw)
    if qn in IT_M_2026_27_ALIASES:
        return IT_M_2026_27_ALIASES[qn]
    matches = [
        cid for cid, cname in cmap.items()
        if qn in _norm_ascii(cid) or qn in _norm_ascii(cname)
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous IT_M team {query!r}: matches {matches}. Be more specific.")
    raise ValueError(f"Unknown IT_M team {query!r}. Valid club_ids: {sorted(cmap.keys())}")


def validate_it_live_record(
    rec: Dict[str, Any],
    club_map: Dict[str, str],
) -> Dict[str, Any]:
    """Validate a single IT_M live overlay record before writing or merging."""
    mid = str(rec.get("match_id", "")).strip()
    if not mid:
        raise ValueError("match_id is required.")
    status = str(rec.get("status", "played")).strip().lower()
    if status not in ("played", "walkover", "rescheduled", "scheduled"):
        raise ValueError(
            f"Invalid status {status!r}. Expected 'played', 'walkover', 'rescheduled', or 'scheduled'."
        )

    out = dict(rec)
    out["match_id"] = mid
    out["status"] = status
    out.setdefault("recorded_at_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

    if "date" in out and out["date"]:
        if not _DATE_RE.match(str(out["date"])):
            raise ValueError(f"Invalid date format {out['date']!r}; expected YYYY-MM-DD.")
    if "rescheduled_date" in out and out["rescheduled_date"]:
        if not _DATE_RE.match(str(out["rescheduled_date"])):
            raise ValueError(f"Invalid rescheduled_date {out['rescheduled_date']!r}; expected YYYY-MM-DD.")

    if status in ("played", "scheduled"):
        if not out.get("home_club_id") or not out.get("away_club_id"):
            raise ValueError(f"Record {mid!r} with status={status!r} requires home_club_id and away_club_id.")
        h_cid = str(out["home_club_id"]).strip()
        a_cid = str(out["away_club_id"]).strip()
        if h_cid == a_cid:
            raise ValueError(f"Same home and away club_id: {h_cid}")
        if not out.get("date"):
            raise ValueError(f"Record {mid!r} with status={status!r} requires date (YYYY-MM-DD).")
        out["home_club_id"] = h_cid
        out["away_club_id"] = a_cid

    if status == "played":
        parsed = parse_and_validate_bo5_sets(
            int(out["home_sets"]),
            int(out["away_sets"]),
            out.get("set_scores"),
        )
        out["home_sets"] = parsed["home_sets"]
        out["away_sets"] = parsed["away_sets"]
        out["winner"] = parsed["winner"]

    return out


def append_it_live_result(
    record: Dict[str, Any],
    live_path: Path = DEFAULT_IT_LIVE_RESULTS_PATH,
) -> Dict[str, Any]:
    """Validate and append a live IT_M match result/fixture/reschedule/walkover to JSONL."""
    _, _, club_map = load_it_m_base_frames()
    validated = validate_it_live_record(record, club_map)
    live_path.parent.mkdir(parents=True, exist_ok=True)
    with open(live_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(validated, ensure_ascii=False) + "\n")
    return validated


def load_it_m_with_live_overlay(
    live_path: Path = DEFAULT_IT_LIVE_RESULTS_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Load IT_M played (all tiers T1/T2/T3) & scheduled frames with immutable live JSONL overlay.
    - `status == 'played'` rows are validated and appended to `played_df` with:
        division_tier=1, country='IT', gender='M', segment='IT_M', season='2026-27',
        is_oos=True, set_scores_valid, home_point_share, total_points_true.
    - `status == 'scheduled'` rows are placed into `scheduled_df`.
    - `status == 'walkover'` rows are removed from `scheduled_df` and excluded from `played_df`.
    - `status == 'rescheduled'` updates fixture `date` and/or `time` in `scheduled_df`.
    - Handles empty or missing JSONL gracefully.
    """
    played, sched, club_map = load_it_m_base_frames()

    # Build full historical club_id -> display name fallback for any non-default club
    hist_names: Dict[str, str] = {}
    if len(played) > 0:
        for r in played[["home_club_id", "home_team", "away_club_id", "away_team"]].itertuples(index=False):
            hist_names[str(r.home_club_id)] = str(r.home_team)
            hist_names[str(r.away_club_id)] = str(r.away_team)
    hist_names.update(club_map)

    records = read_live_records(live_path)
    if not records:
        return played, sched, {
            "live_records_applied": 0,
            "played_added": 0,
            "scheduled_added": 0,
            "walkovers_excluded": 0,
            "rescheduled": 0,
            "time_updated": 0,
            "live_file_sha256": file_sha256(live_path),
            "club_map": club_map,
        }

    sched_ids = set(sched["match_id"].astype(str).tolist()) if len(sched) > 0 else set()
    sched_idx = sched.set_index("match_id", drop=False) if len(sched) > 0 else pd.DataFrame()

    new_played_rows: List[Dict[str, Any]] = []
    new_sched_rows: List[Dict[str, Any]] = []
    drop_from_sched: set[str] = set()
    reschedule_map: Dict[str, str] = {}
    time_update_map: Dict[str, str] = {}
    n_walkover = 0

    for raw_rec in records:
        rec = validate_it_live_record(raw_rec, club_map)
        mid = rec["match_id"]
        status = rec["status"]

        if status == "rescheduled":
            new_dt = rec.get("rescheduled_date") or rec.get("date")
            new_tm = rec.get("time")
            if new_dt:
                reschedule_map[mid] = str(new_dt)
            if new_tm:
                time_update_map[mid] = str(new_tm).strip()
            continue

        if status == "walkover":
            drop_from_sched.add(mid)
            n_walkover += 1
            continue

        season_val = str(rec.get("season", "2026-27"))
        season_yr = int(season_val[:4])
        div_tier = int(rec.get("division_tier", 1))
        league_val = str(rec.get("league", "SuperLega"))
        phase_val = str(rec.get("phase", "Regular Season"))
        round_val = rec.get("round")
        is_neu = bool(rec.get("is_neutral_venue", False))
        is_po = bool(
            rec.get(
                "is_playoff",
                bool(re.search(r"play.?off|play.?out|scudetto|final|semifinal|quarter", phase_val, re.I)),
            )
        )

        if status == "scheduled":
            h_cid = str(rec["home_club_id"])
            a_cid = str(rec["away_club_id"])
            h_name = str(rec.get("home_team") or club_map.get(h_cid) or hist_names.get(h_cid) or h_cid)
            a_name = str(rec.get("away_team") or club_map.get(a_cid) or hist_names.get(a_cid) or a_cid)
            if season_val == "2026-27" and div_tier == 1:
                club_map[h_cid] = h_name
                club_map[a_cid] = a_name
            new_sched_rows.append(
                {
                    "match_id": mid,
                    "country": "IT",
                    "gender": "M",
                    "season": season_val,
                    "season_start_year": season_yr,
                    "segment": "IT_M",
                    "league": league_val,
                    "division_tier": div_tier,
                    "phase": phase_val,
                    "round": round_val,
                    "date": str(rec["date"]),
                    "time": rec.get("time"),
                    "home_club_id": h_cid,
                    "home_club_name": h_name,
                    "home_team_raw": h_name,
                    "home_team": h_name,
                    "away_club_id": a_cid,
                    "away_club_name": a_name,
                    "away_team_raw": a_name,
                    "away_team": a_name,
                    "is_neutral_or_cup": is_neu,
                    "is_neutral_venue": is_neu,
                    "is_home_cup": False,
                    "is_covid_empty_arena": False,
                    "is_post_covid": season_val >= "2021-22",
                    "is_playoff": is_po,
                    "match_format": "scheduled",
                    "set_scores_valid": False,
                    "boxscore_valid": False,
                    "has_player_stats": False,
                }
            )
            continue

        # status == "played"
        drop_from_sched.add(mid)
        parsed = parse_and_validate_bo5_sets(
            int(rec["home_sets"]),
            int(rec["away_sets"]),
            rec.get("set_scores"),
        )
        if len(sched_idx) > 0 and mid in sched_idx.index:
            base_row = sched_idx.loc[mid].to_dict()
            dt = str(rec.get("rescheduled_date") or rec.get("date") or base_row["date"])
            h_cid = str(rec.get("home_club_id") or base_row["home_club_id"])
            a_cid = str(rec.get("away_club_id") or base_row["away_club_id"])
            h_name = str(rec.get("home_team") or base_row["home_team"])
            a_name = str(rec.get("away_team") or base_row["away_team"])
            is_neu = bool(rec.get("is_neutral_venue", base_row["is_neutral_venue"]))
            is_po = bool(rec.get("is_playoff", base_row.get("is_playoff", False)))
            phase_val = str(rec.get("phase") or base_row.get("phase") or "Regular Season")
            round_val = rec.get("round") if rec.get("round") is not None else base_row.get("round")
            league_val = str(rec.get("league") or base_row.get("league") or "SuperLega")
        else:
            dt = str(rec["date"])
            h_cid = str(rec["home_club_id"])
            a_cid = str(rec["away_club_id"])
            h_name = str(rec.get("home_team") or club_map.get(h_cid) or hist_names.get(h_cid) or h_cid)
            a_name = str(rec.get("away_team") or club_map.get(a_cid) or hist_names.get(a_cid) or a_cid)

        if season_val == "2026-27" and div_tier == 1:
            club_map[h_cid] = h_name
            club_map[a_cid] = a_name

        hs, as_ = parsed["home_sets"], parsed["away_sets"]
        row_dict: Dict[str, Any] = {
            "match_id": mid,
            "country": "IT",
            "gender": "M",
            "season": season_val,
            "season_start_year": season_yr,
            "segment": "IT_M",
            "league": league_val,
            "division_tier": div_tier,
            "phase": phase_val,
            "round": round_val,
            "date": dt,
            "time": rec.get("time"),
            "home_club_id": h_cid,
            "home_club_name": h_name,
            "home_team_raw": h_name,
            "home_team": h_name,
            "away_club_id": a_cid,
            "away_club_name": a_name,
            "away_team_raw": a_name,
            "away_team": a_name,
            "is_neutral_or_cup": is_neu,
            "is_neutral_venue": is_neu,
            "is_home_cup": False,
            "is_covid_empty_arena": False,
            "is_post_covid": season_val >= "2021-22",
            "is_playoff": is_po,
            "home_sets": float(hs),
            "away_sets": float(as_),
            "total_sets": float(hs + as_),
            "winner": parsed["winner"],
            "match_format": "bo5",
            "set_scores": parsed["set_scores_parsed"] if parsed["set_scores_valid"] else None,
            "set_scores_valid": bool(parsed["set_scores_valid"]),
            "home_points_est": parsed["home_points_est"],
            "away_points_est": parsed["away_points_est"],
            "home_point_share": parsed["home_point_share"],
            "total_points_true": parsed["total_points_true"],
            "points_source": parsed["points_source"],
            "boxscore_valid": False,
            "has_player_stats": False,
            "split": "oos_holdout",
            "is_oos": True,
            "y_home": 1.0 if hs > as_ else 0.0,
            "y_home_m15": 1.0 if (hs - as_) >= 2 else 0.0,
            "y_away_m15": 1.0 if (as_ - hs) >= 2 else 0.0,
            "y_exact_idx": int(EXACT_SCORE_TO_IDX[(hs, as_)]),
        }
        new_played_rows.append(row_dict)

    if new_played_rows:
        add_df = pd.DataFrame(new_played_rows)
        if "set_scores" not in played.columns:
            played["set_scores"] = None
        for col in played.columns:
            if col not in add_df.columns:
                add_df[col] = np.nan
        add_df = add_df[played.columns]
        if len(played) == 0:
            played = add_df.copy()
        else:
            played = pd.concat([played, add_df], ignore_index=True)
        played = played.drop_duplicates(subset=["match_id"], keep="last")
        played = played.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)

    if new_sched_rows:
        add_s = pd.DataFrame(new_sched_rows)
        for col in sched.columns:
            if col not in add_s.columns:
                add_s[col] = np.nan
        add_s = add_s[sched.columns]
        if len(sched) == 0:
            sched = add_s.copy()
        else:
            sched = pd.concat([sched, add_s], ignore_index=True)
        sched = sched.drop_duplicates(subset=["match_id"], keep="last")

    if drop_from_sched and len(sched) > 0:
        sched = sched.loc[~sched["match_id"].isin(drop_from_sched)].copy()
    if reschedule_map and len(sched) > 0:
        sched["date"] = sched["match_id"].map(lambda m: reschedule_map.get(m, None)).fillna(sched["date"])
    if time_update_map and len(sched) > 0:
        sched["time"] = sched["match_id"].map(lambda m: time_update_map.get(m, None)).fillna(sched["time"])
    if len(sched) > 0:
        sched = sched.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)

    return played, sched, {
        "live_records_applied": len(records),
        "played_added": len(new_played_rows),
        "scheduled_added": len(new_sched_rows),
        "walkovers_excluded": n_walkover,
        "rescheduled": len(reschedule_map),
        "time_updated": len(time_update_map),
        "live_file_sha256": file_sha256(live_path),
        "club_map": club_map,
    }
