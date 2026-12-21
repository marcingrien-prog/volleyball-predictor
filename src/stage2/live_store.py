"""
Immutable Live Results Overlay Store & Bo5 Volleyball Validator for PL_M 2026-27.

NEVER mutates `data_clean/matches_clean.parquet`.
All post-2026-12-11 PlusLiga results, reschedules, walkovers, and spring 2027 Play-Off
matches live in append-only JSONL: `data_live/live_results_pl_m_2026_27.jsonl`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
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
from src.stage2.metrics import EXACT_SCORE_TO_IDX

DATA_LIVE_DIR = PROJECT_ROOT / "data_live"
DEFAULT_LIVE_RESULTS_PATH = DATA_LIVE_DIR / "live_results_pl_m_2026_27.jsonl"
DEFAULT_SET_SCORES_BACKFILL_PATH = DATA_LIVE_DIR / "live_set_scores_backfill_2026_27.jsonl"

_SET_PAIR_RE = re.compile(r"^\s*(\d{1,2})\s*[:\-]\s*(\d{1,2})\s*$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Friendly Polish aliases -> canonical PL_M 2026-27 club_ids
PL_M_2026_27_ALIASES: Dict[str, str] = {
    "lublin": "pl_m_luk_lublin",
    "luk": "pl_m_luk_lublin",
    "bogdanka": "pl_m_luk_lublin",
    "zawiercie": "pl_m_warta_zawiercie",
    "warta": "pl_m_warta_zawiercie",
    "aluron": "pl_m_warta_zawiercie",
    "warszawa": "pl_m_projekt_warszawa",
    "projekt": "pl_m_projekt_warszawa",
    "rzeszow": "pl_m_asseco_resovia_rzeszow",
    "resovia": "pl_m_asseco_resovia_rzeszow",
    "asseco": "pl_m_asseco_resovia_rzeszow",
    "zaksa": "pl_m_zaksa_kedzierzyn_kozle",
    "kedzierzyn": "pl_m_zaksa_kedzierzyn_kozle",
    "katowice": "pl_m_gks_katowice",
    "gks": "pl_m_gks_katowice",
    "belchatow": "pl_m_skra_belchatow",
    "skra": "pl_m_skra_belchatow",
    "gdansk": "pl_m_trefl_gdansk",
    "trefl": "pl_m_trefl_gdansk",
    "suwalki": "pl_m_slepsk_suwalki",
    "slepsk": "pl_m_slepsk_suwalki",
    "olsztyn": "pl_m_azs_olsztyn",
    "azs": "pl_m_azs_olsztyn",
    "indykpol": "pl_m_azs_olsztyn",
    "barkom": "pl_m_barkom_kazany_lwow",
    "lwow": "pl_m_barkom_kazany_lwow",
    "jastrzebie": "pl_m_barkom_kazany_lwow",
    "czestochowa": "pl_m_norwid_czestochowa",
    "norwid": "pl_m_norwid_czestochowa",
    "chelm": "pl_m_chks_chelm",
    "chks": "pl_m_chks_chelm",
    "gorzow": "pl_m_cuprum_stilon_gorzow",
    "stilon": "pl_m_cuprum_stilon_gorzow",
    "cuprum": "pl_m_cuprum_stilon_gorzow",
}


def _norm_ascii(text: str) -> str:
    s = str(text).replace("ł", "l").replace("Ł", "L")
    return (
        unicodedata.normalize("NFKD", s)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
        .strip()
    )


def parse_and_validate_bo5_sets(
    home_sets: int,
    away_sets: int,
    set_scores: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Strictly validate Bo5 volleyball set outcome and optional per-set small scores.
    Raises ValueError on any physical impossibility (e.g. 3:3, 2:2, 25:24, wrong set count).
    """
    hs = int(home_sets)
    as_ = int(away_sets)
    if max(hs, as_) != 3 or min(hs, as_) not in (0, 1, 2):
        raise ValueError(
            f"Invalid Bo5 set score {hs}:{as_}. Must be one of 3:0, 3:1, 3:2, 2:3, 1:3, 0:3."
        )
    tot_sets = hs + as_
    winner = "home" if hs > as_ else "away"

    if not set_scores:
        return {
            "home_sets": hs,
            "away_sets": as_,
            "winner": winner,
            "set_scores_parsed": None,
            "set_scores_valid": False,
            "home_points_est": np.nan,
            "away_points_est": np.nan,
            "home_point_share": np.nan,
            "total_points_true": np.nan,
            "points_source": "unavailable",
        }

    if len(set_scores) != tot_sets:
        raise ValueError(
            f"Expected {tot_sets} set scores for {hs}:{as_}, got {len(set_scores)}: {set_scores}"
        )

    parsed = []
    h_wins = 0
    a_wins = 0
    h_pts_sum = 0
    a_pts_sum = 0

    for idx, raw_s in enumerate(set_scores, start=1):
        m = _SET_PAIR_RE.match(str(raw_s))
        if not m:
            raise ValueError(f"Malformed set #{idx} score {raw_s!r}. Expected format '25:21'.")
        hp, ap = int(m.group(1)), int(m.group(2))
        target = 15 if idx == 5 else 25
        hi, lo = max(hp, ap), min(hp, ap)
        diff = hi - lo
        if hi < target:
            raise ValueError(f"Set #{idx} ({hp}:{ap}) winning score {hi} < {target}.")
        if hi == target and diff < 2:
            raise ValueError(f"Set #{idx} ({hp}:{ap}) requires >= 2-point winning margin.")
        if hi > target and diff != 2:
            raise ValueError(f"Set #{idx} ({hp}:{ap}) deuce set must finish with exact 2-point margin.")
        if hi > 60:
            raise ValueError(f"Set #{idx} ({hp}:{ap}) implausibly high score.")
        if hp > ap:
            h_wins += 1
        else:
            a_wins += 1
        h_pts_sum += hp
        a_pts_sum += ap
        parsed.append({"set": idx, "home_pts": hp, "away_pts": ap})

    if h_wins != hs or a_wins != as_:
        raise ValueError(
            f"Set scores imply {h_wins}:{a_wins}, which contradicts declared {hs}:{as_}."
        )

    tot_pts = float(h_pts_sum + a_pts_sum)
    return {
        "home_sets": hs,
        "away_sets": as_,
        "winner": winner,
        "set_scores_parsed": parsed,
        "set_scores_valid": True,
        "home_points_est": float(h_pts_sum),
        "away_points_est": float(a_pts_sum),
        "home_point_share": float(h_pts_sum / tot_pts) if tot_pts > 0 else np.nan,
        "total_points_true": tot_pts,
        "points_source": "set_scores",
    }


def load_pl_m_base_frames() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """
    Fast PyArrow pushdown load of PL_M matches from immutable `matches_clean.parquet` (~0.35s).
    Returns `(played_plm, scheduled_plm, club_id_to_name_2026_27)`.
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
        filters=[("country", "==", "PL"), ("gender", "==", "M")],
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

    # Extract closed 14-club registry for PL_M 2026-27
    s26 = pd.concat(
        [
            played.loc[played["season"] == "2026-27", ["home_club_id", "home_team", "away_club_id", "away_team"]],
            sched.loc[sched["season"] == "2026-27", ["home_club_id", "home_team", "away_club_id", "away_team"]],
        ],
        ignore_index=True,
    )
    club_map: Dict[str, str] = {}
    for r in s26.itertuples(index=False):
        club_map[str(r.home_club_id)] = str(r.home_team)
        club_map[str(r.away_club_id)] = str(r.away_team)
    return played, sched, club_map


def resolve_pl_m_club(query: str, club_map: Dict[str, str]) -> str:
    """Resolve club_id, alias, or unambiguous team name substring to canonical PL_M 2026-27 club_id."""
    q_raw = str(query).strip()
    if q_raw in club_map:
        return q_raw
    qn = _norm_ascii(q_raw)
    if qn in PL_M_2026_27_ALIASES and PL_M_2026_27_ALIASES[qn] in club_map:
        return PL_M_2026_27_ALIASES[qn]
    # Substring search across club_id and club_name
    matches = [
        cid for cid, cname in club_map.items()
        if qn in _norm_ascii(cid) or qn in _norm_ascii(cname)
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous team {query!r}: matches {matches}. Be more specific.")
    raise ValueError(f"Unknown PL_M 2026-27 team {query!r}. Valid club_ids: {sorted(club_map.keys())}")


def read_live_records(path: Path = DEFAULT_LIVE_RESULTS_PATH) -> List[Dict[str, Any]]:
    """Read live JSONL overlay; latest entry per `match_id` wins (allows clean typo corrections)."""
    if not path.exists():
        return []
    by_id: Dict[str, Dict[str, Any]] = {}
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        mid = str(rec.get("match_id", "")).strip()
        if not mid:
            raise ValueError(f"Missing match_id on line {line_no} of {path}")
        by_id[mid] = rec
    return list(by_id.values())


def file_sha256(path: Path) -> str:
    if not path.exists():
        return "empty"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def combined_live_sha256(live_path: Path) -> str:
    """Combined SHA of live_results + optional set_scores backfill (backward-compatible when no backfill)."""
    h_live = file_sha256(live_path)
    bf_path = live_path.parent / "live_set_scores_backfill_2026_27.jsonl"
    if not bf_path.exists():
        return h_live
    return f"{h_live}:{file_sha256(bf_path)}"


def validate_live_record(
    rec: Dict[str, Any],
    sched_ids: set[str],
    club_map: Dict[str, str],
) -> Dict[str, Any]:
    """Validate a single live overlay record before writing or merging."""
    mid = str(rec.get("match_id", "")).strip()
    if not mid:
        raise ValueError("match_id is required.")
    status = str(rec.get("status", "played")).strip().lower()
    if status not in ("played", "walkover", "rescheduled", "scheduled"):
        raise ValueError(
            f"Invalid status {status!r}. Expected 'played', 'walkover', 'rescheduled', or 'scheduled'."
        )

    is_known_sched = mid in sched_ids
    is_playoff_new = mid.startswith("PL_M_2026-27_PO_")
    if not is_known_sched and not is_playoff_new:
        raise ValueError(
            f"match_id {mid!r} is not in scheduled PL_M 2026-27 fixtures and does not have 'PL_M_2026-27_PO_' prefix."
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

    if is_playoff_new:
        h_cid = resolve_pl_m_club(str(out.get("home_club_id", "")), club_map)
        a_cid = resolve_pl_m_club(str(out.get("away_club_id", "")), club_map)
        if h_cid == a_cid:
            raise ValueError(f"Same home and away club_id: {h_cid}")
        if not out.get("date") or str(out["date"]) < "2026-12-12":
            raise ValueError(f"New Play-Off match {mid} requires date >= 2026-12-12.")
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


def append_live_result(
    record: Dict[str, Any],
    live_path: Path = DEFAULT_LIVE_RESULTS_PATH,
) -> Dict[str, Any]:
    """Validate and append a live match result/reschedule/walkover to JSONL."""
    _, sched, club_map = load_pl_m_base_frames()
    sched_ids = set(sched["match_id"].astype(str).tolist())
    # Fill home/away/date automatically from scheduled fixture if omitted
    mid = str(record.get("match_id", "")).strip()
    if mid in sched_ids:
        srow = sched.loc[sched["match_id"] == mid].iloc[0]
        record.setdefault("date", str(srow["date"]))
        record.setdefault("home_club_id", str(srow["home_club_id"]))
        record.setdefault("away_club_id", str(srow["away_club_id"]))
        record.setdefault("is_neutral_venue", bool(srow["is_neutral_venue"]))
    validated = validate_live_record(record, sched_ids, club_map)
    live_path.parent.mkdir(parents=True, exist_ok=True)
    with open(live_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(validated, ensure_ascii=False) + "\n")
    return validated


def load_pl_m_with_live_overlay(
    live_path: Path = DEFAULT_LIVE_RESULTS_PATH,
    backfill_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Load PL_M played & scheduled frames with immutable live JSONL overlays applied in memory.
    - `live_set_scores_backfill_2026_27.jsonl` overlays missing `set_scores` onto already-played
      2026-27 matches (recomputing `home_point_share` & `total_points_true` without touching parquet).
    - `status == 'played'` rows move from `scheduled` -> `played` (or are appended if PO).
    - `status == 'walkover'` rows are removed from `scheduled` and EXCLUDED from `played`
      so Glicko-2 ratings are never poisoned by artificial 3:0 / 75:0 walkovers.
    - `status == 'rescheduled'` updates fixture `date` and/or kickoff `time` in `scheduled`.
    - `status == 'scheduled'` appends newly announced spring Play-Off 2027 fixtures (`PL_M_2026-27_PO_*`).
    """
    played, sched, club_map = load_pl_m_base_frames()

    # 0. Apply immutable set_scores backfill overlay for 2026-27 played matches (never mutates parquet!)
    if "set_scores" not in played.columns:
        played["set_scores"] = None
    bf_path = backfill_path if backfill_path is not None else (live_path.parent / "live_set_scores_backfill_2026_27.jsonl")
    backfill_applied = 0
    if bf_path.exists():
        bf_records = read_live_records(bf_path)
        if bf_records:
            bf_by_id = {str(r["match_id"]): r for r in bf_records}
            p_mids = played["match_id"].astype(str)
            mask_26 = (played["season"] == "2026-27") & p_mids.isin(bf_by_id.keys())
            for idx in played.index[mask_26]:
                mid = str(played.at[idx, "match_id"])
                rec_bf = bf_by_id.get(mid)
                if not rec_bf or not rec_bf.get("set_scores"):
                    continue
                try:
                    hs = int(played.at[idx, "home_sets"])
                    as_ = int(played.at[idx, "away_sets"])
                    parsed_bf = parse_and_validate_bo5_sets(hs, as_, rec_bf["set_scores"])
                except Exception:
                    continue
                if parsed_bf["set_scores_valid"]:
                    played.at[idx, "set_scores"] = parsed_bf["set_scores_parsed"]
                    if not bool(played.at[idx, "set_scores_valid"]):
                        played.at[idx, "set_scores_valid"] = True
                        played.at[idx, "home_points_est"] = parsed_bf["home_points_est"]
                        played.at[idx, "away_points_est"] = parsed_bf["away_points_est"]
                        played.at[idx, "home_point_share"] = parsed_bf["home_point_share"]
                        played.at[idx, "total_points_true"] = parsed_bf["total_points_true"]
                        played.at[idx, "points_source"] = "set_scores"
                        backfill_applied += 1

    records = read_live_records(live_path)
    if not records:
        return played, sched, {
            "live_records_applied": 0,
            "played_added": 0,
            "walkovers_excluded": 0,
            "rescheduled": 0,
            "backfill_set_scores_applied": backfill_applied,
            "club_map": club_map,
        }

    sched_ids = set(sched["match_id"].astype(str).tolist())
    sched_idx = sched.set_index("match_id", drop=False)

    new_played_rows: List[Dict[str, Any]] = []
    new_sched_rows: List[Dict[str, Any]] = []
    drop_from_sched: set[str] = set()
    reschedule_map: Dict[str, str] = {}
    time_update_map: Dict[str, str] = {}
    n_walkover = 0

    for raw_rec in records:
        rec = validate_live_record(raw_rec, sched_ids, club_map)
        mid = rec["match_id"]
        status = rec["status"]

        if status == "rescheduled":
            new_dt = rec.get("rescheduled_date") or rec.get("date")
            new_tm = rec.get("time")
            if mid in sched_ids:
                if new_dt:
                    reschedule_map[mid] = str(new_dt)
                if new_tm:
                    time_update_map[mid] = str(new_tm).strip()
            continue

        if status == "scheduled":
            if mid not in sched_ids:
                h_cid = str(rec["home_club_id"])
                a_cid = str(rec["away_club_id"])
                h_name = club_map[h_cid]
                a_name = club_map[a_cid]
                is_neu = bool(rec.get("is_neutral_venue", False))
                new_sched_rows.append(
                    {
                        "match_id": mid,
                        "country": "PL",
                        "gender": "M",
                        "season": "2026-27",
                        "season_start_year": 2026,
                        "segment": "PL_M",
                        "league": "PlusLiga",
                        "division_tier": 1,
                        "phase": str(rec.get("phase", "Play-Off")),
                        "round": rec.get("round"),
                        "date": str(rec["date"]),
                        "time": rec.get("time"),
                        "home_club_id": h_cid,
                        "home_club_name": h_name,
                        "home_team": h_name,
                        "away_club_id": a_cid,
                        "away_club_name": a_name,
                        "away_team": a_name,
                        "is_neutral_or_cup": is_neu,
                        "is_neutral_venue": is_neu,
                        "is_home_cup": False,
                        "is_covid_empty_arena": False,
                        "is_post_covid": True,
                        "is_playoff": True,
                        "match_format": "scheduled",
                    }
                )
            continue

        if status == "walkover":
            drop_from_sched.add(mid)
            n_walkover += 1
            continue

        # status == "played"
        drop_from_sched.add(mid)
        parsed = parse_and_validate_bo5_sets(
            int(rec["home_sets"]),
            int(rec["away_sets"]),
            rec.get("set_scores"),
        )
        if mid in sched_idx.index:
            base_row = sched_idx.loc[mid].to_dict()
            dt = str(rec.get("rescheduled_date") or rec.get("date") or base_row["date"])
            h_cid = str(base_row["home_club_id"])
            a_cid = str(base_row["away_club_id"])
            h_name = str(base_row["home_team"])
            a_name = str(base_row["away_team"])
            is_neu = bool(rec.get("is_neutral_venue", base_row["is_neutral_venue"]))
            is_po = bool(base_row.get("is_playoff", False))
            phase_val = base_row.get("phase")
            round_val = base_row.get("round")
            league_val = str(base_row.get("league", "PlusLiga"))
        else:
            dt = str(rec["date"])
            h_cid = str(rec["home_club_id"])
            a_cid = str(rec["away_club_id"])
            h_name = club_map[h_cid]
            a_name = club_map[a_cid]
            is_neu = bool(rec.get("is_neutral_venue", False))
            is_po = True
            phase_val = str(rec.get("phase", "Play-Off"))
            round_val = rec.get("round")
            league_val = "PlusLiga"

        hs, as_ = parsed["home_sets"], parsed["away_sets"]
        row_dict: Dict[str, Any] = {
            "match_id": mid,
            "country": "PL",
            "gender": "M",
            "season": "2026-27",
            "season_start_year": 2026,
            "segment": "PL_M",
            "league": league_val,
            "division_tier": 1,
            "phase": phase_val,
            "round": round_val,
            "date": dt,
            "time": rec.get("time"),
            "home_club_id": h_cid,
            "home_club_name": h_name,
            "home_team": h_name,
            "away_club_id": a_cid,
            "away_club_name": a_name,
            "away_team": a_name,
            "is_neutral_or_cup": is_neu,
            "is_neutral_venue": is_neu,
            "is_home_cup": False,
            "is_covid_empty_arena": False,
            "is_post_covid": True,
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
        # Ensure matching columns and drop any duplicate match_id
        for col in played.columns:
            if col not in add_df.columns:
                add_df[col] = np.nan
        add_df = add_df[played.columns]
        played = pd.concat([played, add_df], ignore_index=True)
        played = played.drop_duplicates(subset=["match_id"], keep="last")
        played = played.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)

    if new_sched_rows:
        add_s = pd.DataFrame(new_sched_rows)
        for col in sched.columns:
            if col not in add_s.columns:
                add_s[col] = np.nan
        add_s = add_s[sched.columns]
        sched = pd.concat([sched, add_s], ignore_index=True)
        sched = sched.drop_duplicates(subset=["match_id"], keep="last")

    if drop_from_sched:
        sched = sched.loc[~sched["match_id"].isin(drop_from_sched)].copy()
    if reschedule_map:
        sched["date"] = sched["match_id"].map(lambda m: reschedule_map.get(m, None)).fillna(sched["date"])
    if time_update_map:
        sched["time"] = sched["match_id"].map(lambda m: time_update_map.get(m, None)).fillna(sched["time"])
    sched = sched.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)

    return played, sched, {
        "live_records_applied": len(records),
        "played_added": len(new_played_rows),
        "walkovers_excluded": n_walkover,
        "rescheduled": len(reschedule_map),
        "time_updated": len(time_update_map),
        "playoff_scheduled_added": len(new_sched_rows),
        "backfill_set_scores_applied": backfill_applied,
        "club_map": club_map,
    }
