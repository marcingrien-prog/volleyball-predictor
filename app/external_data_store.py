"""
Append-Only External Data Stores for Stage 5/6 PlusLiga 2026-27 Modernization (0,00 PLN).

STRICT INVARIANT: NEVER writes to `data_clean/` or `outputs/stage2/`.
All supplemental 2026-27 datasets live cleanly in `data_live/` and sync with the private HF Dataset:
  1. `live_set_scores_backfill_2026_27.jsonl` — official small set points & venue backfill for the
     62 played 2026-27 PlusLiga matches that lacked `set_scores` in the base parquet.
  2. `live_pms_pl_m_2026_27.jsonl` — live 2026-27 club rosters & season player rankings/usage stats
     from `plusliga.pl/teams/tour/53.html` & `plusliga.pl/statsPlayers.html` (Bayesian shock prior).
  3. `prematch_lineups_pl_m_2026_27.jsonl` — official T-45..T-20 min matchday 14-player protocol /
     Starting Six roster diffs scraped from `plusliga.pl/games/action/show/id/{gid}.html`.
  4. `external_cups_pl_m_2026_27.jsonl` — CEV Champions League / CEV Cup / Challenge Cup +
     TAURON Puchar Polski match dates & set counts for deterministic fatigue calculation.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from app.runtime_paths import resolve_app_root

DATA_LIVE_DIR = resolve_app_root() / "data_live"
DEFAULT_SET_SCORES_BACKFILL_PATH = DATA_LIVE_DIR / "live_set_scores_backfill_2026_27.jsonl"
DEFAULT_LIVE_PMS_PATH = DATA_LIVE_DIR / "live_pms_pl_m_2026_27.jsonl"
DEFAULT_IT_LIVE_PMS_PATH = DATA_LIVE_DIR / "live_pms_it_m_2026_27.jsonl"
DEFAULT_PREMATCH_LINEUPS_PATH = DATA_LIVE_DIR / "prematch_lineups_pl_m_2026_27.jsonl"
DEFAULT_EXTERNAL_CUPS_PATH = DATA_LIVE_DIR / "external_cups_pl_m_2026_27.jsonl"
DEFAULT_TEAM_STATS_PATH = DATA_LIVE_DIR / "live_team_stats_2026_27.jsonl"
DEFAULT_IT_TEAM_STATS_PATH = DATA_LIVE_DIR / "live_team_stats_it_m_2026_27.jsonl"
DEFAULT_IT_W_TEAM_STATS_PATH = DATA_LIVE_DIR / "live_team_stats_it_w_2026_27.jsonl"
DEFAULT_PL_W_TEAM_STATS_PATH = DATA_LIVE_DIR / "live_team_stats_pl_w_2026_27.jsonl"
DEFAULT_POST_MATCH_RECAPS_PATH = DATA_LIVE_DIR / "post_match_recaps_pl_m_2026_27.jsonl"
DEFAULT_IT_POST_MATCH_RECAPS_PATH = DATA_LIVE_DIR / "post_match_recaps_it_m_2026_27.jsonl"
DEFAULT_IT_W_POST_MATCH_RECAPS_PATH = DATA_LIVE_DIR / "post_match_recaps_it_w_2026_27.jsonl"
DEFAULT_PL_W_POST_MATCH_RECAPS_PATH = DATA_LIVE_DIR / "post_match_recaps_pl_w_2026_27.jsonl"
DEFAULT_IT_EXTERNAL_CUPS_PATH = DATA_LIVE_DIR / "external_cups_it_m_2026_27.jsonl"
DEFAULT_LIVE_LINEUPS_PL_PATH = DATA_LIVE_DIR / "live_lineups_pl_m_2026_27.jsonl"
DEFAULT_LIVE_LINEUPS_IT_PATH = DATA_LIVE_DIR / "live_lineups_it_m_2026_27.jsonl"


def _read_jsonl_keyed(path: Path, key_field: str) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            k = str(rec.get(key_field, "")).strip()
            if k:
                out[k] = rec
    return out


def _append_jsonl_records(path: Path, records: Iterable[Dict[str, Any]]) -> int:
    rows = list(records)
    if not rows:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            rec = dict(r)
            rec.setdefault("recorded_at_utc", now_iso)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(rows)


def read_set_scores_backfill(
    path: Path = DEFAULT_SET_SCORES_BACKFILL_PATH,
) -> Dict[str, Dict[str, Any]]:
    """Return latest backfilled set_scores record per `match_id`."""
    return _read_jsonl_keyed(path, "match_id")


def append_set_scores_backfill(
    records: Iterable[Dict[str, Any]],
    path: Path = DEFAULT_SET_SCORES_BACKFILL_PATH,
) -> int:
    return _append_jsonl_records(path, records)


def read_live_pms_latest(
    path: Path = DEFAULT_LIVE_PMS_PATH,
) -> Dict[str, Dict[str, Any]]:
    """Return latest live 2026-27 player record per `player_key` (`club_id::norm_name`)."""
    return _read_jsonl_keyed(path, "player_key")


def append_live_pms_records(
    records: Iterable[Dict[str, Any]],
    path: Path = DEFAULT_LIVE_PMS_PATH,
) -> int:
    return _append_jsonl_records(path, records)


def read_prematch_lineups_latest(
    path: Path = DEFAULT_PREMATCH_LINEUPS_PATH,
) -> Dict[str, Dict[str, Any]]:
    """Return latest pre-match lineup protocol record per `match_id`."""
    return _read_jsonl_keyed(path, "match_id")


def append_prematch_lineup(
    record: Dict[str, Any],
    path: Path = DEFAULT_PREMATCH_LINEUPS_PATH,
) -> int:
    return _append_jsonl_records(path, [record])


def read_external_cups_latest(
    path: Path = DEFAULT_EXTERNAL_CUPS_PATH,
) -> Dict[str, Dict[str, Any]]:
    """Return latest CEV / Puchar Polski match record per `cup_match_key`."""
    return _read_jsonl_keyed(path, "cup_match_key")


def append_external_cup_records(
    records: Iterable[Dict[str, Any]],
    path: Path = DEFAULT_EXTERNAL_CUPS_PATH,
) -> int:
    return _append_jsonl_records(path, records)


def read_team_stats_latest(
    path: Path = DEFAULT_TEAM_STATS_PATH,
) -> Dict[str, Dict[str, Any]]:
    """Return latest live 2026-27 team boxscore stats per `club_id`."""
    return _read_jsonl_keyed(path, "club_id")


def append_team_stats_records(
    records: Iterable[Dict[str, Any]],
    path: Path = DEFAULT_TEAM_STATS_PATH,
) -> int:
    return _append_jsonl_records(path, records)


def compute_deterministic_cup_fatigue(
    *,
    club_id: str,
    match_date: str,
    cups_by_key: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Deterministically compute CEV / Puchar Polski fatigue metrics for `club_id` before `match_date`.
    Strictly causal: only uses cup matches with `cup_date < match_date` (or known scheduled upcoming CEV
    within +3 days for sandwich rotation-risk warning).
    """
    try:
        m_dt = date.fromisoformat(str(match_date)[:10])
    except ValueError:
        return {"has_fatigue": False, "severity": None, "summary_pl": ""}

    sets_last_7d = 0
    played_5set_last_72h = False
    intl_away_last_72h = False
    played_5set_last_96h = False
    intl_away_last_96h = False
    played_cup_last_72h = False
    upcoming_cev_in_72h = False
    upcoming_cev_is_away = False
    last_cup_rec: Optional[Dict[str, Any]] = None
    next_cup_rec: Optional[Dict[str, Any]] = None

    for rec in cups_by_key.values():
        if rec.get("club_id") != club_id:
            continue
        try:
            c_dt = date.fromisoformat(str(rec["date"])[:10])
        except ValueError:
            continue
        delta_days = (m_dt - c_dt).days

        if 1 <= delta_days <= 7:
            tot_s = int(rec.get("total_sets") or 4)
            sets_last_7d += tot_s
            if last_cup_rec is None or str(rec["date"]) > str(last_cup_rec["date"]):
                last_cup_rec = rec
            if delta_days <= 3:
                played_cup_last_72h = True
                if tot_s >= 5:
                    played_5set_last_72h = True
                if bool(rec.get("is_away")) and bool(rec.get("is_international")):
                    intl_away_last_72h = True
            if delta_days <= 4:
                if tot_s >= 5:
                    played_5set_last_96h = True
                if bool(rec.get("is_away")) and bool(rec.get("is_international")):
                    intl_away_last_96h = True
        elif -3 <= delta_days <= -1 and rec.get("competition") != "PUCHAR_POLSKI":
            upcoming_cev_in_72h = True
            if bool(rec.get("is_away")):
                upcoming_cev_is_away = True
            if next_cup_rec is None or str(rec["date"]) < str(next_cup_rec["date"]):
                next_cup_rec = rec

    severity: Optional[str] = None
    reasons: List[str] = []
    if intl_away_last_72h and played_5set_last_72h:
        severity = "high"
        reasons.append("5-setowy wyjazdowy mecz CEV w ostatnich 72h")
    elif intl_away_last_96h and played_5set_last_96h:
        severity = "medium"
        reasons.append("5-setowy wyjazdowy mecz CEV w ostatnich 96h")
    elif intl_away_last_72h or (played_5set_last_72h and sets_last_7d >= 5):
        severity = "medium"
        if intl_away_last_72h:
            reasons.append("wyjazdowy mecz w europejskich pucharach CEV w ostatnich 72h")
        if played_5set_last_72h:
            reasons.append("5-setowy mecz pucharowy w ostatnich 72h")
    elif intl_away_last_96h or played_cup_last_72h or sets_last_7d >= 6:
        severity = "low"
        reasons.append(f"mecz pucharowy CEV/PP ({sets_last_7d} setów w ostatnich 7 dniach)")

    if upcoming_cev_in_72h and next_cup_rec:
        reasons.append(f"nadchodzący mecz pucharowy CEV ({next_cup_rec['date']} vs {next_cup_rec['opponent']})")
        if severity is None:
            severity = "low"
        elif severity == "low" and upcoming_cev_is_away:
            severity = "medium"

    return {
        "has_fatigue": severity is not None,
        "severity": severity,
        "sets_last_7d": sets_last_7d,
        "played_5set_last_72h": played_5set_last_72h,
        "intl_away_last_72h": intl_away_last_72h,
        "played_5set_last_96h": played_5set_last_96h,
        "intl_away_last_96h": intl_away_last_96h,
        "upcoming_cev_in_72h": upcoming_cev_in_72h,
        "sandwich_rotation_risk": bool(upcoming_cev_in_72h),
        "last_cup_match": last_cup_rec or next_cup_rec,
        "next_cup_match": next_cup_rec,
        "summary_pl": "; ".join(reasons),
    }


def all_external_live_paths() -> List[Path]:
    return [
        DATA_LIVE_DIR / "live_results_it_m_2026_27.jsonl",
        DATA_LIVE_DIR / "live_results_it_w_2026_27.jsonl",
        DATA_LIVE_DIR / "live_results_pl_w_2026_27.jsonl",
        DATA_LIVE_DIR / "ai_match_insights_it_m_2026_27.jsonl",
        DEFAULT_SET_SCORES_BACKFILL_PATH,
        DEFAULT_LIVE_PMS_PATH,
        DEFAULT_IT_LIVE_PMS_PATH,
        DEFAULT_PREMATCH_LINEUPS_PATH,
        DEFAULT_EXTERNAL_CUPS_PATH,
        DEFAULT_IT_EXTERNAL_CUPS_PATH,
        DEFAULT_TEAM_STATS_PATH,
        DEFAULT_IT_TEAM_STATS_PATH,
        DEFAULT_IT_W_TEAM_STATS_PATH,
        DEFAULT_PL_W_TEAM_STATS_PATH,
        DEFAULT_POST_MATCH_RECAPS_PATH,
        DEFAULT_IT_POST_MATCH_RECAPS_PATH,
        DEFAULT_IT_W_POST_MATCH_RECAPS_PATH,
        DEFAULT_PL_W_POST_MATCH_RECAPS_PATH,
        DEFAULT_LIVE_LINEUPS_PL_PATH,
        DEFAULT_LIVE_LINEUPS_IT_PATH,
    ]
