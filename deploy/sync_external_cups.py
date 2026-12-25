r"""
100% FREE External Cup & European Schedule Collector (CEV Champions League / CEV Cup /
CEV Challenge Cup / TAURON Puchar Polski) + Deterministic Fatigue Calculator for PlusLiga 2026-27.

Scrapes free Polish volleyball portals (`siatka.org/wyniki/europejskie-puchary/`,
`siatka.org/wyniki/puchar-polski/`, plus Polsat Sport RSS cup match reports) into
`data_live/external_cups_pl_m_2026_27.jsonl` and deterministically computes pre-match fatigue
indicators (`sets_last_7d`, `played_5set_last_72h`, `intl_away_last_72h`, `upcoming_cev_in_72h`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone
from html import unescape
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.runtime_paths import ensure_portable_project_root

ensure_portable_project_root()

from app.ai_guardrails import build_club_aliases, norm_ascii
from app.external_data_store import (
    DEFAULT_EXTERNAL_CUPS_PATH,
    append_external_cup_records,
    read_external_cups_latest,
)
from app.persistence import LivePersistenceSync
from deploy.sync_plusliga_live import _SimpleTableParser, fetch_html
from src.stage2.it_live_store import IT_M_2026_27_DEFAULT_CLUBS
from src.stage2.live_store import DEFAULT_LIVE_RESULTS_PATH, load_pl_m_with_live_overlay

DEFAULT_IT_EXTERNAL_CUPS_PATH = DEFAULT_EXTERNAL_CUPS_PATH.parent / "external_cups_it_m_2026_27.jsonl"

SIATKA_EU_URL = "https://siatka.org/wyniki/europejskie-puchary/"
SIATKA_PP_URL = "https://siatka.org/wyniki/puchar-polski/"

CEV_COMPETITION_PAGES: Tuple[Tuple[str, str, str], ...] = (
    ("https://championsleague.cev.eu/en/men/", "https://championsleague.cev.eu", "CEV_CL"),
    ("https://www.cev.eu/club/cev-volleyball-cup/2027/men/", "https://www.cev.eu", "CEV_CUP"),
    ("https://www.cev.eu/club/volleyball-challenge-cup/2027/men/", "https://www.cev.eu", "CEV_CHALLENGE"),
)

_SCORE_RE = re.compile(r"^\s*([0-3])\s*:\s*([0-3])\s*$")
_DMY_RE = re.compile(r"(\d{2})[-.](\d{2})[-.](\d{4})")
_CEV_RESULT_LIST_RE = re.compile(r"(//[^\s\"']+/umbraco/api/CompetitionApi/GetResultList\?[^\"'\s]+)", re.I)


def parse_cev_result_list_json(
    payload: Any,
    *,
    competition: str,
    source_url: str,
    club_alias_map: Dict[str, List[str]],
) -> List[Dict[str, Any]]:
    """
    Parse official CEV Umbraco JSON (`GetResultList`) into normalized cup match records
    for Polish PlusLiga clubs (0,00 PLN, zero Cloudflare).
    """
    matches: List[Dict[str, Any]] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if "HomeTeam" in obj and "AwayTeam" in obj and isinstance(obj["HomeTeam"], dict):
                matches.append(obj)
                return
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for it in obj:
                _walk(it)

    _walk(payload)
    records: List[Dict[str, Any]] = []
    for m in matches:
        dt_raw = str(m.get("MatchDateTime") or m.get("Date") or m.get("MatchDate") or "")
        m_iso = re.search(r"(202[67]-\d{2}-\d{2})", dt_raw)
        if not m_iso:
            continue
        iso_date = m_iso.group(1)
        if iso_date < "2026-09-01":
            continue

        ht = m.get("HomeTeam") or {}
        at = m.get("AwayTeam") or {}
        home_raw = str(ht.get("Name") or "").strip()
        away_raw = str(at.get("Name") or "").strip()
        if not home_raw or not away_raw:
            continue

        h_cid = _match_pl_m_club_from_text(home_raw, club_alias_map)
        a_cid = _match_pl_m_club_from_text(away_raw, club_alias_map)
        if not h_cid and not a_cid:
            continue

        is_comp = bool(m.get("IsComplete"))
        hs = ht.get("Score")
        as_ = at.get("Score")
        tot_sets: Optional[int] = None
        score_str = ""
        if is_comp and isinstance(hs, int) and isinstance(as_, int) and max(hs, as_) == 3:
            tot_sets = hs + as_
            score_str = f"{hs}:{as_}"

        match_url = str(m.get("MatchCentreUrl") or source_url)
        for cid, is_away, opp in ((h_cid, False, away_raw), (a_cid, True, home_raw)):
            if not cid:
                continue
            is_intl = not (h_cid and a_cid)
            key = f"{cid}::{iso_date}::{competition}::{norm_ascii(opp)[:24]}"
            records.append(
                {
                    "cup_match_key": key,
                    "club_id": cid,
                    "date": iso_date,
                    "competition": competition,
                    "opponent": opp,
                    "is_away": is_away,
                    "is_international": is_intl,
                    "score": score_str,
                    "total_sets": tot_sets,
                    "status": "played" if tot_sets else "scheduled",
                    "source_url": match_url,
                }
            )
    return records


def _match_pl_m_club_from_text(team_text: str, club_alias_map: Dict[str, List[str]]) -> Optional[str]:
    norm_t = norm_ascii(team_text)
    if not norm_t:
        return None
    # Exclude women's teams AND foreign CEV clubs with colliding substrings
    # (e.g. "Takovo Gornji Milanovac" matching "milano", "SWD powervolleys Duren" matching "powervolley")
    if any(
        w in norm_t
        for w in (
            "developres", "chemik", "budowlani", "bks", "uni opole", "radomka",
            "kalisz", "kobiet", "commercecon", "femminile", "women",
            "milanovac", "takovo", "dueren", "duren", "powervolleys",
        )
    ):
        return None
    # Strict word-boundary matching so partial-word collisions never fire
    for cid, aliases in club_alias_map.items():
        for al in aliases:
            if len(al) < 4:
                continue
            if re.search(rf"(?<![a-z0-9]){re.escape(al)}(?![a-z0-9])", norm_t):
                return cid
    return None


def parse_siatka_cup_tables(
    html: str,
    *,
    competition: str,
    source_url: str,
    club_alias_map: Dict[str, List[str]],
) -> List[Dict[str, Any]]:
    parser = _SimpleTableParser()
    parser.feed(html)
    records: List[Dict[str, Any]] = []

    for tbl in parser.tables:
        for row in tbl:
            if len(row) < 4:
                continue
            m_dt = _DMY_RE.search(row[0])
            if not m_dt:
                continue
            iso_date = f"{m_dt.group(3)}-{m_dt.group(2)}-{m_dt.group(1)}"
            if iso_date < "2026-09-01":
                continue

            home_raw = row[1].strip()
            away_raw = row[2].strip()
            score_raw = row[3].strip()
            m_sc = _SCORE_RE.match(score_raw)
            hs = int(m_sc.group(1)) if m_sc else None
            as_ = int(m_sc.group(2)) if m_sc else None
            tot_sets = (hs + as_) if (hs is not None and as_ is not None and max(hs, as_) == 3) else None

            h_cid = _match_pl_m_club_from_text(home_raw, club_alias_map)
            a_cid = _match_pl_m_club_from_text(away_raw, club_alias_map)
            if not h_cid and not a_cid:
                continue

            for cid, is_away, opp in (
                (h_cid, False, away_raw),
                (a_cid, True, home_raw),
            ):
                if not cid:
                    continue
                is_intl = competition != "PUCHAR_POLSKI" and not (h_cid and a_cid)
                key = f"{cid}::{iso_date}::{competition}::{norm_ascii(opp)[:24]}"
                records.append(
                    {
                        "cup_match_key": key,
                        "club_id": cid,
                        "date": iso_date,
                        "competition": competition,
                        "opponent": opp,
                        "is_away": is_away,
                        "is_international": is_intl,
                        "score": score_raw if tot_sets else "",
                        "total_sets": tot_sets,
                        "status": "played" if tot_sets else "scheduled",
                        "source_url": source_url,
                    }
                )
    return records


def compute_deterministic_cup_fatigue(
    *,
    club_id: str,
    match_date: str,
    cups_by_key: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Deterministically compute CEV / Puchar Polski fatigue metrics for `club_id` before `match_date`.
    Strictly causal: only uses cup matches with `cup_date < match_date` (or known scheduled upcoming CEV
    within +3 days for rotation-risk warning).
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


def sync_external_cups(
    cups_path: Path = DEFAULT_EXTERNAL_CUPS_PATH,
    live_path: Path = DEFAULT_LIVE_RESULTS_PATH,
    dry_run: bool = False,
    league_id: str = "PL_M",
) -> int:
    if league_id == "IT_M":
        club_map = dict(IT_M_2026_27_DEFAULT_CLUBS)
        if cups_path == DEFAULT_EXTERNAL_CUPS_PATH:
            cups_path = DEFAULT_IT_EXTERNAL_CUPS_PATH
    else:
        _, _, overlay_info = load_pl_m_with_live_overlay(live_path)
        club_map = overlay_info["club_map"]
    alias_map = {cid: build_club_aliases(cid, cname) for cid, cname in club_map.items()}

    existing = read_external_cups_latest(cups_path)
    found: List[Dict[str, Any]] = []

    # 1. Primary source: Official CEV 2027 Men JSON APIs (CL / CEV Cup / Challenge Cup — HTTP 200, zero Cloudflare)
    seen_api_urls: set[str] = set()
    for page_url, base_origin, comp in CEV_COMPETITION_PAGES:
        try:
            page_html = fetch_html(page_url, timeout=18)
            api_rel_urls = _CEV_RESULT_LIST_RE.findall(page_html)
            for raw_u in api_rel_urls:
                clean_u = unescape(raw_u).strip()
                if clean_u.startswith("//umbraco.cev.eu/"):
                    full_u = base_origin + clean_u.replace("//umbraco.cev.eu", "")
                elif clean_u.startswith("//"):
                    full_u = "https:" + clean_u
                else:
                    full_u = clean_u
                if full_u in seen_api_urls:
                    continue
                seen_api_urls.add(full_u)
                try:
                    raw_json = fetch_html(full_u, timeout=18)
                    data = json.loads(raw_json)
                    found.extend(
                        parse_cev_result_list_json(
                            data,
                            competition=comp,
                            source_url=page_url,
                            club_alias_map=alias_map,
                        )
                    )
                except Exception as exc_api:
                    print(f"[CUPS] Ostrzezenie CEV API ({comp}): {exc_api}")
        except Exception as exc:
            print(f"[CUPS] Ostrzezenie CEV ({comp}): {exc}")

    # 2. Secondary fallback: siatka.org (Puchar Polski + EU backup, PL_M only)
    if league_id == "PL_M":
        for url, comp in ((SIATKA_EU_URL, "CEV_EU"), (SIATKA_PP_URL, "PUCHAR_POLSKI")):
            try:
                html = fetch_html(url, timeout=18)
                parsed = parse_siatka_cup_tables(
                    html,
                    competition=comp,
                    source_url=url,
                    club_alias_map=alias_map,
                )
                found.extend(parsed)
            except Exception as exc:
                print(f"[CUPS] Ostrzezenie ({comp}): {exc}")

    # Deduplicate discovered records before diffing
    found_dedup = {r["cup_match_key"]: r for r in found}
    found = list(found_dedup.values())

    new_rows = [
        r
        for r in found
        if r["cup_match_key"] not in existing
        or existing[r["cup_match_key"]].get("score") != r.get("score")
    ]
    print(f"[CUPS] Wykryto {len(found)} wpisow CEV/PP 2026-27 (nowych/zmienionych: {len(new_rows)})")
    if dry_run or not new_rows:
        return 0
    return append_external_cup_records(new_rows, cups_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync 100% FREE CEV & Domestic Cup schedules (PL_M + IT_M)")
    parser.add_argument("--league", choices=["PL_M", "IT_M", "both"], default="both")
    parser.add_argument("--dataset-repo", default=os.environ.get("HF_DATASET_REPO", ""))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    token = (args.token or "").strip().strip('"').strip("'")
    persistence = LivePersistenceSync(
        storage_backend="hf_dataset" if (args.dataset_repo and token) else "local",
        hf_dataset_repo=args.dataset_repo or None,
        hf_token=token or None,
        enable_backups=True,
    )
    leagues = ["PL_M", "IT_M"] if args.league == "both" else [args.league]
    pull_paths = [
        DEFAULT_EXTERNAL_CUPS_PATH if lg == "PL_M" else DEFAULT_IT_EXTERNAL_CUPS_PATH
        for lg in leagues
    ]
    if persistence.is_hf_active and not args.dry_run:
        persistence.pull_on_startup(pull_paths)

    for lg in leagues:
        target_path = DEFAULT_EXTERNAL_CUPS_PATH if lg == "PL_M" else DEFAULT_IT_EXTERNAL_CUPS_PATH
        added = sync_external_cups(cups_path=target_path, dry_run=args.dry_run, league_id=lg)
        if added > 0 and persistence.is_hf_active and target_path.exists():
            persistence.push_file(target_path, f"Sync {lg} CEV/Cup records ({added} updates)")


if __name__ == "__main__":
    main()
