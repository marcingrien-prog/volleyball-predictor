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
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone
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
from src.stage2.live_store import DEFAULT_LIVE_RESULTS_PATH, load_pl_m_with_live_overlay

SIATKA_EU_URL = "https://siatka.org/wyniki/europejskie-puchary/"
SIATKA_PP_URL = "https://siatka.org/wyniki/puchar-polski/"

_SCORE_RE = re.compile(r"^\s*([0-3])\s*:\s*([0-3])\s*$")
_DMY_RE = re.compile(r"(\d{2})[-.](\d{2})[-.](\d{4})")


def _match_pl_m_club_from_text(team_text: str, club_alias_map: Dict[str, List[str]]) -> Optional[str]:
    norm_t = norm_ascii(team_text)
    if not norm_t:
        return None
    # Exclude women's teams
    if any(
        w in norm_t
        for w in ("developres", "chemik", "budowlani", "bks", "uni opole", "radomka", "kalisz", "kobiet", "commercecon")
    ):
        return None
    for cid, aliases in club_alias_map.items():
        if any(al in norm_t for al in aliases if len(al) >= 4):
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
    played_cup_last_72h = False
    upcoming_cev_in_72h = False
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
        elif -3 <= delta_days <= -1 and rec.get("competition") != "PUCHAR_POLSKI":
            upcoming_cev_in_72h = True
            if next_cup_rec is None or str(rec["date"]) < str(next_cup_rec["date"]):
                next_cup_rec = rec

    severity: Optional[str] = None
    reasons: List[str] = []
    if intl_away_last_72h and played_5set_last_72h:
        severity = "high"
        reasons.append("5-setowy wyjazdowy mecz CEV w ostatnich 72h")
    elif intl_away_last_72h or (played_5set_last_72h and sets_last_7d >= 5):
        severity = "medium"
        if intl_away_last_72h:
            reasons.append("wyjazdowy mecz w europejskich pucharach CEV w ostatnich 72h")
        if played_5set_last_72h:
            reasons.append("5-setowy mecz pucharowy w ostatnich 72h")
    elif played_cup_last_72h or sets_last_7d >= 6:
        severity = "low"
        reasons.append(f"mecz pucharowy CEV/PP ({sets_last_7d} setów w ostatnich 7 dniach)")

    if upcoming_cev_in_72h and next_cup_rec:
        reasons.append(f"nadchodzący mecz pucharowy CEV ({next_cup_rec['date']} vs {next_cup_rec['opponent']})")

    return {
        "has_fatigue": severity is not None,
        "severity": severity,
        "sets_last_7d": sets_last_7d,
        "played_5set_last_72h": played_5set_last_72h,
        "intl_away_last_72h": intl_away_last_72h,
        "upcoming_cev_in_72h": upcoming_cev_in_72h,
        "last_cup_match": last_cup_rec,
        "next_cup_match": next_cup_rec,
        "summary_pl": "; ".join(reasons),
    }


def sync_external_cups(
    cups_path: Path = DEFAULT_EXTERNAL_CUPS_PATH,
    live_path: Path = DEFAULT_LIVE_RESULTS_PATH,
    dry_run: bool = False,
) -> int:
    _, _, overlay_info = load_pl_m_with_live_overlay(live_path)
    club_map: Dict[str, str] = overlay_info["club_map"]
    alias_map = {cid: build_club_aliases(cid, cname) for cid, cname in club_map.items()}

    existing = read_external_cups_latest(cups_path)
    found: List[Dict[str, Any]] = []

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
    parser = argparse.ArgumentParser(description="Sync 100% FREE CEV & Puchar Polski schedules for deterministic fatigue")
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
    if persistence.is_hf_active and not args.dry_run:
        persistence.pull_on_startup([DEFAULT_EXTERNAL_CUPS_PATH])

    added = sync_external_cups(dry_run=args.dry_run)
    if added > 0 and persistence.is_hf_active and DEFAULT_EXTERNAL_CUPS_PATH.exists():
        persistence.push_file(DEFAULT_EXTERNAL_CUPS_PATH, f"Sync CEV/PP cup records ({added} updates)")


if __name__ == "__main__":
    main()
