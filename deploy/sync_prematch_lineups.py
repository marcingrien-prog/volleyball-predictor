r"""
100% FREE Official Pre-Whistle Lineup Diff Scraper (`T-75..T-18 min`) for PlusLiga 2026-27.

Fetches `https://www.plusliga.pl/games/action/show/id/{gid}.html` before kickoff, parses
the official matchday roster tables (`[jersey, player_name, position]`) and venue metadata,
and deterministically compares the official 12–14 player matchday protocol against each club's
live 2026-27 active roster & star rankings (`data_live/live_pms_pl_m_2026_27.jsonl`).

ZERO LLM HALLUCINATION GUARD:
  - Only flags missing key players when `11 <= protocol_size <= 14` (true matchday cut, NOT full
    15+ squad listing) AND the club has >= 8 indexed players in `live_pms_pl_m_2026_27.jsonl`.
  - Feeds verified absences directly into `PreMatchShockAdjuster` via `AiExtractedFactor` (`lambda_hard`).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.runtime_paths import ensure_portable_project_root

ensure_portable_project_root()

from app.ai_guardrails import compute_kickoff_utc, norm_ascii
from app.external_data_store import (
    DEFAULT_LIVE_PMS_PATH,
    DEFAULT_PREMATCH_LINEUPS_PATH,
    append_prematch_lineup,
    read_live_pms_latest,
    read_prematch_lineups_latest,
)
from app.persistence import LivePersistenceSync
from deploy.sync_plusliga_live import (
    MATCH_PAGE_URL,
    _SimpleTableParser,
    compute_missed_recent_matches,
    fetch_html,
    fetch_player_profile,
)
from src.stage2.live_store import DEFAULT_LIVE_RESULTS_PATH, load_pl_m_with_live_overlay

_POS_KEYWORDS = ("rozgrywajacy", "atakujacy", "przyjmujacy", "srodkowy", "libero")

# Expected normal home cities for PL_M 2026-27 clubs (for displaced-home venue detection)
CLUB_HOME_CITIES: Dict[str, Tuple[str, ...]] = {
    "pl_m_luk_lublin": ("lublin",),
    "pl_m_warta_zawiercie": ("zawiercie", "sosnowiec"),
    "pl_m_projekt_warszawa": ("warszawa",),
    "pl_m_asseco_resovia_rzeszow": ("rzeszow",),
    "pl_m_zaksa_kedzierzyn_kozle": ("kedzierzyn",),
    "pl_m_gks_katowice": ("katowice",),
    "pl_m_skra_belchatow": ("belchatow",),
    "pl_m_trefl_gdansk": ("gdansk", "sopot"),
    "pl_m_slepsk_suwalki": ("suwalki",),
    "pl_m_azs_olsztyn": ("olsztyn", "ilawa"),
    "pl_m_barkom_kazany_lwow": ("jastrzebie", "wielun", "tarnow", "elblag"),
    "pl_m_norwid_czestochowa": ("czestochowa",),
    "pl_m_chks_chelm": ("chelm",),
    "pl_m_cuprum_stilon_gorzow": ("gorzow",),
}


def parse_match_page_rosters_and_venue(html: str) -> Dict[str, Any]:
    """Extract team roster tables ([jersey, name, position]) and venue metadata from match page HTML."""
    parser = _SimpleTableParser()
    parser.feed(html)

    rosters: List[List[Dict[str, str]]] = []
    venue_name = ""
    venue_city = ""

    for tbl in parser.tables:
        # Check if this table is a player roster table: rows of [digits, player_name, position]
        roster_rows: List[Dict[str, str]] = []
        for row in tbl:
            if len(row) >= 3 and row[0].strip().isdigit():
                pos_n = norm_ascii(row[2])
                if any(pk in pos_n for pk in _POS_KEYWORDS):
                    roster_rows.append(
                        {
                            "jersey": row[0].strip(),
                            "name": row[1].strip(),
                            "norm_name": norm_ascii(row[1].strip()),
                            "position_pl": row[2].strip(),
                        }
                    )
        if len(roster_rows) >= 8:
            rosters.append(roster_rows)
            continue

        for row in tbl:
            if len(row) >= 2:
                k = row[0].strip().lower()
                v = row[1].strip()
                if k == "nazwa:" and v:
                    venue_name = v
                elif k == "miasto:" and v:
                    venue_city = v

    home_roster = rosters[0] if len(rosters) >= 1 else []
    away_roster = rosters[1] if len(rosters) >= 2 else []
    return {
        "home_roster": home_roster,
        "away_roster": away_roster,
        "venue_name": venue_name,
        "venue_city": venue_city,
    }


def _name_in_roster(target_norm: str, roster_norms: List[str]) -> bool:
    t_tokens = [t for t in target_norm.split() if len(t) >= 3]
    if not t_tokens:
        return True
    for rn in roster_norms:
        if target_norm == rn or target_norm in rn or rn in target_norm:
            return True
        r_tokens = set(rn.split())
        if len(t_tokens) >= 2 and all(t in r_tokens for t in t_tokens[:2]):
            return True
        # Match surname + first initial or full surname if distinctive (>=5 chars)
        if t_tokens[-1] in r_tokens and (len(t_tokens) == 1 or t_tokens[0] in r_tokens):
            return True
    return False


def diff_protocol_against_live_pms(
    *,
    club_id: str,
    protocol_roster: List[Dict[str, str]],
    live_pms_by_key: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compare official matchday roster against club's live 2026-27 key players.
    Strict anti-false-positive rule: only emits missing stars when `11 <= len(protocol) <= 14`.
    """
    n_prot = len(protocol_roster)
    if n_prot == 0:
        return {"protocol_status": "pending", "protocol_size": 0, "missing_key_players": []}
    if n_prot > 18:
        return {"protocol_status": "full_squad_pre_cut", "protocol_size": n_prot, "missing_key_players": []}
    if n_prot < 11:
        return {"protocol_status": "incomplete_table", "protocol_size": n_prot, "missing_key_players": []}

    is_extended_pre_cut = n_prot > 14
    club_players = [r for r in live_pms_by_key.values() if r.get("club_id") == club_id]
    if len(club_players) < 8:
        return {
            "protocol_status": "full_squad_pre_cut" if is_extended_pre_cut else "protocol_14_no_pms_baseline",
            "protocol_size": n_prot,
            "missing_key_players": [],
        }

    prot_norms = [p["norm_name"] for p in protocol_roster]
    pos_vals = [norm_ascii(str(p.get("position_pl") or "")) for p in protocol_roster]
    has_pos_info = any(bool(v) for v in pos_vals)
    setters_cnt = sum(1 for v in pos_vals if "rozgrywajacy" in v)
    liberos_cnt = sum(1 for v in pos_vals if "libero" in v)

    missing_keys: List[Dict[str, Any]] = []
    for cp in club_players:
        sc = cp.get("score_rank")
        mvp = cp.get("mvp_rank")
        pos_n = norm_ascii(str(cp.get("position_pl") or ""))
        if is_extended_pre_cut:
            # Stage-11 U3 fix: even in a 15-18 travel list, a Top-30 star omitted from the list cannot play!
            is_key = (
                (isinstance(sc, int) and sc <= 30)
                or (isinstance(mvp, int) and mvp <= 25)
                or ("rozgrywajacy" in pos_n and isinstance(mvp, int) and mvp <= 45)
            )
        else:
            is_key = (
                (isinstance(sc, int) and sc <= 55)
                or (isinstance(mvp, int) and mvp <= 45)
                or ("rozgrywajacy" in pos_n and isinstance(mvp, int) and mvp <= 75)
            )
        if not is_key:
            continue
        p_norm = norm_ascii(str(cp.get("player_name") or cp.get("player_norm") or ""))
        if not _name_in_roster(p_norm, prot_norms):
            missing_keys.append(
                {
                    "player_id": cp.get("player_id"),
                    "player_name": cp.get("player_name"),
                    "position_pl": cp.get("position_pl", ""),
                    "score_rank": sc,
                    "mvp_rank": mvp,
                    "missed_recent_matches": int(cp.get("missed_recent_matches") or 0),
                    "confirmation_hint": "doubtful" if is_extended_pre_cut else "confirmed",
                }
            )

    if is_extended_pre_cut:
        missing_keys.sort(key=lambda x: min(x.get("score_rank") or 999, x.get("mvp_rank") or 999))
        return {
            "protocol_status": "full_squad_pre_cut",
            "protocol_size": n_prot,
            "missing_key_players": [],
            "extended_missing_stars": missing_keys[:3],
        }

    # Sort most impactful missing stars first
    missing_keys.sort(key=lambda x: min(x.get("score_rank") or 999, x.get("mvp_rank") or 999))
    crisis_flags: List[str] = []
    if n_prot <= 12:
        crisis_flags.append(f"SHORT_PROTOCOL({n_prot})")
    if has_pos_info and setters_cnt <= 1:
        crisis_flags.append(f"SINGLE_SETTER_PROTOCOL({setters_cnt})")
    if has_pos_info and liberos_cnt == 0:
        crisis_flags.append("NO_LIBERO_PROTOCOL")
    if len(missing_keys) >= 2:
        crisis_flags.append(f"MULTI_STAR_MISSING({len(missing_keys)})")

    return {
        "protocol_status": "protocol_14",
        "protocol_size": n_prot,
        "setters_count": setters_cnt if has_pos_info else None,
        "liberos_count": liberos_cnt if has_pos_info else None,
        "positional_crisis_flags": crisis_flags,
        "missing_key_players": missing_keys[:3],
    }


def check_match_prematch_lineup(
    *,
    match_id: str,
    home_club_id: str,
    away_club_id: str,
    match_date: str,
    match_time: str,
    live_pms_by_key: Dict[str, Dict[str, Any]],
    now_utc: Optional[datetime] = None,
    club_opps_chrono: Optional[Dict[str, List[str]]] = None,
    club_map: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    """Fetch match page, parse rosters & venue, and compute deterministic protocol diff + injury freshness."""
    m_gid = re.search(r"_(\d+)$", str(match_id))
    if not m_gid:
        return None
    gid = m_gid.group(1)
    url = MATCH_PAGE_URL.format(gid=gid)
    try:
        html = fetch_html(url, timeout=15)
    except Exception:
        return None

    parsed = parse_match_page_rosters_and_venue(html)
    h_diff = diff_protocol_against_live_pms(
        club_id=home_club_id,
        protocol_roster=parsed["home_roster"],
        live_pms_by_key=live_pms_by_key,
    )
    a_diff = diff_protocol_against_live_pms(
        club_id=away_club_id,
        protocol_roster=parsed["away_roster"],
        live_pms_by_key=live_pms_by_key,
    )

    # Live real-time injury freshness check (0-3 requests total) so chronic injuries are NEVER double-counted
    all_missing = (
        [(home_club_id, mp) for mp in h_diff["missing_key_players"]]
        + [(home_club_id, mp) for mp in (h_diff.get("extended_missing_stars") or [])]
        + [(away_club_id, mp) for mp in a_diff["missing_key_players"]]
        + [(away_club_id, mp) for mp in (a_diff.get("extended_missing_stars") or [])]
    )
    if all_missing:
        if club_opps_chrono is None or club_map is None:
            try:
                played_df, _, overlay_info = load_pl_m_with_live_overlay(DEFAULT_LIVE_RESULTS_PATH)
                club_map = overlay_info["club_map"]
                club_opps_chrono = {}
                p26 = played_df.loc[played_df["season"] == "2026-27"].sort_values(["date", "match_id"])
                for r in p26.itertuples(index=False):
                    hc, ac = str(r.home_club_id), str(r.away_club_id)
                    club_opps_chrono.setdefault(hc, []).append(ac)
                    club_opps_chrono.setdefault(ac, []).append(hc)
            except Exception:
                club_opps_chrono = {}
                club_map = {}

        for cid, mp in all_missing:
            pid = str(mp.get("player_id") or "").strip()
            if pid.isdigit() and club_opps_chrono and club_map and cid in club_opps_chrono:
                prof = fetch_player_profile(pid, timeout=10)
                if prof:
                    if prof.get("position_pl") and not mp.get("position_pl"):
                        mp["position_pl"] = prof["position_pl"]
                    mp["missed_recent_matches"] = compute_missed_recent_matches(
                        club_id=cid,
                        club_played_opponents_chrono=club_opps_chrono[cid],
                        played_matches_chrono=prof.get("played_matches_chrono") or [],
                        club_map=club_map,
                    )

    # Displaced home venue detection
    v_city = norm_ascii(parsed["venue_city"])
    expected_cities = CLUB_HOME_CITIES.get(home_club_id, ())
    is_displaced_venue = bool(
        v_city
        and expected_cities
        and not any(ec in v_city for ec in expected_cities)
        and home_club_id != "pl_m_barkom_kazany_lwow"
    )

    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    kickoff_utc, _ = compute_kickoff_utc(match_date, match_time)
    mins_to_ko = round((kickoff_utc - now).total_seconds() / 60.0, 1)

    return {
        "match_id": match_id,
        "gid": gid,
        "source_url": url,
        "checked_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mins_to_kickoff": mins_to_ko,
        "home_club_id": home_club_id,
        "away_club_id": away_club_id,
        "home_protocol_status": h_diff["protocol_status"],
        "home_protocol_size": h_diff["protocol_size"],
        "home_positional_crisis_flags": h_diff.get("positional_crisis_flags") or [],
        "home_missing_key_players": h_diff["missing_key_players"],
        "home_extended_missing_stars": h_diff.get("extended_missing_stars") or [],
        "away_protocol_status": a_diff["protocol_status"],
        "away_protocol_size": a_diff["protocol_size"],
        "away_positional_crisis_flags": a_diff.get("positional_crisis_flags") or [],
        "away_missing_key_players": a_diff["missing_key_players"],
        "away_extended_missing_stars": a_diff.get("extended_missing_stars") or [],
        "venue_name": parsed["venue_name"],
        "venue_city": parsed["venue_city"],
        "is_displaced_venue": is_displaced_venue,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-whistle official 14-player protocol diff for PlusLiga 2026-27")
    parser.add_argument("--match-id", default="", help="Optional single match_id to inspect")
    parser.add_argument("--window-min-before", type=float, default=18.0)
    parser.add_argument("--window-max-before", type=float, default=90.0)
    parser.add_argument("--all-today", action="store_true", help="Inspect all matches scheduled today regardless of window")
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
        persistence.pull_on_startup(
            [DEFAULT_LIVE_RESULTS_PATH, DEFAULT_LIVE_PMS_PATH, DEFAULT_PREMATCH_LINEUPS_PATH]
        )

    _, sched, _ = load_pl_m_with_live_overlay(DEFAULT_LIVE_RESULTS_PATH)
    live_pms = read_live_pms_latest(DEFAULT_LIVE_PMS_PATH)
    now = datetime.now(timezone.utc)
    today_iso = now.strftime("%Y-%m-%d")

    targets = []
    for r in sched.itertuples(index=False):
        mid = str(r.match_id)
        if args.match_id and mid != args.match_id.strip():
            continue
        t_raw = getattr(r, "time", "")
        t_str = "" if (t_raw is None or str(t_raw).lower() == "nan") else str(t_raw).strip()
        kickoff_utc, _ = compute_kickoff_utc(str(r.date), t_str)
        mins_left = (kickoff_utc - now).total_seconds() / 60.0
        if args.match_id:
            targets.append((mid, str(r.home_club_id), str(r.away_club_id), str(r.date), t_str))
        elif args.all_today and str(r.date) == today_iso:
            targets.append((mid, str(r.home_club_id), str(r.away_club_id), str(r.date), t_str))
        elif args.window_min_before <= mins_left <= args.window_max_before:
            targets.append((mid, str(r.home_club_id), str(r.away_club_id), str(r.date), t_str))

    print(f"[LINEUP-DIFF] Mecze w oknie przedmeczowym: {len(targets)} (PMS 2026-27={len(live_pms)} graczy)")
    updated = 0
    for mid, h_cid, a_cid, dt, tm in targets:
        rec = check_match_prematch_lineup(
            match_id=mid,
            home_club_id=h_cid,
            away_club_id=a_cid,
            match_date=dt,
            match_time=tm,
            live_pms_by_key=live_pms,
            now_utc=now,
        )
        if not rec:
            continue
        print(
            f"  -> {mid} (T-{rec['mins_to_kickoff']}m): "
            f"H={rec['home_protocol_status']}({rec['home_protocol_size']}, miss={len(rec['home_missing_key_players'])}) | "
            f"A={rec['away_protocol_status']}({rec['away_protocol_size']}, miss={len(rec['away_missing_key_players'])}) | "
            f"venue={rec['venue_city']} (displaced={rec['is_displaced_venue']})"
        )
        if not args.dry_run:
            append_prematch_lineup(rec, DEFAULT_PREMATCH_LINEUPS_PATH)
            updated += 1

    if updated > 0 and persistence.is_hf_active and DEFAULT_PREMATCH_LINEUPS_PATH.exists():
        persistence.push_file(DEFAULT_PREMATCH_LINEUPS_PATH, f"Pre-whistle lineup diff ({updated} matches)")


if __name__ == "__main__":
    main()
