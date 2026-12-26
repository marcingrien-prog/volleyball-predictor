r"""
Automated PlusLiga 2026-27 Live Results Sync + Set-Scores Backfill + Live 2026-27 Rosters/PMS +
Glicko-2 Re-Run + HF Static PWA Publisher (100% FREE / 0,00 PLN).

Safely fetches finished matches from `plusliga.pl` (tour 53 = 2026-27), validates strict Bo5
physics (`parse_and_validate_bo5_sets`), ignores in-progress matches (e.g. `1:0`, `2:1`),
detects walkovers (`25:0, 25:0, 25:0` -> excluded from Glicko-2), detects rescheduled dates &
kickoff time updates, auto-discovers spring 2027 Play-Off matches (`PL_M_2026-27_PO_*`),
optionally backfills missing `set_scores` & live 2026-27 club rosters/player rankings into
`data_live/` (NEVER mutating `data_clean/`), runs the ~0.6s stateless Stage 3 re-run, backs up
all `data_live/` files to the private HF Dataset, and republishes the 0-PLN 24/7 Static PWA.

Usage:
  # Safe preview (no writes, no upload):
  .\.venv\Scripts\python.exe deploy\sync_plusliga_live.py --dry-run

  # One-time backfill of 62 missing 2026-27 set_scores + 14 club rosters/PMS + publish:
  .\.venv\Scripts\python.exe deploy\sync_plusliga_live.py --backfill-2026-27 --force-publish `
      --space-repo Stopiszon/plusliga-predictor `
      --dataset-repo Stopiszon/plusliga-live-data
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ai_insights_store import DEFAULT_AI_CALIBRATION_STATE_PATH, DEFAULT_AI_INSIGHTS_PATH
from app.external_data_store import (
    DEFAULT_EXTERNAL_CUPS_PATH,
    DEFAULT_LIVE_PMS_PATH,
    DEFAULT_PREMATCH_LINEUPS_PATH,
    DEFAULT_SET_SCORES_BACKFILL_PATH,
    DEFAULT_TEAM_STATS_PATH,
    all_external_live_paths,
    append_live_pms_records,
    append_set_scores_backfill,
    append_team_stats_records,
    read_set_scores_backfill,
)
from app.persistence import LivePersistenceSync
from app.runtime_paths import ensure_portable_project_root

ensure_portable_project_root()

from deploy.deploy_hf_static import build_static_bundle
from src.stage2.it_live_store import DEFAULT_IT_LIVE_RESULTS_PATH
from src.stage2.live_store import (
    DEFAULT_LIVE_RESULTS_PATH,
    _norm_ascii,
    append_live_result,
    load_pl_m_with_live_overlay,
    parse_and_validate_bo5_sets,
    resolve_pl_m_club,
)
from src.stage2.women_live_store import DEFAULT_IT_W_LIVE_RESULTS_PATH, DEFAULT_PL_W_LIVE_RESULTS_PATH
from src.stage2.live_update import LIVE_OUTPUT_DIR, STAGE3_DIR, run_pl_m_live_update

TOUR_URLS = (
    "https://www.plusliga.pl/games/tour/53/nocookies/1.html",
    "https://www.plusliga.pl/games/tour/53.html",
)
MATCH_PAGE_URL = "https://www.plusliga.pl/games/action/show/id/{gid}.html"
PLAYER_PAGE_URL = "https://www.plusliga.pl/players/id/{pid}.html"
TEAMS_TOUR_URL = "https://www.plusliga.pl/teams/tour/53.html"
STATS_PLAYERS_URL = "https://www.plusliga.pl/statsPlayers.html"
STATS_TEAMS_URL = "https://www.plusliga.pl/statsTeams/type/teamsTable.html"

PL_MONTHS = {
    "sty": "01", "lut": "02", "mar": "03", "kwi": "04",
    "maj": "05", "cze": "06", "lip": "07", "sie": "08",
    "wrz": "09", "paź": "10", "paz": "10", "lis": "11", "gru": "12",
}


class _SimpleTableParser(HTMLParser):
    """Zero-dependency HTML table extractor."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: List[List[List[str]]] = []
        self._depth = 0
        self._in_row = False
        self._in_cell = False
        self._cur_table: Optional[List[List[str]]] = None
        self._cur_row: Optional[List[str]] = None
        self._cur_cell: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag == "table":
            self._depth += 1
            if self._depth == 1:
                self._cur_table = []
        elif tag == "tr" and self._depth == 1:
            self._in_row = True
            self._cur_row = []
        elif tag in ("td", "th") and self._in_row and self._depth == 1:
            self._in_cell = True
            self._cur_cell = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cur_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._in_cell:
            self._in_cell = False
            if self._cur_row is not None:
                self._cur_row.append(" ".join("".join(self._cur_cell).split()))
        elif tag == "tr" and self._in_row:
            self._in_row = False
            if self._cur_table is not None and self._cur_row and any(self._cur_row):
                self._cur_table.append(self._cur_row)
        elif tag == "table" and self._depth > 0:
            self._depth -= 1
            if self._depth == 0 and self._cur_table is not None:
                self.tables.append(self._cur_table)
                self._cur_table = None


def fetch_html(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept-Language": "pl-PL,pl;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def _parse_int(val: str) -> Optional[int]:
    v = str(val or "").strip()
    if v in ("", "···", "-", "null"):
        return None
    try:
        return int(v)
    except ValueError:
        return None


def parse_pl_date(date_str: str, season: str = "2026-27") -> Tuple[Optional[str], Optional[str]]:
    s = str(date_str or "").strip().lower()
    m_dot = re.search(r"(\d{2})\.(\d{2})\.(\d{4})(?:,?\s*(\d{2}:\d{2}))?", s)
    if m_dot:
        return f"{m_dot.group(3)}-{m_dot.group(2)}-{m_dot.group(1)}", m_dot.group(4)
    m_txt = re.search(r"(\d{1,2})\s+([a-złąćęłńóśźż]+)(?:\s+(\d{4}))?(?:,\s*(\d{2}:\d{2}))?", s)
    if m_txt:
        day = int(m_txt.group(1))
        mon = PL_MONTHS.get(m_txt.group(2)[:3])
        if mon:
            y_start = int(season[:4])
            year = int(m_txt.group(3)) if m_txt.group(3) else (y_start if int(mon) >= 8 else y_start + 1)
            return f"{year:04d}-{mon}-{day:02d}", m_txt.group(4)
    return None, None


def _extract_set_scores_from_tags(tags: Dict[str, str]) -> List[str]:
    sets: List[str] = []
    for s_num in range(1, 6):
        pa = _parse_int(tags.get(f"set{s_num}pointsTeamA", ""))
        pb = _parse_int(tags.get(f"set{s_num}pointsTeamB", ""))
        if pa is not None and pb is not None and (pa > 0 or pb > 0):
            sets.append(f"{pa}:{pb}")
    return sets


def parse_tour_html(html: str, season: str = "2026-27") -> List[Dict[str, Any]]:
    """Parse all match cards from PlusLiga tour 53 HTML."""
    slider_sets: Dict[str, List[str]] = {}
    for block in re.split(r'(?=<div[^>]+data-game-id="\d+")', html):
        m_id = re.search(r'<div[^>]+data-game-id="(\d+)"', block)
        if not m_id:
            continue
        gid = m_id.group(1)
        tags = dict(re.findall(r'data-synced-games-content="([^"]+)"[^>]*>\s*([^<]*?)\s*<', block))
        sets = _extract_set_scores_from_tags(tags)
        if sets:
            slider_sets[gid] = sets

    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for block in re.split(r'(?=<section[^>]+data-game-id="\d+")', html):
        m_id = re.search(r'<section[^>]+data-game-id="(\d+)"', block)
        if not m_id:
            continue
        gid = m_id.group(1)
        if gid in seen:
            continue
        seen.add(gid)

        m_left = re.search(r'<div[^>]+class="[^"]*game-team left[^"]*"[^>]*>\s*([^<]+?)\s*</div>', block)
        m_right = re.search(r'<div[^>]+class="[^"]*game-team right[^"]*"[^>]*>\s*([^<]+?)\s*</div>', block)
        if not m_left or not m_right:
            continue

        m_date_div = re.search(r'<div class="game-date">(.*?)</div>', block, re.S)
        date_raw = ""
        if m_date_div:
            spans = re.findall(r'<span[^>]*>\s*([^<]*?)\s*</span>', m_date_div.group(1))
            if spans:
                date_raw = unescape(spans[0].strip())
        iso_date, time_str = parse_pl_date(date_raw, season)

        tags = dict(re.findall(r'data-synced-games-content="([^"]+)"[^>]*>\s*([^<]*?)\s*<', block))
        hs = _parse_int(tags.get("setsTeamA", ""))
        as_ = _parse_int(tags.get("setsTeamB", ""))

        out.append(
            {
                "gid": gid,
                "match_id": f"PL_M_{season}_{gid}",
                "date": iso_date,
                "time": time_str,
                "home_team": unescape(m_left.group(1).strip()),
                "away_team": unescape(m_right.group(1).strip()),
                "home_sets": hs,
                "away_sets": as_,
                "set_scores": slider_sets.get(gid, []),
            }
        )
    return out


def fetch_match_details(gid: str) -> Dict[str, Any]:
    """Fetch exact small set scores, venue/city, phase, and MVP from individual match page."""
    try:
        html = fetch_html(MATCH_PAGE_URL.format(gid=gid), timeout=15)
        tags = dict(re.findall(r'data-synced-games-content="([^"]+)"[^>]*>\s*([^<]*?)\s*<', html))
        set_scores = _extract_set_scores_from_tags(tags)

        parser = _SimpleTableParser()
        parser.feed(html)
        venue_name = ""
        venue_city = ""
        mvp = ""
        phase = ""

        for tbl in parser.tables:
            for row in tbl:
                if len(row) >= 2:
                    k = row[0].strip().lower()
                    v = row[1].strip()
                    if k == "nazwa:" and v:
                        venue_name = v
                    elif k == "miasto:" and v:
                        venue_city = v
                    elif k == "mvp:" and v:
                        mvp = v
                    elif k == "faza:" and v:
                        phase = v
            # Fallback set scores from table if synced tags missed any
            if not set_scores and tbl and len(tbl[0]) >= 3 and tbl[0][0].lower() == "set":
                parsed_tbl_sets: List[str] = []
                for row in tbl[1:]:
                    if len(row) >= 3 and row[0].isdigit():
                        m_pts = re.match(r"(\d{1,2})\s*:\s*(\d{1,2})", row[2])
                        if m_pts:
                            parsed_tbl_sets.append(f"{m_pts.group(1)}:{m_pts.group(2)}")
                if parsed_tbl_sets:
                    set_scores = parsed_tbl_sets

        return {
            "set_scores": set_scores,
            "venue_name": venue_name,
            "venue_city": venue_city,
            "mvp": mvp,
            "phase": phase,
        }
    except Exception:
        return {"set_scores": [], "venue_name": "", "venue_city": "", "mvp": "", "phase": ""}


def fetch_match_set_scores(gid: str) -> List[str]:
    """Fetch exact small set points (e.g. ['21:25','24:26','17:25']) from individual match page."""
    return list(fetch_match_details(gid).get("set_scores") or [])


def is_walkover_sets(set_scores: List[str]) -> bool:
    """Detect technical walkover (three 25:0 or 0:25 sets) so Glicko-2 is never poisoned."""
    if len(set_scores) != 3:
        return False
    return all(s.strip() in ("25:0", "0:25") for s in set_scores)


def _clean_time_str(val: Any) -> str:
    s = str(val or "").strip()
    return "" if s.lower() in ("nan", "none", "nat") else s


def discover_live_updates(
    tour_matches: List[Dict[str, Any]],
    live_path: Path = DEFAULT_LIVE_RESULTS_PATH,
    fetch_details: bool = True,
) -> List[Dict[str, Any]]:
    """
    Compare parsed tour matches against current played & scheduled state (`matches_clean` + `live_path`)
    and return validated records ready to append via `append_live_result()`.
    Also detects kickoff `time` updates and newly announced spring 2027 Play-Off fixtures (`PL_M_2026-27_PO_*`).
    """
    played, sched, overlay_info = load_pl_m_with_live_overlay(live_path)
    club_map: Dict[str, str] = overlay_info["club_map"]
    played_ids = set(played.loc[played["season"] == "2026-27", "match_id"].astype(str).tolist())
    sched_by_id = {str(r["match_id"]): r for r in sched.to_dict(orient="records")}

    records_to_add: List[Dict[str, Any]] = []
    for m in tour_matches:
        mid = m["match_id"]
        po_mid = f"PL_M_2026-27_PO_{m['gid']}"
        hs = m["home_sets"]
        as_ = m["away_sets"]

        # Known scheduled fixture
        if mid in sched_by_id or po_mid in sched_by_id:
            target_mid = mid if mid in sched_by_id else po_mid
            srow = sched_by_id[target_mid]

            # Finished Bo5 match? (Ignore in-progress scores like 1:0, 2:1, 2:2!)
            if hs is not None and as_ is not None and max(hs, as_) == 3 and min(hs, as_) in (0, 1, 2):
                set_scores = list(m["set_scores"] or [])
                venue_name = ""
                venue_city = ""
                if (len(set_scores) != (hs + as_)) and fetch_details:
                    det = fetch_match_details(m["gid"])
                    set_scores = det["set_scores"]
                    venue_name = det["venue_name"]
                    venue_city = det["venue_city"]

                if set_scores and is_walkover_sets(set_scores):
                    records_to_add.append(
                        {
                            "match_id": target_mid,
                            "status": "walkover",
                            "date": m["date"] or str(srow["date"]),
                            "source": "plusliga.pl/auto_sync",
                        }
                    )
                    continue

                valid_sets: Optional[List[str]] = None
                if set_scores:
                    try:
                        parse_and_validate_bo5_sets(hs, as_, set_scores)
                        valid_sets = set_scores
                    except ValueError:
                        valid_sets = None

                rec: Dict[str, Any] = {
                    "match_id": target_mid,
                    "status": "played",
                    "date": m["date"] or str(srow["date"]),
                    "home_sets": int(hs),
                    "away_sets": int(as_),
                    "source": "plusliga.pl/auto_sync",
                }
                if m.get("time"):
                    rec["time"] = str(m["time"]).strip()
                if valid_sets:
                    rec["set_scores"] = valid_sets
                if venue_name:
                    rec["venue_name"] = venue_name
                if venue_city:
                    rec["venue_city"] = venue_city
                records_to_add.append(rec)
                continue

            # Detect rescheduled date OR newly published kickoff time for an unplayed fixture
            old_date = str(srow["date"])
            old_time = _clean_time_str(srow.get("time"))
            new_date = str(m["date"] or old_date)
            new_time = _clean_time_str(m.get("time"))

            date_changed = bool(m["date"] and new_date != old_date)
            time_changed = bool(new_time and new_time != old_time)
            if date_changed or time_changed:
                rec_resched: Dict[str, Any] = {
                    "match_id": target_mid,
                    "status": "rescheduled",
                    "rescheduled_date": new_date,
                    "source": "plusliga.pl/auto_sync",
                }
                if new_time:
                    rec_resched["time"] = new_time
                records_to_add.append(rec_resched)
            continue

        # Already played? Skip
        if mid in played_ids or po_mid in played_ids:
            continue

        # Newly announced spring 2027 Play-Off match (date >= 2026-12-12, both clubs in PL_M 2026-27)
        if m.get("date") and str(m["date"]) >= "2027-03-01":
            try:
                h_cid = resolve_pl_m_club(m["home_team"], club_map)
                a_cid = resolve_pl_m_club(m["away_team"], club_map)
            except ValueError:
                continue
            if h_cid == a_cid:
                continue
            if hs is not None and as_ is not None and max(hs, as_) == 3 and min(hs, as_) in (0, 1, 2):
                set_scores = list(m["set_scores"] or [])
                if len(set_scores) != (hs + as_) and fetch_details:
                    set_scores = fetch_match_set_scores(m["gid"])
                valid_sets = None
                if set_scores:
                    try:
                        parse_and_validate_bo5_sets(hs, as_, set_scores)
                        valid_sets = set_scores
                    except ValueError:
                        valid_sets = None
                rec_po: Dict[str, Any] = {
                    "match_id": po_mid,
                    "status": "played",
                    "date": str(m["date"]),
                    "home_club_id": h_cid,
                    "away_club_id": a_cid,
                    "home_sets": int(hs),
                    "away_sets": int(as_),
                    "phase": "Play-Off",
                    "source": "plusliga.pl/auto_sync_po",
                }
                if m.get("time"):
                    rec_po["time"] = str(m["time"]).strip()
                if valid_sets:
                    rec_po["set_scores"] = valid_sets
                records_to_add.append(rec_po)
            else:
                records_to_add.append(
                    {
                        "match_id": po_mid,
                        "status": "scheduled",
                        "date": str(m["date"]),
                        "time": m.get("time") or "",
                        "home_club_id": h_cid,
                        "away_club_id": a_cid,
                        "phase": "Play-Off",
                        "source": "plusliga.pl/auto_sync_po",
                    }
                )

    return records_to_add


def backfill_missing_2026_27_set_scores(
    live_path: Path = DEFAULT_LIVE_RESULTS_PATH,
    backfill_path: Path = DEFAULT_SET_SCORES_BACKFILL_PATH,
    max_workers: int = 6,
) -> int:
    """
    Backfill official `set_scores` & venue metadata for all played PL_M 2026-27 matches
    that currently have `set_scores_valid == False` into `data_live/live_set_scores_backfill_2026_27.jsonl`.
    NEVER modifies `data_clean/matches_clean.parquet`.
    """
    played, _, _ = load_pl_m_with_live_overlay(live_path, backfill_path=backfill_path)
    existing_bf = read_set_scores_backfill(backfill_path)
    s26 = played.loc[played["season"] == "2026-27"]
    missing = s26.loc[~s26["set_scores_valid"].fillna(False).astype(bool)]

    targets: List[Tuple[str, str, int, int, str]] = []
    for r in missing.itertuples(index=False):
        mid = str(r.match_id)
        if mid in existing_bf and existing_bf[mid].get("set_scores"):
            continue
        m_gid = re.search(r"_(\d+)$", mid)
        if not m_gid:
            continue
        targets.append((mid, m_gid.group(1), int(r.home_sets), int(r.away_sets), str(r.date)))

    if not targets:
        print("[BACKFILL] Wszystkie mecze PL_M 2026-27 mają już kompletne set_scores.")
        return 0

    print(f"[BACKFILL] Pobieranie brakujących set_scores dla {len(targets)} meczów PL_M 2026-27...")
    new_rows: List[Dict[str, Any]] = []

    def _job(item: Tuple[str, str, int, int, str]) -> Optional[Dict[str, Any]]:
        mid, gid, hs, as_, dt = item
        det = fetch_match_details(gid)
        sets = det.get("set_scores") or []
        if not sets:
            return None
        try:
            parse_and_validate_bo5_sets(hs, as_, sets)
        except ValueError:
            return None
        return {
            "match_id": mid,
            "gid": gid,
            "date": dt,
            "home_sets": hs,
            "away_sets": as_,
            "set_scores": sets,
            "venue_name": det.get("venue_name", ""),
            "venue_city": det.get("venue_city", ""),
            "mvp": det.get("mvp", ""),
            "source": "plusliga.pl/backfill_2026_27",
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_job, t) for t in targets]
        for f in as_completed(futs):
            res = f.result()
            if res:
                new_rows.append(res)

    new_rows.sort(key=lambda x: (x["date"], x["match_id"]))
    added = append_set_scores_backfill(new_rows, backfill_path)
    print(f"[BACKFILL] Zapisano {added}/{len(targets)} zweryfikowanych meczów z małymi punktami -> {backfill_path.name}")
    return added


def parse_player_profile_html(html: str) -> Dict[str, Any]:
    """
    Parse official `plusliga.pl/players/id/{pid}.html` (HTTP 200, zero Cloudflare):
      - `position_pl`: official Polish role from club-history table (`Pozycja` column)
      - `played_matches_chrono`: list of `(match_label, sets_played)` in chronological order for 2026-27
    """
    parser = _SimpleTableParser()
    parser.feed(html)

    position_pl = ""
    played_matches_chrono: List[Tuple[str, int]] = []
    pos_keywords = ("rozgrywajacy", "atakujacy", "przyjmujacy", "srodkowy", "libero")

    for tbl in parser.tables:
        if not tbl or len(tbl) < 2:
            continue
        hdr0 = [_norm_ascii(c) for c in tbl[0]]
        if not position_pl and "pozycja" in hdr0:
            pos_idx = hdr0.index("pozycja")
            best_pos = ""
            for row in tbl[1:]:
                if len(row) <= pos_idx:
                    continue
                cand = row[pos_idx].strip()
                if not cand:
                    continue
                if any(pk in _norm_ascii(cand) for pk in pos_keywords):
                    row_joined = " ".join(row)
                    if "2026" in row_joined or "2027" in row_joined:
                        best_pos = cand
                        break
                    if not best_pos:
                        best_pos = cand
            if best_pos:
                position_pl = best_pos
            continue

        # Match-by-match table (`tbl[3]`): row 1 header has "Rozegrane mecze" & "Sety"
        hdr1 = [_norm_ascii(c) for c in tbl[1]] if len(tbl) > 1 else []
        if "rozegrane mecze" in hdr1 and "sety" in hdr1 and len(tbl) >= 3:
            for row in tbl[2:]:
                if len(row) < 2:
                    continue
                lbl = row[0].strip()
                lbl_n = _norm_ascii(lbl)
                if (
                    not lbl
                    or lbl_n.startswith("lacznie")
                    or lbl_n.startswith("srednia")
                    or lbl_n.startswith("suma")
                    or lbl_n.startswith("razem")
                ):
                    continue
                m_sets = re.search(r"\d+", row[1].strip())
                sets_val = int(m_sets.group(0)) if m_sets else 0
                if sets_val > 0:
                    played_matches_chrono.append((lbl, sets_val))

    return {
        "position_pl": position_pl,
        "played_matches_chrono": played_matches_chrono,
    }


def _resolve_opponent_from_label(
    match_label: str,
    club_id: str,
    club_map: Dict[str, str],
) -> Optional[str]:
    """Extract opponent `club_id` from a plusliga player match-log label like 'Club A - Club B'."""
    parts = [p.strip() for p in re.split(r"\s*[-–]\s*", match_label, maxsplit=1) if p.strip()]
    if len(parts) < 2:
        # Handle tight hyphen without spaces like 'Asseco Resovia Rzeszów -NEONET Norwid'
        parts = [p.strip() for p in match_label.split("-", 1) if p.strip()]
    candidates: List[str] = []
    for part in parts:
        try:
            cid = resolve_pl_m_club(part, club_map)
            candidates.append(cid)
            continue
        except ValueError:
            pass
        norm_p = _norm_ascii(part)
        for cid, cname in club_map.items():
            nc = _norm_ascii(cname)
            if nc in norm_p or norm_p in nc:
                candidates.append(cid)
                break
        else:
            for alias, cid in (
                ("lublin", "pl_m_luk_lublin"),
                ("zawiercie", "pl_m_warta_zawiercie"),
                ("warszawa", "pl_m_projekt_warszawa"),
                ("rzeszow", "pl_m_asseco_resovia_rzeszow"),
                ("zaksa", "pl_m_zaksa_kedzierzyn_kozle"),
                ("kedzierzyn", "pl_m_zaksa_kedzierzyn_kozle"),
                ("katowice", "pl_m_gks_katowice"),
                ("belchatow", "pl_m_skra_belchatow"),
                ("gdansk", "pl_m_trefl_gdansk"),
                ("suwalki", "pl_m_slepsk_suwalki"),
                ("olsztyn", "pl_m_azs_olsztyn"),
                ("barkom", "pl_m_barkom_kazany_lwow"),
                ("norwid", "pl_m_norwid_czestochowa"),
                ("czestochowa", "pl_m_norwid_czestochowa"),
                ("chelm", "pl_m_chks_chelm"),
                ("gorzow", "pl_m_cuprum_stilon_gorzow"),
            ):
                if alias in norm_p:
                    candidates.append(cid)
                    break
    for cid in candidates:
        if cid != club_id:
            return cid
    return None


def compute_missed_recent_matches(
    *,
    club_id: str,
    club_played_opponents_chrono: List[str],
    played_matches_chrono: List[Tuple[str, int]],
    club_map: Dict[str, str],
) -> int:
    """
    Deterministically count how many consecutive recent 2026-27 club matches a player missed.
    `club_played_opponents_chrono` is the chronological list (oldest -> newest) of opponent
    `club_id`s played by `club_id` in 2026-27.
    """
    n_club = len(club_played_opponents_chrono)
    if n_club == 0:
        return 0
    if not played_matches_chrono:
        return n_club

    cursor = 0
    last_matched = -1
    for lbl, _sets in played_matches_chrono:
        opp_cid = _resolve_opponent_from_label(lbl, club_id, club_map)
        if not opp_cid:
            continue
        for idx in range(cursor, n_club):
            if club_played_opponents_chrono[idx] == opp_cid:
                last_matched = idx
                cursor = idx + 1
                break
    if last_matched < 0:
        return 0
    return max(0, (n_club - 1) - last_matched)


def fetch_player_profile(player_id: str, timeout: int = 12) -> Optional[Dict[str, Any]]:
    """Fetch and parse official `plusliga.pl/players/id/{pid}.html`."""
    pid = str(player_id or "").strip()
    if not pid.isdigit():
        return None
    try:
        html = fetch_html(PLAYER_PAGE_URL.format(pid=pid), timeout=timeout)
        return parse_player_profile_html(html)
    except Exception:
        return None


def sync_live_2026_27_rosters_and_pms(
    live_path: Path = DEFAULT_LIVE_RESULTS_PATH,
    pms_path: Path = DEFAULT_LIVE_PMS_PATH,
) -> int:
    """
    Fetch live 2026-27 club rosters (14 clubs from `/teams/tour/53.html`), active season
    player rankings (`/statsPlayers.html`), and official player positions + recent match
    attendance (`/players/id/{pid}.html`) into `data_live/live_pms_pl_m_2026_27.jsonl`.
    Used for Bayesian shrinkage player shock lookup & pre-whistle lineup diffing (0,00 PLN).
    """
    played_df, _, overlay_info = load_pl_m_with_live_overlay(live_path)
    club_map: Dict[str, str] = overlay_info["club_map"]

    # Chronological opponent list per club in 2026-27 for deterministic missed_recent_matches
    club_opps_chrono: Dict[str, List[str]] = {}
    p26 = played_df.loc[played_df["season"] == "2026-27"].sort_values(["date", "match_id"])
    for r in p26.itertuples(index=False):
        hc, ac = str(r.home_club_id), str(r.away_club_id)
        club_opps_chrono.setdefault(hc, []).append(ac)
        club_opps_chrono.setdefault(ac, []).append(hc)

    # 1. Fetch global season rankings from statsPlayers.html (1 request, ~0.4s)
    rank_by_norm: Dict[str, Dict[str, Any]] = {}
    try:
        sp_html = fetch_html(STATS_PLAYERS_URL, timeout=20)
        for card in re.findall(r'<article class="player-box player-box-ranks">(.*?)</article>', sp_html, re.S):
            m_name = re.search(r'<h3[^>]*>\s*<a[^>]+href="/statsPlayers/id/(\d+)\.html"[^>]*>(.*?)</a>', card, re.S)
            if not m_name:
                continue
            pid = m_name.group(1)
            full_name = unescape(re.sub(r"<[^>]+>", "", m_name.group(2)).strip())
            ranks: Dict[str, Optional[int]] = {}
            for cls_name, key in (
                ("mvp-rank", "mvp_rank"),
                ("score-rank", "score_rank"),
                ("spike-rank", "spike_rank"),
                ("block-rank", "block_rank"),
                ("serve-rank", "serve_rank"),
                ("receive-rank", "receive_rank"),
            ):
                m_r = re.search(rf'class="{cls_name}"[^>]*>\s*(\d+)\s*<', card)
                ranks[key] = int(m_r.group(1)) if m_r else None
            rank_by_norm[_norm_ascii(full_name)] = {"player_id": pid, "player_name": full_name, **ranks}
    except Exception as exc:
        print(f"[PMS] Ostrzezenie: nie udalo sie pobrac statsPlayers.html ({exc})")

    # 2. Fetch 14 club rosters from /teams/tour/53.html -> /teams/id/{id}/tour/53.html
    records: List[Dict[str, Any]] = []
    try:
        teams_html = fetch_html(TEAMS_TOUR_URL, timeout=20)
        team_links = sorted(set(re.findall(r'href="(/teams/id/\d+/tour/53(?:/nocookies/1)?\.html)"', teams_html)))
    except Exception as exc:
        print(f"[PMS] Ostrzezenie: nie udalo sie pobrac /teams/tour/53.html ({exc})")
        team_links = []

    def _fetch_team(rel_url: str) -> List[Dict[str, Any]]:
        out_t: List[Dict[str, Any]] = []
        try:
            thtml = fetch_html("https://www.plusliga.pl" + rel_url, timeout=15)
            # Club title from <title>, <h1>, or first team logo alt
            alts_all = re.findall(r'alt="([^"]+)"[^>]*class="img-responsive"', thtml)
            m_title = re.search(r"<title[^>]*>(.*?)</title>", thtml, re.S | re.I)
            m_h1 = re.search(r"<h1[^>]*>(.*?)</h1>", thtml, re.S | re.I)
            cand_titles = [
                unescape(alts_all[0]).strip() if alts_all else "",
                unescape(re.sub(r"<[^>]+>", " ", m_h1.group(1)).strip()) if m_h1 else "",
                unescape(re.sub(r"<[^>]+>", " ", m_title.group(1)).strip()) if m_title else "",
            ]
            club_title = next((t for t in cand_titles if t), "")
            club_id: Optional[str] = None
            for ct in cand_titles:
                if not ct:
                    continue
                try:
                    club_id = resolve_pl_m_club(ct, club_map)
                    club_title = ct
                    break
                except ValueError:
                    norm_ct = _norm_ascii(ct)
                    for cid, cname in club_map.items():
                        nc = _norm_ascii(cname)
                        if nc in norm_ct or norm_ct in nc:
                            club_id = cid
                            club_title = ct
                            break
                    if not club_id:
                        # Token match against aliases
                        for al, cid in (
                            ("lublin", "pl_m_luk_lublin"),
                            ("zawiercie", "pl_m_warta_zawiercie"),
                            ("warszawa", "pl_m_projekt_warszawa"),
                            ("rzeszow", "pl_m_asseco_resovia_rzeszow"),
                            ("zaksa", "pl_m_zaksa_kedzierzyn_kozle"),
                            ("katowice", "pl_m_gks_katowice"),
                            ("belchatow", "pl_m_skra_belchatow"),
                            ("gdansk", "pl_m_trefl_gdansk"),
                            ("suwalki", "pl_m_slepsk_suwalki"),
                            ("olsztyn", "pl_m_azs_olsztyn"),
                            ("barkom", "pl_m_barkom_kazany_lwow"),
                            ("norwid", "pl_m_norwid_czestochowa"),
                            ("czestochowa", "pl_m_norwid_czestochowa"),
                            ("chelm", "pl_m_chks_chelm"),
                            ("gorzow", "pl_m_cuprum_stilon_gorzow"),
                        ):
                            if al in norm_ct:
                                club_id = cid
                                club_title = ct
                                break
                if club_id:
                    break
            if not club_id:
                return []

            # Parse player cards on team page
            for blk in re.split(r'(?=<div[^>]+class="[^"]*player[^"]*"|<article[^>]+class="[^"]*player)', thtml):
                m_p = re.search(r'href="/players/id/(\d+)/tour/53\.html"[^>]*>.*?<h3[^>]*>(.*?)</h3>', blk, re.S)
                if not m_p:
                    m_p = re.search(r'href="/players/id/(\d+)/tour/53\.html"[^>]*title="([^"]+)"', blk, re.S)
                if not m_p:
                    continue
                pid = m_p.group(1)
                pname = unescape(re.sub(r"<[^>]+>", " ", m_p.group(2)).strip())
                pname = " ".join(pname.split())
                if not pname or len(pname) < 3:
                    continue
                # Extract Polish position label if present
                pos_pl = ""
                for pos_kw in ("Rozgrywający", "Atakujący", "Przyjmujący", "Środkowy", "Libero"):
                    if pos_kw.lower() in blk.lower():
                        pos_pl = pos_kw
                        break
                p_norm = _norm_ascii(pname)
                rk = rank_by_norm.get(p_norm, {})
                out_t.append(
                    {
                        "player_key": f"{club_id}::{p_norm}",
                        "club_id": club_id,
                        "club_name": club_map[club_id],
                        "player_id": pid,
                        "player_name": pname,
                        "player_norm": p_norm,
                        "position_pl": pos_pl,
                        "mvp_rank": rk.get("mvp_rank"),
                        "score_rank": rk.get("score_rank"),
                        "spike_rank": rk.get("spike_rank"),
                        "block_rank": rk.get("block_rank"),
                        "serve_rank": rk.get("serve_rank"),
                        "receive_rank": rk.get("receive_rank"),
                        "season": "2026-27",
                        "source": "plusliga.pl/teams_53",
                    }
                )
            # Fallback if team page uses alt="..." images without /players/id links
            if not out_t:
                alts = re.findall(r'alt="([^"]+)"[^>]*class="img-responsive"', thtml)
                for nm in alts[1:]:
                    pname = unescape(nm).strip()
                    p_norm = _norm_ascii(pname)
                    if not pname or p_norm == _norm_ascii(club_title):
                        continue
                    rk = rank_by_norm.get(p_norm, {})
                    out_t.append(
                        {
                            "player_key": f"{club_id}::{p_norm}",
                            "club_id": club_id,
                            "club_name": club_map[club_id],
                            "player_id": rk.get("player_id"),
                            "player_name": pname,
                            "player_norm": p_norm,
                            "position_pl": "",
                            "mvp_rank": rk.get("mvp_rank"),
                            "score_rank": rk.get("score_rank"),
                            "spike_rank": rk.get("spike_rank"),
                            "block_rank": rk.get("block_rank"),
                            "serve_rank": rk.get("serve_rank"),
                            "receive_rank": rk.get("receive_rank"),
                            "season": "2026-27",
                            "source": "plusliga.pl/teams_53_alt",
                        }
                    )
        except Exception:
            return []
        return out_t

    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = [pool.submit(_fetch_team, u) for u in team_links]
        for f in as_completed(futs):
            records.extend(f.result())

    # Deduplicate by player_key
    dedup = {r["player_key"]: r for r in records}
    if not dedup and rank_by_norm:
        # Fallback: store statsPlayers rankings even without club links
        for p_norm, rk in rank_by_norm.items():
            dedup[f"unknown::{p_norm}"] = {
                "player_key": f"unknown::{p_norm}",
                "club_id": "",
                "club_name": "",
                "player_id": rk.get("player_id"),
                "player_name": rk.get("player_name"),
                "player_norm": p_norm,
                "position_pl": "",
                **{k: rk.get(k) for k in ("mvp_rank", "score_rank", "spike_rank", "block_rank", "serve_rank", "receive_rank")},
                "season": "2026-27",
                "source": "plusliga.pl/statsPlayers",
            }

    # Enrich official position_pl & missed_recent_matches from /players/id/{pid}.html (HTTP 200, no Cloudflare)
    if dedup:
        targets_enrich = [
            rec for rec in dedup.values()
            if str(rec.get("player_id") or "").strip().isdigit()
        ]

        def _enrich_one(rec: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
            return rec["player_key"], fetch_player_profile(str(rec["player_id"]))

        enriched_pos = 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_enrich_one, r) for r in targets_enrich]
            for f in as_completed(futs):
                pkey, prof = f.result()
                if not prof:
                    continue
                rec = dedup[pkey]
                if prof.get("position_pl"):
                    rec["position_pl"] = prof["position_pl"]
                    enriched_pos += 1
                cid = str(rec.get("club_id") or "")
                pm_chrono = prof.get("played_matches_chrono") or []
                rec["season_matches_played"] = len(pm_chrono)
                if cid and cid in club_opps_chrono:
                    rec["missed_recent_matches"] = compute_missed_recent_matches(
                        club_id=cid,
                        club_played_opponents_chrono=club_opps_chrono[cid],
                        played_matches_chrono=pm_chrono,
                        club_map=club_map,
                    )

        # Write fresh snapshot cleanly (replace file atomically so it never grows unbounded across daily crons)
        pms_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = pms_path.with_suffix(".jsonl.tmp")
        if tmp_p.exists():
            tmp_p.unlink()
        written = append_live_pms_records(sorted(dedup.values(), key=lambda x: x["player_key"]), tmp_p)
        tmp_p.replace(pms_path)
        print(
            f"[PMS] Zaktualizowano kadry i rankingi 2026-27: {written} zawodników "
            f"(pozycje={enriched_pos}/{len(targets_enrich)}) -> {pms_path.name}"
        )
        return written
    return 0


def _pl_float(s: str) -> Optional[float]:
    try:
        return float(str(s).strip().replace(",", ".").replace("%", ""))
    except Exception:
        return None


def parse_team_stats_html(html: str, club_map: Dict[str, str]) -> List[Dict[str, Any]]:
    """Parse official `plusliga.pl/statsTeams/type/teamsTable.html` (HTTP 200, 14 clubs, 21 cols)."""
    parser = _SimpleTableParser()
    parser.feed(html)
    if not parser.tables:
        return []
    tbl = parser.tables[0]
    out: List[Dict[str, Any]] = []
    for row in tbl[2:]:
        if len(row) < 21:
            continue
        team_name = row[0].strip()
        if not team_name:
            continue
        cid: Optional[str] = None
        try:
            cid = resolve_pl_m_club(team_name, club_map)
        except ValueError:
            nt = _norm_ascii(team_name)
            for k_cid, cname in club_map.items():
                nc = _norm_ascii(cname)
                if nc in nt or nt in nc:
                    cid = k_cid
                    break
        if not cid:
            continue
        matches = int(_pl_float(row[1]) or 0)
        sets = int(_pl_float(row[2]) or 0)
        serve_sum = int(_pl_float(row[4]) or 0)
        serve_err = int(_pl_float(row[6]) or 0)
        out.append(
            {
                "club_id": cid,
                "team": club_map[cid],
                "matches": matches,
                "sets": sets,
                "points": int(_pl_float(row[3]) or 0),
                "aces_per_set": _pl_float(row[7]),
                "serve_err_pct": round(100.0 * serve_err / max(serve_sum, 1), 1),
                "rec_pos_pct": _pl_float(row[12]),
                "rec_perf_pct": _pl_float(row[13]),
                "att_perf_pct": _pl_float(row[18]),
                "blk_per_set": _pl_float(row[20]),
                "season": "2026-27",
                "source": "plusliga.pl/statsTeams",
            }
        )
    return out


def sync_live_team_stats_2026_27(
    live_path: Path = DEFAULT_LIVE_RESULTS_PATH,
    stats_path: Path = DEFAULT_TEAM_STATS_PATH,
) -> int:
    """Fetch official 2026-27 team boxscore stats (serve/receive/attack/block) in 1 request (0 PLN)."""
    _, _, overlay_info = load_pl_m_with_live_overlay(live_path)
    club_map: Dict[str, str] = overlay_info["club_map"]
    html = fetch_html(STATS_TEAMS_URL, timeout=18)
    recs = parse_team_stats_html(html, club_map)
    if not recs:
        return 0
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = stats_path.with_suffix(".jsonl.tmp")
    if tmp_p.exists():
        tmp_p.unlink()
    written = append_team_stats_records(sorted(recs, key=lambda r: r["club_id"]), tmp_p)
    tmp_p.replace(stats_path)
    print(f"[STATS-TEAMS] Zaktualizowano statystyki zespołowe 2026-27: {written} klubów -> {stats_path.name}")
    return written


def fetch_tour_html_with_fallback() -> str:
    last_err: Optional[Exception] = None
    for url in TOUR_URLS:
        try:
            html = fetch_html(url, timeout=20)
            if "data-game-id=" in html:
                return html
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Nie udalo sie pobrac terminarza PlusLigi (tour 53): {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-sync PlusLiga 2026-27 results -> Glicko-2 re-run -> HF Static Space")
    parser.add_argument("--live-file", default=str(DEFAULT_LIVE_RESULTS_PATH))
    parser.add_argument("--space-repo", default=os.environ.get("HF_SPACE_REPO", ""), help="e.g. Stopiszon/plusliga-predictor")
    parser.add_argument("--dataset-repo", default=os.environ.get("HF_DATASET_REPO", ""), help="Private dataset for data_live/ persistence")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN", ""), help="Hugging Face Write Token")
    parser.add_argument("--dry-run", action="store_true", help="Only inspect new results without writing or publishing")
    parser.add_argument("--force-publish", action="store_true", help="Publish Static Space even if 0 new results found")
    parser.add_argument("--backfill-2026-27", action="store_true", help="Backfill missing 2026-27 set_scores and live 2026-27 club rosters/PMS")
    parser.add_argument("--sync-rosters", action="store_true", help="Refresh live 2026-27 club rosters & statsPlayers ranks")
    args = parser.parse_args()

    live_path = Path(args.live_file)
    token = (args.token or "").strip().strip('"').strip("'")
    if not token and not args.dry_run and (args.space_repo or args.dataset_repo) and sys.stdin.isatty():
        token = input("Wklej swoj token Hugging Face (hf_..., Ctrl+V dziala normalnie) i nacisnij Enter: ").strip().strip('"').strip("'")
    if not args.dry_run and (args.space_repo or args.dataset_repo):
        if not re.fullmatch(r"hf_[A-Za-z0-9]{20,}", token):
            raise SystemExit(
                f"[BLAD] Nieprawidlowy format tokenu (dlugosc={len(token)}, poczatek={token[:4]!r}). "
                "Upewnij sie, ze wklejasz poprawny token Write zaczynajacy sie od 'hf_' (bez spacji)."
            )
        from huggingface_hub import HfApi  # type: ignore

        try:
            who = HfApi(token=token).whoami()
            print(f"[AUTH] Zalogowano w Hugging Face jako: {who.get('name', 'OK')}")
        except Exception as exc:
            raise SystemExit(
                f"[BLAD AUTORYZACJI] Hugging Face odrzucil token (Invalid username or password): {exc}\n"
                "Sprawdz na https://huggingface.co/settings/tokens czy token nie zostal usuniety i ma uprawnienia Write."
            ) from exc

    persistence = LivePersistenceSync(
        storage_backend="hf_dataset" if (args.dataset_repo and token) else "local",
        hf_dataset_repo=args.dataset_repo or None,
        hf_token=token or None,
        enable_backups=True,
    )

    all_sync_files = [
        live_path,
        DEFAULT_IT_LIVE_RESULTS_PATH,
        DEFAULT_IT_W_LIVE_RESULTS_PATH,
        DEFAULT_PL_W_LIVE_RESULTS_PATH,
        DEFAULT_AI_INSIGHTS_PATH,
        DEFAULT_AI_CALIBRATION_STATE_PATH,
        *all_external_live_paths(),
    ]
    if persistence.is_hf_active and not args.dry_run:
        sync_info = persistence.pull_on_startup(all_sync_files)
        print(f"[SYNC-PULL] HF Dataset pull: {sync_info}")

    backfill_added = 0
    pms_updated = 0
    if not args.dry_run and args.backfill_2026_27:
        backfill_added = backfill_missing_2026_27_set_scores(
            live_path=live_path,
            backfill_path=DEFAULT_SET_SCORES_BACKFILL_PATH,
        )
        pms_updated = sync_live_2026_27_rosters_and_pms(
            live_path=live_path,
            pms_path=DEFAULT_LIVE_PMS_PATH,
        )
    elif not args.dry_run and args.sync_rosters:
        pms_updated = sync_live_2026_27_rosters_and_pms(
            live_path=live_path,
            pms_path=DEFAULT_LIVE_PMS_PATH,
        )

    print("[FETCH] Pobieranie terminarza i wynikow PlusLigi 2026-27 (tour 53)...")
    html = fetch_tour_html_with_fallback()
    tour_matches = parse_tour_html(html)
    print(f"[FETCH] Sparsowano {len(tour_matches)} spotkan ze strony PlusLigi.")

    new_records = discover_live_updates(tour_matches, live_path=live_path, fetch_details=True)
    print(f"[DIFF] Wykryto {len(new_records)} nowych zdarzen live (zakonczone mecze / przelozenia / godziny / walkowery).")
    for r in new_records:
        if r["status"] == "played":
            print(f"  + PLAYED {r['match_id']} ({r['date']}): {r['home_sets']}:{r['away_sets']} sets={r.get('set_scores')}")
        else:
            print(f"  + {r['status'].upper()} {r['match_id']}: {r}")

    if args.dry_run:
        print("[DRY-RUN] Zakonczono bez zapisu i bez publikacji.")
        return

    changed_anything = bool(new_records or backfill_added > 0 or pms_updated > 0)
    if not changed_anything and not args.force_publish:
        print("[NOOP] Brak nowych wynikow od ostatniego przeliczenia — aplikacja jest juz aktualna.")
        return

    if new_records:
        persistence.backup_file(live_path)
        for rec in new_records:
            append_live_result(rec, live_path=live_path)
        # Refresh 2026-27 statsPlayers rankings automatically whenever a new match finished
        if any(r.get("status") == "played" for r in new_records) and pms_updated == 0:
            pms_updated = sync_live_2026_27_rosters_and_pms(
                live_path=live_path,
                pms_path=DEFAULT_LIVE_PMS_PATH,
            )

    if new_records or args.force_publish or not DEFAULT_TEAM_STATS_PATH.exists():
        try:
            sync_live_team_stats_2026_27(live_path=live_path, stats_path=DEFAULT_TEAM_STATS_PATH)
        except Exception as exc_ts:
            print(f"[STATS-TEAMS] Ostrzezenie: {exc_ts}")

    if persistence.is_hf_active:
        if (new_records or args.force_publish) and live_path.exists():
            persistence.push_file(live_path, f"Sync PlusLiga live results ({len(new_records)} new)")
        if DEFAULT_TEAM_STATS_PATH.exists():
            persistence.push_file(DEFAULT_TEAM_STATS_PATH, "Sync live 2026-27 team boxscore stats")
        if (backfill_added > 0 or args.force_publish) and DEFAULT_SET_SCORES_BACKFILL_PATH.exists():
            persistence.push_file(
                DEFAULT_SET_SCORES_BACKFILL_PATH,
                f"Sync 2026-27 set_scores backfill ({backfill_added} added)",
            )
        if (pms_updated > 0 or args.force_publish) and DEFAULT_LIVE_PMS_PATH.exists():
            persistence.push_file(
                DEFAULT_LIVE_PMS_PATH,
                f"Sync 2026-27 live club rosters & player ranks ({pms_updated} players)",
            )
        if DEFAULT_AI_CALIBRATION_STATE_PATH.exists():
            persistence.push_file(
                DEFAULT_AI_CALIBRATION_STATE_PATH,
                "Sync AI A/B calibration state",
            )
        print(f"[SYNC-PUSH] Zaktualizowano prywatny Dataset: {args.dataset_repo}")

    upd = run_pl_m_live_update(
        live_path=live_path,
        stage3_dir=STAGE3_DIR,
        output_dir=LIVE_OUTPUT_DIR,
        write_outputs=True,
    )
    aud = upd["audit"]
    print(
        f"[LIVE UPDATE] played={aud['pl_m_2026_27_played_total']} | "
        f"backfill_sets={aud.get('backfill_set_scores_applied', 0)} | "
        f"upcoming={aud['pl_m_2026_27_upcoming_total']} | "
        f"coherence={aud['coherence_passed']} (max_ml_err={aud['max_ml_err']}) | "
        f"elapsed={aud['elapsed_s']}s"
    )

    if args.space_repo:
        if not token:
            raise SystemExit("[BLAD] Podano --space-repo, ale brak tokenu (--token lub HF_TOKEN).")
        from huggingface_hub import HfApi  # type: ignore

        with tempfile.TemporaryDirectory(prefix="hf_plusliga_autosync_") as tmp:
            stage_dir = Path(tmp)
            build_static_bundle(stage_dir)
            api = HfApi(token=token)
            api.upload_folder(
                folder_path=str(stage_dir),
                repo_id=args.space_repo,
                repo_type="space",
                commit_message=(
                    f"Auto-update PlusLiga ({aud['pl_m_2026_27_played_total']} played, "
                    f"{aud['pl_m_2026_27_upcoming_total']} upcoming, backfill={aud.get('backfill_set_scores_applied', 0)})"
                ),
            )
        slug = args.space_repo.replace("/", "-").lower()
        print(f"[PUBLISHED] Aplikacja na telefonie zaktualizowana: https://{slug}.static.hf.space")


if __name__ == "__main__":
    main()
