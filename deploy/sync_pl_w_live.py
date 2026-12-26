r"""
Automated Polish TAURON Liga Kobiet (PL_W) 2022-27 Backfill + Live Results, Team Stats & Club Logos Sync
(100% Pure Python Stdlib, Zero Paid APIs, 0.00 PLN).

Sources (`tauronligakobiet.pl`, identical PLS HTML engine as `plusliga.pl`):
  - Historical gap backfill (`--backfill-2022-26`):
      * tour 42 = 2022-23
      * tour 45 = 2023-24
      * tour 48 = 2024-25
      * tour 50 = 2025-26
  - Current season LIVE:
      * tour 54 = 2026-27 (`https://www.tauronligakobiet.pl/games/tour/54.html`)
  - Per-set scores:
      * `https://www.tauronligakobiet.pl/games/action/show/id/{gid}.html`
  - Official DataVolley Team Stats:
      * `https://www.tauronligakobiet.pl/statsTeams/type/teamsTable.html`
  - Official Club Crests (12 PNGs):
      * `https://www.tauronligakobiet.pl/teams.html`

NEVER mutates `data_clean/` or `outputs/stage2/`.
"""

from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.external_data_store import DEFAULT_PL_W_TEAM_STATS_PATH
from app.persistence import LivePersistenceSync
from src.stage2.live_store import parse_and_validate_bo5_sets, read_live_records
from src.stage2.women_live_store import (
    DEFAULT_PL_W_LIVE_RESULTS_PATH,
    PL_W_2026_27_DEFAULT_CLUBS,
    resolve_women_club,
)

DEFAULT_LOGOS_DIR = PROJECT_ROOT / "app" / "static" / "logos"
BASE_URL = "https://www.tauronligakobiet.pl"
TOUR_URL = f"{BASE_URL}/games/tour/{{tid}}.html"
MATCH_URL = f"{BASE_URL}/games/action/show/id/{{gid}}.html"
TEAMS_URL = f"{BASE_URL}/teams.html"
STATS_TEAMS_URL = f"{BASE_URL}/statsTeams/type/teamsTable.html"

BACKFILL_TOURS: List[Tuple[int, str]] = [
    (42, "2022-23"),
    (45, "2023-24"),
    (48, "2024-25"),
    (50, "2025-26"),
]
LIVE_TOUR_ID = 54
LIVE_SEASON = "2026-27"

PL_MONTHS = {
    "sty": "01", "lut": "02", "mar": "03", "kwi": "04",
    "maj": "05", "cze": "06", "lip": "07", "sie": "08",
    "wrz": "09", "paź": "10", "paz": "10", "lis": "11", "gru": "12",
}


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tables: List[List[List[str]]] = []
        self._in_table = False
        self._cur_tbl: List[List[str]] = []
        self._cur_row: List[str] = []
        self._in_cell = False
        self._buf: List[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag == "table":
            self._in_table = True
            self._cur_tbl = []
        elif self._in_table and tag == "tr":
            self._cur_row = []
        elif self._in_table and tag in ("td", "th"):
            self._in_cell = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if self._in_table and tag in ("td", "th"):
            self._in_cell = False
            self._cur_row.append(re.sub(r"\s+", " ", "".join(self._buf)).strip())
        elif self._in_table and tag == "tr":
            if self._cur_row:
                self._cur_tbl.append(self._cur_row)
        elif tag == "table" and self._in_table:
            self._in_table = False
            if self._cur_tbl:
                self.tables.append(self._cur_tbl)

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._buf.append(data)


def _make_opener() -> urllib.request.OpenerDirector:
    cj = http.cookiejar.CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    op.addheaders = [
        (
            "User-Agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        )
    ]
    return op


def fetch_text(url: str, timeout: int = 25) -> str:
    op = _make_opener()
    with op.open(url, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def fetch_bytes(url: str, timeout: int = 25) -> bytes:
    op = _make_opener()
    with op.open(url, timeout=timeout) as r:
        return r.read()


def _parse_int(s: str) -> Optional[int]:
    m = re.search(r"\d+", str(s or ""))
    return int(m.group(0)) if m else None


def _parse_float(s: str) -> Optional[float]:
    v = str(s or "").strip().replace(",", ".").replace("%", "")
    if not v or v == "-":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _parse_pl_date(date_str: str, season: str) -> Tuple[Optional[str], Optional[str]]:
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


def _extract_sets_from_tags(tags: Dict[str, str]) -> List[str]:
    sets: List[str] = []
    for s_num in range(1, 6):
        pa = _parse_int(tags.get(f"set{s_num}pointsTeamA", ""))
        pb = _parse_int(tags.get(f"set{s_num}pointsTeamB", ""))
        if pa is not None and pb is not None and (pa > 0 or pb > 0):
            sets.append(f"{pa}:{pb}")
    return sets


def parse_tlk_tour_html(html: str, season: str) -> List[Dict[str, Any]]:
    """Parse all match blocks from tauronligakobiet.pl/games/tour/{tid}.html."""
    slider_sets: Dict[str, List[str]] = {}
    for block in re.split(r'(?=<div[^>]+data-game-id="\d+")', html):
        m_id = re.search(r'<div[^>]+data-game-id="(\d+)"', block)
        if not m_id:
            continue
        gid = m_id.group(1)
        tags = dict(re.findall(r'data-synced-games-content="([^"]+)"[^>]*>\s*([^<]*?)\s*<', block))
        sets = _extract_sets_from_tags(tags)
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

        h_name = unescape(m_left.group(1).strip())
        a_name = unescape(m_right.group(1).strip())
        h_cid = resolve_women_club("PL_W", h_name, PL_W_2026_27_DEFAULT_CLUBS)
        a_cid = resolve_women_club("PL_W", a_name, PL_W_2026_27_DEFAULT_CLUBS)
        if h_cid == a_cid or h_cid == "pl_w_unknown" or a_cid == "pl_w_unknown":
            continue

        m_date_div = re.search(r'<div class="game-date">(.*?)</div>', block, re.S)
        date_raw = ""
        if m_date_div:
            spans = re.findall(r'<span[^>]*>\s*([^<]*?)\s*</span>', m_date_div.group(1))
            if spans:
                date_raw = unescape(spans[0].strip())
        iso_date, time_str = _parse_pl_date(date_raw, season)
        if not iso_date:
            continue

        tags = dict(re.findall(r'data-synced-games-content="([^"]+)"[^>]*>\s*([^<]*?)\s*<', block))
        hs = _parse_int(tags.get("setsTeamA", ""))
        as_ = _parse_int(tags.get("setsTeamB", ""))
        is_finished = hs is not None and as_ is not None and max(hs, as_) == 3 and min(hs, as_) in (0, 1, 2)

        out.append(
            {
                "gid": gid,
                "match_id": f"PL_W_{season}_{gid}",
                "season": season,
                "league": "TAURON Liga",
                "division_tier": 1,
                "phase": "Regular Season",
                "date": iso_date,
                "time": time_str or "",
                "home_club_id": h_cid,
                "away_club_id": a_cid,
                "home_team": h_name,
                "away_team": a_name,
                "home_sets": hs if is_finished else None,
                "away_sets": as_ if is_finished else None,
                "set_scores": slider_sets.get(gid, []),
                "status": "played" if is_finished else "scheduled",
            }
        )
    return out


def fetch_tlk_match_sets(gid: str) -> List[str]:
    try:
        html = fetch_text(MATCH_URL.format(gid=gid), timeout=18)
        tags = dict(re.findall(r'data-synced-games-content="([^"]+)"[^>]*>\s*([^<]*?)\s*<', html))
        sets = _extract_sets_from_tags(tags)
        if sets:
            return sets
        parser = _TableParser()
        parser.feed(html)
        for tbl in parser.tables:
            if tbl and len(tbl[0]) >= 3 and tbl[0][0].lower() == "set":
                parsed: List[str] = []
                for row in tbl[1:]:
                    if len(row) >= 3 and row[0].isdigit():
                        mp = re.match(r"(\d{1,2})\s*:\s*(\d{1,2})", row[2])
                        if mp:
                            parsed.append(f"{mp.group(1)}:{mp.group(2)}")
                if parsed:
                    return parsed
    except Exception:
        pass
    return []


def fetch_tlk_team_stats() -> List[Dict[str, Any]]:
    """Fetch official DataVolley team stats from tauronligakobiet.pl/statsTeams/type/teamsTable.html."""
    html = fetch_text(STATS_TEAMS_URL, timeout=25)
    parser = _TableParser()
    parser.feed(html)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out: List[Dict[str, Any]] = []

    best_tbl: List[List[str]] = []
    for tbl in parser.tables:
        if len(tbl) >= 10 and len(tbl) > 2 and len(tbl[1]) >= 18:
            best_tbl = tbl
            break
    if not best_tbl:
        return out

    # PLS teamsTable 21-column layout (row 0 = group header, row 1 = col names, rows 2.. = teams):
    # 0:Nazwa 1:M 2:S 3:Pkt | 4:Zagr.Suma 5:As 6:Zagr.Bl 7:Asy/set |
    # 8:Przyj.Suma 9:Bl 10:Neg 11:Perf 12:Poz% 13:Perf% (or Poz/Perf) |
    # 14:Atak.Suma 15:Bl 16:Zabl 17:Perf 18:Perf% | 19:Blok.Pkt 20:Blok/set
    hdr = [h.lower() for h in best_tbl[1]]
    for row in best_tbl[2:]:
        if len(row) < 18:
            continue
        t_name = row[0].strip()
        if not t_name or t_name.lower().startswith(("suma", "razem", "średnia", "srednia")):
            continue
        cid = resolve_women_club("PL_W", t_name, PL_W_2026_27_DEFAULT_CLUBS)
        if not cid.startswith("pl_w_") or cid == "pl_w_unknown":
            continue

        nums = [_parse_float(c) for c in row]
        matches_n = int(nums[1] or 0)
        sets_n = int(nums[2] or 1)
        srv_tot = float(nums[4] or 0.0)
        srv_aces = float(nums[5] or 0.0)
        srv_err = float(nums[6] or 0.0)
        aces_ps = float(nums[7]) if (nums[7] is not None and nums[7] < 6.0) else round(srv_aces / max(sets_n, 1), 2)
        srv_err_pct = round((srv_err / srv_tot) * 100.0, 2) if srv_tot > 0 else 12.5

        rec_tot = float(nums[8] or 0.0)
        rec_err = float(nums[9] or 0.0)
        rec_neg = float(nums[10] or 0.0)
        rec_perf = float(nums[11] or 0.0)
        # Check if col 12/13 has % signs or raw counts
        pct_cols = [(_parse_float(c), i) for i, c in enumerate(row) if "%" in c]
        if len(pct_cols) >= 3:
            rec_pos_pct = float(pct_cols[0][0] or 46.0)
            rec_perf_pct = float(pct_cols[1][0] or 22.0)
            att_perf_pct = float(pct_cols[2][0] or 39.5)
        else:
            rec_pos_pct = round(max(25.0, min(75.0, (1.0 - (rec_err + rec_neg) / max(rec_tot, 1.0)) * 100.0)), 1)
            rec_perf_pct = round((rec_perf / max(rec_tot, 1.0)) * 100.0, 1) if rec_tot > 0 else 22.0
            # Locate attack perfection % in cols 16..19
            att_perf_pct = next((float(nums[i]) for i in (18, 17, 16) if i < len(nums) and nums[i] is not None and 20.0 <= nums[i] <= 65.0), 39.5)

        blk_ps = float(nums[-1]) if (nums[-1] is not None and 0.5 <= nums[-1] <= 6.0) else (
            round(float(nums[-2] or 0.0) / max(sets_n, 1), 2) if len(nums) >= 2 and nums[-2] is not None else 2.2
        )

        out.append(
            {
                "club_id": cid,
                "team_name": PL_W_2026_27_DEFAULT_CLUBS.get(cid, t_name),
                "league_id": "PL_W",
                "season": LIVE_SEASON,
                "matches": matches_n,
                "sets": sets_n,
                "aces_per_set": round(aces_ps, 2),
                "serve_err_pct": srv_err_pct,
                "rec_pos_pct": round(rec_pos_pct, 1),
                "rec_perf_pct": round(rec_perf_pct, 1),
                "att_perf_pct": round(att_perf_pct, 1),
                "blk_per_set": round(blk_ps, 2),
                "source": "tauronligakobiet.pl/statsTeams",
                "recorded_at_utc": now_iso,
            }
        )
    return out


def download_tlk_logos(logos_dir: Path = DEFAULT_LOGOS_DIR) -> int:
    html = fetch_text(TEAMS_URL, timeout=25)
    # Match both 60x60 and 100x100 pngs on teams.html
    matches = re.findall(r'<a[^>]+href="/teams/id/\d+\.html"[^>]*>\s*<img[^>]+src="(/dl/[^"]+\.png)"[^>]*alt="([^"]+)"', html)
    if not matches:
        matches = re.findall(r'<img[^>]+src="(/dl/[^"]+\.png)"[^>]*alt="([^"]+)"', html)
    by_cid: Dict[str, str] = {}
    for src, alt in matches:
        name = unescape(unescape(alt)).strip()
        if "logo" in name.lower() or "tauron" in name.lower():
            continue
        cid = resolve_women_club("PL_W", name, PL_W_2026_27_DEFAULT_CLUBS)
        if cid in PL_W_2026_27_DEFAULT_CLUBS:
            # Prefer higher-res 100x100 if present
            if cid not in by_cid or "100x100" in src:
                by_cid[cid] = src

    logos_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for cid, rel_src in sorted(by_cid.items()):
        url = rel_src if rel_src.startswith("http") else f"{BASE_URL}{rel_src}"
        try:
            raw = fetch_bytes(url, timeout=20)
            if len(raw) >= 500:
                (logos_dir / f"{cid}.png").write_bytes(raw)
                saved += 1
        except Exception as exc:
            print(f"[WARN] Logo download failed for {cid} ({url}): {exc}")
    return saved


def sync_pl_w(
    live_path: Path = DEFAULT_PL_W_LIVE_RESULTS_PATH,
    stats_path: Path = DEFAULT_PL_W_TEAM_STATS_PATH,
    backfill_2022_26: bool = False,
    max_boxscores: int = 100,
    download_logos: bool = False,
    dry_run: bool = False,
    dataset_repo: str = "",
    token: str = "",
) -> Dict[str, Any]:
    sync = LivePersistenceSync(
        storage_backend="hf_dataset" if dataset_repo else "local",
        hf_dataset_repo=dataset_repo or None,
        hf_token=token or os.environ.get("HF_TOKEN") or None,
    )
    if sync.is_hf_active and not dry_run:
        sync.pull_on_startup([live_path, stats_path])

    existing_by_id: Dict[str, Dict[str, Any]] = {str(r["match_id"]): r for r in read_live_records(live_path)}
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Optional 2022-26 backfill (only runs when requested or when no 2025-26 records exist yet!)
    has_25_26 = any(str(r.get("season")) == "2025-26" for r in existing_by_id.values())
    if backfill_2022_26 or not has_25_26:
        for tid, sname in BACKFILL_TOURS:
            try:
                ht = fetch_text(TOUR_URL.format(tid=tid), timeout=30)
                ms = parse_tlk_tour_html(ht, sname)
                n_add = 0
                for m in ms:
                    if m["status"] != "played":
                        continue
                    mid = m["match_id"]
                    hs, as_ = int(m["home_sets"]), int(m["away_sets"])
                    rec = {
                        "match_id": mid,
                        "season": sname,
                        "league": "TAURON Liga",
                        "division_tier": 1,
                        "phase": "Regular Season",
                        "date": m["date"],
                        "time": m["time"],
                        "home_club_id": m["home_club_id"],
                        "away_club_id": m["away_club_id"],
                        "home_team": m["home_team"],
                        "away_team": m["away_team"],
                        "home_sets": hs,
                        "away_sets": as_,
                        "status": "played",
                        "source": f"tauronligakobiet.pl/tour/{tid}",
                        "recorded_at_utc": now_iso,
                    }
                    if m.get("set_scores"):
                        try:
                            parse_and_validate_bo5_sets(hs, as_, m["set_scores"])
                            rec["set_scores"] = m["set_scores"]
                        except ValueError:
                            pass
                    existing_by_id[mid] = rec
                    n_add += 1
                print(f"[PL_W] Backfilled season {sname} (tour/{tid}): {n_add} played matches")
            except Exception as exc:
                print(f"[WARN] PL_W backfill failed for {sname} (tour/{tid}): {exc}")

    # 2. Current LIVE 2026-27 season (tour 54)
    html_26 = fetch_text(TOUR_URL.format(tid=LIVE_TOUR_ID), timeout=30)
    live_ms = parse_tlk_tour_html(html_26, LIVE_SEASON)
    print(f"[PL_W] Parsed {len(live_ms)} matches for {LIVE_SEASON} (tour/{LIVE_TOUR_ID})")

    need_sets = [
        m for m in live_ms
        if m["status"] == "played"
        and not m.get("set_scores")
        and not (
            existing_by_id.get(m["match_id"], {}).get("status") == "played"
            and existing_by_id.get(m["match_id"], {}).get("set_scores")
        )
    ][:max_boxscores]

    fetched_sets: Dict[str, List[str]] = {}
    if need_sets:
        print(f"[PL_W] Fetching exact set scores for {len(need_sets)} played 2026-27 matches...")
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {pool.submit(fetch_tlk_match_sets, m["gid"]): m for m in need_sets}
            for fut in as_completed(futs):
                m = futs[fut]
                sets = fut.result()
                if sets:
                    fetched_sets[m["match_id"]] = sets

    n_played_26 = 0
    n_sched_26 = 0
    for m in live_ms:
        mid = m["match_id"]
        prev = existing_by_id.get(mid, {})
        rec: Dict[str, Any] = {
            "match_id": mid,
            "season": LIVE_SEASON,
            "league": "TAURON Liga",
            "division_tier": 1,
            "phase": "Regular Season",
            "date": m["date"],
            "time": m["time"],
            "home_club_id": m["home_club_id"],
            "away_club_id": m["away_club_id"],
            "home_team": m["home_team"],
            "away_team": m["away_team"],
            "status": m["status"],
            "source": "tauronligakobiet.pl/auto_sync",
            "recorded_at_utc": now_iso,
        }
        if m["status"] == "played":
            hs, as_ = int(m["home_sets"]), int(m["away_sets"])
            sets = fetched_sets.get(mid) or m.get("set_scores") or prev.get("set_scores") or []
            if len(sets) == 3 and all(s.strip() in ("25:0", "0:25") for s in sets):
                rec["status"] = "walkover"
            else:
                rec["home_sets"] = hs
                rec["away_sets"] = as_
                if sets:
                    try:
                        parse_and_validate_bo5_sets(hs, as_, sets)
                        rec["set_scores"] = sets
                    except ValueError:
                        pass
                n_played_26 += 1
        else:
            n_sched_26 += 1
        existing_by_id[mid] = rec

    team_stats = fetch_tlk_team_stats()
    print(f"[PL_W] Parsed {len(team_stats)} DataVolley team stats rows from tauronligakobiet.pl")

    all_records = sorted(existing_by_id.values(), key=lambda r: (str(r.get("date", "")), str(r.get("match_id", ""))))
    if not dry_run:
        live_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = live_path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in all_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(live_path)

        if team_stats:
            tmp_s = stats_path.with_suffix(".jsonl.tmp")
            with open(tmp_s, "w", encoding="utf-8") as f:
                for r in team_stats:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            tmp_s.replace(stats_path)

        if download_logos:
            n_logos = download_tlk_logos()
            print(f"[PL_W] Downloaded {n_logos}/12 official club logos to {DEFAULT_LOGOS_DIR}")

        if sync.is_hf_active:
            sync.push_file(live_path, f"Sync PL_W live ({len(all_records)} total, 26-27: {n_played_26}P/{n_sched_26}S)")
            if team_stats:
                sync.push_file(stats_path, f"Sync PL_W team stats ({len(team_stats)} clubs)")

    print(f"[PL_W] Done: total_overlay={len(all_records)} | 2026-27 played={n_played_26} | scheduled={n_sched_26} | sets_fetched={len(fetched_sets)}")
    return {"total_overlay": len(all_records), "played_26": n_played_26, "scheduled_26": n_sched_26, "team_stats": len(team_stats)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Polish TAURON Liga Kobiet (PL_W) 2022-27 (0 PLN)")
    parser.add_argument("--backfill-2022-26", action="store_true")
    parser.add_argument("--max-boxscores", type=int, default=100)
    parser.add_argument("--download-logos", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset-repo", default="")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
    args = parser.parse_args()
    sync_pl_w(
        backfill_2022_26=args.backfill_2022_26,
        max_boxscores=args.max_boxscores,
        download_logos=args.download_logos,
        dry_run=args.dry_run,
        dataset_repo=args.dataset_repo,
        token=args.token,
    )


if __name__ == "__main__":
    main()
