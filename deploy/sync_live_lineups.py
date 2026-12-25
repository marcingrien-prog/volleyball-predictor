r"""
100% FREE Dated Preseason / In-Season Lineup & Team Box-Stats Logger
for Stage-11/12 S7a Roster Transfer Prior + 5-Axis Tactical Radar (PL_M & IT_M).

Writes strictly dated / schema-aligned JSONL files (0.00 PLN, pure Python stdlib):
  - `data_live/live_lineups_pl_m_2026_27.jsonl` (from live PlusLiga stats/protocols)
  - `data_live/live_lineups_it_m_2026_27.jsonl` (from public legavolley.it/classifica/ -> /team/{id})
  - `data_live/live_team_stats_it_m_2026_27.jsonl` (from public legavolley.it/statistiche/?TipoStat=1.4)

Guarantees zero future leakage (`d_j < d_t`) for Stage-11 `CrossLeagueRosterTransferPrior` (S7a).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.external_data_store import (
    DEFAULT_IT_LIVE_PMS_PATH,
    DEFAULT_IT_TEAM_STATS_PATH,
    DEFAULT_LIVE_PMS_PATH,
    read_live_pms_latest,
)
from app.stage9_models.roster_transfer_prior import (
    DEFAULT_LIVE_LINEUPS_IT_PATH,
    DEFAULT_LIVE_LINEUPS_PL_PATH,
)
from deploy.sync_superlega_live import (
    CLASSIFICA_URL,
    DEFAULT_USER_AGENT,
    TEAM_PAGE_URL,
    resolve_it_m_club,
)

LEGAVOLLEY_TEAM_STATS_URL = "https://www.legavolley.it/statistiche/?TipoStat=1.4"
LEGAVOLLEY_PLAYER_SCORERS_URL = "https://www.legavolley.it/statistiche/?TipoStat=1.1"


class _SimpleTableParser(HTMLParser):
    """Minimal stdlib HTML table extractor with link tracking."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: List[List[List[str]]] = []
        self.table_links: List[List[Tuple[str, str]]] = []
        self._cur_t: Optional[List[List[str]]] = None
        self._cur_t_links: Optional[List[Tuple[str, str]]] = None
        self._cur_r: Optional[List[str]] = None
        self._cur_c: Optional[List[str]] = None
        self._cur_a_href: Optional[str] = None
        self._cur_a_txt: Optional[List[str]] = None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        d = dict(attrs)
        if tag == "table":
            self._cur_t = []
            self._cur_t_links = []
        elif tag == "tr" and self._cur_t is not None:
            self._cur_r = []
        elif tag in ("td", "th") and self._cur_r is not None:
            self._cur_c = []
        elif tag == "a" and self._cur_t_links is not None and d.get("href"):
            self._cur_a_href = str(d["href"])
            self._cur_a_txt = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._cur_a_href is not None and self._cur_a_txt is not None:
            txt = " ".join("".join(self._cur_a_txt).split())
            if self._cur_t_links is not None:
                self._cur_t_links.append((self._cur_a_href, txt))
            self._cur_a_href = None
            self._cur_a_txt = None
        elif tag in ("td", "th") and self._cur_c is not None and self._cur_r is not None:
            self._cur_r.append(" ".join("".join(self._cur_c).split()))
            self._cur_c = None
        elif tag == "tr" and self._cur_r is not None and self._cur_t is not None:
            if self._cur_r:
                self._cur_t.append(self._cur_r)
            self._cur_r = None
        elif tag == "table" and self._cur_t is not None:
            self.tables.append(self._cur_t)
            self.table_links.append(self._cur_t_links or [])
            self._cur_t = None
            self._cur_t_links = None

    def handle_data(self, data: str) -> None:
        if self._cur_c is not None:
            self._cur_c.append(data)
        if self._cur_a_txt is not None:
            self._cur_a_txt.append(data)


def _fetch_html(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept-Language": "it-IT,it;q=0.9,en;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _parse_it_float(raw: str) -> Optional[float]:
    s = str(raw or "").strip().replace("%", "").replace(",", ".")
    if not s or s == "-":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _clean_legavolley_player_name(raw_cell: str, role_cell: str) -> str:
    """Convert LegaVolley 'COSCIONE Manuel Palleggiatore' + role -> 'Manuel Coscione'."""
    s = " ".join(str(raw_cell or "").split())
    role = " ".join(str(role_cell or "").split())
    # Strip inline LegaVolley contract date notes like "Centrale dal 09/10/2026" or "fino al ..."
    s = re.sub(r"\b(?:dal|fino\s+al)\s+\d{2}/\d{2}/\d{4}\b", " ", s, flags=re.I)
    if role:
        s = re.sub(re.escape(role), " ", s, flags=re.I)
    s = " ".join(s.split())
    if not s:
        return ""
    tokens = s.split()
    if len(tokens) < 2:
        return s.title()
    surname_parts: List[str] = []
    given_parts: List[str] = []
    for tok in tokens:
        alpha = "".join(ch for ch in tok if ch.isalpha())
        if alpha and alpha.isupper() and not given_parts:
            surname_parts.append(tok.title())
        else:
            given_parts.append(tok.title() if tok.isupper() else tok)
    if surname_parts and given_parts:
        return " ".join(given_parts + surname_parts)
    return " ".join(tok.title() if tok.isupper() else tok for tok in tokens)


def append_dated_lineup_snapshots(records: List[Dict[str, Any]], path: Path) -> int:
    if not records:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_keys = set()
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                r = json.loads(s)
                existing_keys.add((str(r.get("club_id")), str(r.get("recorded_date")), str(r.get("source"))))
            except json.JSONDecodeError:
                continue
    added = 0
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            k = (str(r.get("club_id")), str(r.get("recorded_date")), str(r.get("source")))
            if k in existing_keys:
                continue
            existing_keys.add(k)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            added += 1
    return added


def snapshot_pl_m_lineups_from_live_pms(recorded_date: str) -> int:
    live_pms = read_live_pms_latest(DEFAULT_LIVE_PMS_PATH)
    if not live_pms:
        return 0
    by_club: Dict[str, List[str]] = {}
    for rec in live_pms.values():
        cid = str(rec.get("club_id") or "")
        pname = str(rec.get("player_name") or "").strip()
        if cid and pname:
            by_club.setdefault(cid, []).append(pname)
    rows = [
        {
            "club_id": cid,
            "recorded_date": recorded_date,
            "players": sorted(set(names)),
            "source": "live_pms_snapshot",
        }
        for cid, names in sorted(by_club.items())
        if len(names) >= 6
    ]
    return append_dated_lineup_snapshots(rows, DEFAULT_LIVE_LINEUPS_PL_PATH)


def parse_it_m_team_stats_html(html: str, recorded_at_utc: Optional[str] = None) -> List[Dict[str, Any]]:
    """Parse legavolley.it/statistiche/?TipoStat=1.4 into PL_M-compatible box_stats JSONL rows."""
    tp = _SimpleTableParser()
    tp.feed(html)
    ts = recorded_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out: List[Dict[str, Any]] = []
    seen_cids = set()

    target_table: Optional[List[List[str]]] = None
    for tbl in tp.tables:
        if len(tbl) >= 10 and any(len(r) >= 24 for r in tbl):
            target_table = tbl
            break
    if not target_table:
        return out

    for row in target_table:
        if len(row) < 24:
            continue
        team_raw = row[0].strip()
        if not team_raw or team_raw.lower() in ("club", "squadra", "tot"):
            continue
        cid = resolve_it_m_club(team_raw)
        if not cid or cid == "it_m_unknown" or cid in seen_cids:
            continue

        matches = _parse_it_float(row[1])
        sets = _parse_it_float(row[2])
        points = _parse_it_float(row[3])
        srv_tot = _parse_it_float(row[5])
        srv_err = _parse_it_float(row[7])
        aces_per_set = _parse_it_float(row[8])
        rec_tot = _parse_it_float(row[10])
        rec_err = _parse_it_float(row[11])
        rec_neg = _parse_it_float(row[12])
        rec_perf_pct = _parse_it_float(row[14])
        att_perf_pct = _parse_it_float(row[20])
        blk_per_set = _parse_it_float(row[23])

        if sets is None or sets <= 0 or att_perf_pct is None or blk_per_set is None:
            continue

        serve_err_pct = round(100.0 * srv_err / srv_tot, 2) if (srv_tot and srv_tot > 0 and srv_err is not None) else 18.0
        # DataVolley positive reception = (Tot - Err - Neg) / Tot
        if rec_tot and rec_tot > 0 and rec_err is not None and rec_neg is not None:
            rec_pos_pct = round(100.0 * max(0.0, rec_tot - rec_err - rec_neg) / rec_tot, 2)
        else:
            rec_pos_pct = round(float(rec_perf_pct or 20.0) * 2.2, 2)

        seen_cids.add(cid)
        out.append(
            {
                "club_id": cid,
                "team": team_raw,
                "matches": int(round(matches or 0)),
                "sets": int(round(sets)),
                "points": int(round(points or 0)),
                "aces_per_set": round(float(aces_per_set or 0.0), 2),
                "serve_err_pct": serve_err_pct,
                "rec_pos_pct": rec_pos_pct,
                "rec_perf_pct": round(float(rec_perf_pct or 0.0), 2),
                "att_perf_pct": round(float(att_perf_pct), 2),
                "blk_per_set": round(float(blk_per_set), 2),
                "season": "2026-27",
                "source": "legavolley.it/statistiche/?TipoStat=1.4",
                "recorded_at_utc": ts,
            }
        )
    out.sort(key=lambda r: r["club_id"])
    return out


def snapshot_it_m_team_stats_from_legavolley(
    path: Path = DEFAULT_IT_TEAM_STATS_PATH,
) -> int:
    """Fetch public SuperLega 2026-27 team box stats from legavolley.it for 5-Axis Tactical Radar."""
    html = _fetch_html(LEGAVOLLEY_TEAM_STATS_URL)
    rows = parse_it_m_team_stats_html(html)
    if not rows:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def snapshot_it_m_lineups_from_legavolley(
    recorded_date: str,
    path: Path = DEFAULT_LIVE_LINEUPS_IT_PATH,
    rate_limit_s: float = 0.20,
) -> int:
    """Fetch current 2026-27 SuperLega rosters from legavolley.it/classifica/ -> /team/{id}."""
    html_c = _fetch_html(CLASSIFICA_URL)
    tp_c = _SimpleTableParser()
    tp_c.feed(html_c)

    # Extract unique (team_id, club_id) pairs from the SuperLega standings table (first table with >=10 team links)
    team_pairs: List[Tuple[str, str]] = []
    seen_cids = set()
    for links in tp_c.table_links:
        cand: List[Tuple[str, str]] = []
        cand_cids = set()
        for href, txt in links:
            m = re.search(r"/team/(\d+)", href)
            if not m or not txt:
                continue
            cid = resolve_it_m_club(txt)
            if cid and cid != "it_m_unknown" and cid not in cand_cids:
                cand.append((m.group(1), cid))
                cand_cids.add(cid)
        if len(cand) >= 12:
            team_pairs = cand
            seen_cids = cand_cids
            break

    # Fallback 1: scan full classifica page so all 12 SuperLega clubs (including Milano/Prata) are captured
    if len(team_pairs) < 12:
        for m in re.finditer(r'href=["\'][^"\']*/team/(\d+)[^"\']*["\'][^>]*>([^<]+)<', html_c, re.I):
            tid, txt = m.group(1), " ".join(m.group(2).split())
            cid = resolve_it_m_club(txt)
            if cid and cid != "it_m_unknown" and cid not in seen_cids:
                team_pairs.append((tid, cid))
                seen_cids.add(cid)
            if len(team_pairs) >= 12:
                break

    # Fallback 2: query legavolley.it/squadre/ directly if any SuperLega club (e.g. Milano/Prata) was missed
    if len(team_pairs) < 12:
        try:
            html_sq = _fetch_html("https://www.legavolley.it/squadre/")
            for m in re.finditer(r'href=["\'][^"\']*/team/(\d+)[^"\']*["\'][^>]*>([^<]+)<', html_sq, re.I):
                tid, txt = m.group(1), " ".join(m.group(2).split())
                cid = resolve_it_m_club(txt)
                if cid and cid != "it_m_unknown" and cid not in seen_cids:
                    team_pairs.append((tid, cid))
                    seen_cids.add(cid)
                if len(team_pairs) >= 12:
                    break
        except Exception:
            pass

    rows: List[Dict[str, Any]] = []
    for tid, cid in team_pairs:
        try:
            html_t = _fetch_html(TEAM_PAGE_URL.format(team_id=tid))
        except Exception:
            continue
        tp_t = _SimpleTableParser()
        tp_t.feed(html_t)
        players: List[str] = []
        for tbl in tp_t.tables:
            if not tbl or len(tbl) < 5:
                continue
            hdr = " ".join(tbl[0]).lower()
            if any(k in hdr for k in ("player", "ruolo", "giocatore", "atleta", "nome", "cognome")):
                for r in tbl[1:]:
                    if len(r) >= 4:
                        pname = _clean_legavolley_player_name(r[2], r[3])
                    elif len(r) >= 3:
                        pname = _clean_legavolley_player_name(r[1], r[2])
                    else:
                        pname = ""
                    if pname and len(pname.split()) >= 2:
                        players.append(pname)
                if len(players) >= 6:
                    break
        if len(players) >= 6:
            rows.append(
                {
                    "club_id": cid,
                    "recorded_date": recorded_date,
                    "players": sorted(set(players)),
                    "source": f"legavolley_team_{tid}",
                }
            )
        if rate_limit_s > 0:
            time.sleep(rate_limit_s)

    return append_dated_lineup_snapshots(rows, path)


def snapshot_it_m_live_pms_from_legavolley(
    path: Path = DEFAULT_IT_LIVE_PMS_PATH,
) -> int:
    """
    Scrape 100% FREE public SuperLega player scoring rankings (`legavolley.it/statistiche/?TipoStat=1.1`)
    into `data_live/live_pms_it_m_2026_27.jsonl` (mirrors PL_M `live_pms_pl_m_2026_27.jsonl` schema for AI VORP shocks).
    """
    from app.ai_guardrails import norm_ascii

    try:
        html = _fetch_html(LEGAVOLLEY_PLAYER_SCORERS_URL, timeout=20)
    except Exception:
        return 0
    tp = _SimpleTableParser()
    tp.feed(html)
    best_tbl: List[List[str]] = []
    for tbl in tp.tables:
        if len(tbl) > len(best_tbl) and len(tbl) >= 15:
            best_tbl = tbl
    if not best_tbl:
        return 0

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    recs: Dict[str, Dict[str, Any]] = {}
    rank_idx = 0
    for row in best_tbl[1:]:
        if len(row) < 5:
            continue
        # Typical columns: Pos | Giocatore | Squadra | Partite | Set | Punti ...
        name_raw = str(row[1] or "").strip()
        club_raw = str(row[2] or "").strip()
        if not name_raw or len(name_raw) < 3:
            continue
        cid = resolve_it_m_club(club_raw)
        if not cid or cid == "it_m_unknown":
            continue
        rank_idx += 1
        p_norm = norm_ascii(name_raw)
        if not p_norm:
            continue
        sets_val = _parse_it_float(row[4]) if len(row) > 4 else None
        pts_val = _parse_it_float(row[5]) if len(row) > 5 else None
        pkey = f"{cid}::{p_norm}"
        recs[pkey] = {
            "player_key": pkey,
            "club_id": cid,
            "team": club_raw,
            "player_name": name_raw,
            "player_norm": p_norm,
            "position_pl": "",
            "score_rank": rank_idx,
            "sets": int(round(sets_val)) if sets_val is not None else None,
            "points": int(round(pts_val)) if pts_val is not None else None,
            "season": "2026-27",
            "league_id": "IT_M",
            "source": "legavolley.it/statistiche/?TipoStat=1.1",
            "recorded_at_utc": now_iso,
        }
    if not recs:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in recs.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(recs)


def main() -> None:
    import os

    from app.persistence import LivePersistenceSync

    parser = argparse.ArgumentParser(description="0-PLN Dated Lineup & Team Stats Logger for Stage-11/12")
    parser.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    parser.add_argument("--skip-it-web", action="store_true", help="Skip live HTTP fetch from legavolley.it")
    parser.add_argument("--dataset-repo", default="", help="Optional private HF Dataset repo to sync snapshots")
    args = parser.parse_args()
    n_pl = snapshot_pl_m_lineups_from_live_pms(args.date)
    print(f"[LINEUPS] PL_M snapshots added ({args.date}): {n_pl} -> {DEFAULT_LIVE_LINEUPS_PL_PATH.name}")
    n_it_stats = 0
    n_it_lu = 0
    n_it_pms = 0
    if not args.skip_it_web:
        n_it_stats = snapshot_it_m_team_stats_from_legavolley()
        print(f"[STATS]   IT_M team box_stats saved: {n_it_stats} clubs -> {DEFAULT_IT_TEAM_STATS_PATH.name}")
        n_it_lu = snapshot_it_m_lineups_from_legavolley(args.date)
        print(f"[LINEUPS] IT_M snapshots added ({args.date}): {n_it_lu} -> {DEFAULT_LIVE_LINEUPS_IT_PATH.name}")
        n_it_pms = snapshot_it_m_live_pms_from_legavolley()
        print(f"[PMS]     IT_M live player rankings saved: {n_it_pms} players -> {DEFAULT_IT_LIVE_PMS_PATH.name}")

    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    if args.dataset_repo and hf_token:
        sync = LivePersistenceSync(storage_backend="hf_dataset", hf_dataset_repo=args.dataset_repo, hf_token=hf_token)
        for p_sync, cnt in (
            (DEFAULT_LIVE_LINEUPS_PL_PATH, n_pl),
            (DEFAULT_IT_TEAM_STATS_PATH, n_it_stats),
            (DEFAULT_LIVE_LINEUPS_IT_PATH, n_it_lu),
            (DEFAULT_IT_LIVE_PMS_PATH, n_it_pms),
        ):
            if p_sync.exists() and cnt > 0:
                ok = sync.push_file(p_sync, f"Sync {p_sync.name} ({args.date}, +{cnt})")
                print(f"[HF]      push {p_sync.name}: {'OK' if ok else 'FAILED'}")


if __name__ == "__main__":
    main()
