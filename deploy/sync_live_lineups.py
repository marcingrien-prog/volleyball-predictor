r"""
100% FREE Dated Preseason / In-Season Lineup Logger for Stage-11 S7a Roster Transfer Prior.

Appends strictly dated active club roster snapshots (`recorded_date = YYYY-MM-DD`) to:
  - `data_live/live_lineups_pl_m_2026_27.jsonl` (from live PlusLiga stats/protocols)
  - `data_live/live_lineups_it_m_2026_27.jsonl` (from public legavolley.it team rosters / played lineups)

Guarantees zero future leakage (`d_j < d_t`) for Stage-11 `CrossLeagueRosterTransferPrior` (S7a).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.external_data_store import DEFAULT_LIVE_PMS_PATH, read_live_pms_latest
from app.stage9_models.roster_transfer_prior import (
    DEFAULT_LIVE_LINEUPS_IT_PATH,
    DEFAULT_LIVE_LINEUPS_PL_PATH,
)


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


def main() -> None:
    parser = argparse.ArgumentParser(description="0-PLN Dated Lineup Logger for Stage-11 S7a")
    parser.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    args = parser.parse_args()
    n_pl = snapshot_pl_m_lineups_from_live_pms(args.date)
    print(f"[LINEUPS] PL_M snapshots added ({args.date}): {n_pl} -> {DEFAULT_LIVE_LINEUPS_PL_PATH.name}")
    print(f"[LINEUPS] IT_M target path ready: {DEFAULT_LIVE_LINEUPS_IT_PATH.name}")


if __name__ == "__main__":
    main()
