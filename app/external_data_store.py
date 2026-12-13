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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from app.runtime_paths import resolve_app_root

DATA_LIVE_DIR = resolve_app_root() / "data_live"
DEFAULT_SET_SCORES_BACKFILL_PATH = DATA_LIVE_DIR / "live_set_scores_backfill_2026_27.jsonl"
DEFAULT_LIVE_PMS_PATH = DATA_LIVE_DIR / "live_pms_pl_m_2026_27.jsonl"
DEFAULT_PREMATCH_LINEUPS_PATH = DATA_LIVE_DIR / "prematch_lineups_pl_m_2026_27.jsonl"
DEFAULT_EXTERNAL_CUPS_PATH = DATA_LIVE_DIR / "external_cups_pl_m_2026_27.jsonl"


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


def all_external_live_paths() -> List[Path]:
    return [
        DEFAULT_SET_SCORES_BACKFILL_PATH,
        DEFAULT_LIVE_PMS_PATH,
        DEFAULT_PREMATCH_LINEUPS_PATH,
        DEFAULT_EXTERNAL_CUPS_PATH,
    ]
