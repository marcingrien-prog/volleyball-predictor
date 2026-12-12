r"""
Automated PlusLiga 2026-27 Live Results Sync + Glicko-2 Re-Run + HF Static PWA Publisher.

Safely fetches finished matches from `plusliga.pl` (tour 53 = 2026-27), validates strict Bo5
physics (`parse_and_validate_bo5_sets`), ignores in-progress matches (e.g. `1:0`, `2:1`),
detects walkovers (`25:0, 25:0, 25:0` -> excluded from Glicko-2), detects rescheduled dates,
runs the ~0.6s stateless Stage 3 re-run (`run_pl_m_live_update`), backs up `live_results` to the
private HF Dataset, and republishes the 0-PLN 24/7 Static PWA to Hugging Face Static Spaces.

Usage:
  # Safe preview (no writes, no upload):
  .\.venv\Scripts\python.exe deploy\sync_plusliga_live.py --dry-run

  # Full sync + update local data_live/ + push to private HF Dataset & Static Space:
  .\.venv\Scripts\python.exe deploy\sync_plusliga_live.py `
      --space-repo Stopiszon/plusliga-predictor `
      --dataset-repo Stopiszon/plusliga-live-data
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
import urllib.request
from html import unescape
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ai_insights_store import DEFAULT_AI_CALIBRATION_STATE_PATH, DEFAULT_AI_INSIGHTS_PATH
from app.persistence import LivePersistenceSync
from app.runtime_paths import ensure_portable_project_root

ensure_portable_project_root()

from deploy.deploy_hf_static import build_static_bundle
from src.stage2.live_store import (
    DEFAULT_LIVE_RESULTS_PATH,
    append_live_result,
    load_pl_m_with_live_overlay,
    parse_and_validate_bo5_sets,
)
from src.stage2.live_update import LIVE_OUTPUT_DIR, STAGE3_DIR, run_pl_m_live_update

TOUR_URLS = (
    "https://www.plusliga.pl/games/tour/53/nocookies/1.html",
    "https://www.tauronliga.pl/games/tour/53/nocookies/1.html",
)
MATCH_PAGE_URL = "https://www.plusliga.pl/games/action/show/id/{gid}.html"
PL_MONTHS = {
    "sty": "01", "lut": "02", "mar": "03", "kwi": "04",
    "maj": "05", "cze": "06", "lip": "07", "sie": "08",
    "wrz": "09", "paź": "10", "paz": "10", "lis": "11", "gru": "12",
}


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


def parse_tour_html(html: str, season: str = "2026-27") -> List[Dict[str, Any]]:
    """Parse all match cards from PlusLiga tour 53 HTML."""
    # Extract slider set scores if present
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


def _extract_set_scores_from_tags(tags: Dict[str, str]) -> List[str]:
    sets: List[str] = []
    for s_num in range(1, 6):
        pa = _parse_int(tags.get(f"set{s_num}pointsTeamA", ""))
        pb = _parse_int(tags.get(f"set{s_num}pointsTeamB", ""))
        if pa is not None and pb is not None and (pa > 0 or pb > 0):
            sets.append(f"{pa}:{pb}")
    return sets


def fetch_match_set_scores(gid: str) -> List[str]:
    """Fetch exact small set points (e.g. ['21:25','24:26','17:25']) from individual match page."""
    try:
        html = fetch_html(MATCH_PAGE_URL.format(gid=gid), timeout=15)
        tags = dict(re.findall(r'data-synced-games-content="([^"]+)"[^>]*>\s*([^<]*?)\s*<', html))
        return _extract_set_scores_from_tags(tags)
    except Exception:
        return []


def is_walkover_sets(set_scores: List[str]) -> bool:
    """Detect technical walkover (three 25:0 or 0:25 sets) so Glicko-2 is never poisoned."""
    if len(set_scores) != 3:
        return False
    return all(s.strip() in ("25:0", "0:25") for s in set_scores)


def discover_live_updates(
    tour_matches: List[Dict[str, Any]],
    live_path: Path = DEFAULT_LIVE_RESULTS_PATH,
    fetch_details: bool = True,
) -> List[Dict[str, Any]]:
    """
    Compare parsed tour matches against current played & scheduled state (`matches_clean` + `live_path`)
    and return validated records ready to append via `append_live_result()`.
    """
    _, sched, _ = load_pl_m_with_live_overlay(live_path)
    sched_by_id = {str(r["match_id"]): r for r in sched.to_dict(orient="records")}

    records_to_add: List[Dict[str, Any]] = []
    for m in tour_matches:
        mid = m["match_id"]
        if mid not in sched_by_id:
            continue
        srow = sched_by_id[mid]
        hs = m["home_sets"]
        as_ = m["away_sets"]

        # Finished Bo5 match? (Ignore in-progress scores like 1:0, 2:1, 2:2!)
        if hs is not None and as_ is not None and max(hs, as_) == 3 and min(hs, as_) in (0, 1, 2):
            set_scores = list(m["set_scores"] or [])
            if len(set_scores) != (hs + as_) and fetch_details:
                set_scores = fetch_match_set_scores(m["gid"])

            if set_scores and is_walkover_sets(set_scores):
                records_to_add.append(
                    {
                        "match_id": mid,
                        "status": "walkover",
                        "date": m["date"] or str(srow["date"]),
                        "source": "plusliga.pl/auto_sync",
                    }
                )
                continue

            # Validate small set scores if available; if temporarily incomplete on site, keep set score only
            valid_sets: Optional[List[str]] = None
            if set_scores:
                try:
                    parse_and_validate_bo5_sets(hs, as_, set_scores)
                    valid_sets = set_scores
                except ValueError:
                    valid_sets = None

            rec: Dict[str, Any] = {
                "match_id": mid,
                "status": "played",
                "date": m["date"] or str(srow["date"]),
                "home_sets": int(hs),
                "away_sets": int(as_),
                "source": "plusliga.pl/auto_sync",
            }
            if valid_sets:
                rec["set_scores"] = valid_sets
            records_to_add.append(rec)
            continue

        # Detect rescheduled date for an unplayed fixture
        if m["date"] and str(srow["date"]) != str(m["date"]):
            records_to_add.append(
                {
                    "match_id": mid,
                    "status": "rescheduled",
                    "rescheduled_date": str(m["date"]),
                    "source": "plusliga.pl/auto_sync",
                }
            )

    return records_to_add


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

    if persistence.is_hf_active and not args.dry_run:
        sync_info = persistence.pull_on_startup(
            [live_path, DEFAULT_AI_INSIGHTS_PATH, DEFAULT_AI_CALIBRATION_STATE_PATH]
        )
        print(f"[SYNC-PULL] HF Dataset pull: {sync_info}")

    print("[FETCH] Pobieranie terminarza i wynikow PlusLigi 2026-27 (tour 53)...")
    html = fetch_tour_html_with_fallback()
    tour_matches = parse_tour_html(html)
    print(f"[FETCH] Sparsowano {len(tour_matches)} spotkan ze strony PlusLigi.")

    new_records = discover_live_updates(tour_matches, live_path=live_path, fetch_details=True)
    print(f"[DIFF] Wykryto {len(new_records)} nowych zdarzen live (zakonczone mecze / przelozenia / walkowery).")
    for r in new_records:
        if r["status"] == "played":
            print(f"  + PLAYED {r['match_id']} ({r['date']}): {r['home_sets']}:{r['away_sets']} sets={r.get('set_scores')}")
        else:
            print(f"  + {r['status'].upper()} {r['match_id']}: {r}")

    if args.dry_run:
        print("[DRY-RUN] Zakonczono bez zapisu i bez publikacji.")
        return

    if not new_records and not args.force_publish:
        print("[NOOP] Brak nowych wynikow od ostatniego przeliczenia — aplikacja jest juz aktualna.")
        return

    if new_records:
        persistence.backup_file(live_path)
        for rec in new_records:
            append_live_result(rec, live_path=live_path)
    if (new_records or args.force_publish) and persistence.is_hf_active and live_path.exists():
        persistence.push_file(live_path, f"Sync PlusLiga live results ({len(new_records)} new)")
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
                commit_message=f"Auto-update PlusLiga ({aud['pl_m_2026_27_played_total']} played, {aud['pl_m_2026_27_upcoming_total']} upcoming)",
            )
        slug = args.space_repo.replace("/", "-").lower()
        print(f"[PUBLISHED] Aplikacja na telefonie zaktualizowana: https://{slug}.static.hf.space")


if __name__ == "__main__":
    main()
