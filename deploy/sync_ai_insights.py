r"""
100% FREE Automated AI Match Intelligence Sync & Static PWA Publisher for PlusLiga 2026-27.

Runs strictly within a smart pre-match horizon (`T - 4 days .. T - 1.5h`) with adaptive TTL:
  - > 4 days out: skipped (0 API calls wasted on distant matches!)
  - 24h .. 96h out: refreshed every 36h
  - 8h .. 24h out: refreshed every 16h
  - 1.5h .. 8h out (Matchday Final): refreshed every 2.5h
  - < 1.5h out or started: frozen (protects clean pre-match A/B evaluation!)

100% FREE by default:
  - Uses multi-source Polish volleyball web collector (Polsat Sport RSS, PlusLiga.pl, Google News PL RSS)
  - Uses Gemini Free Tier (`GEMINI_API_KEY`) when configured (0 PLN, no credit card!)
  - Gracefully falls back to deterministic 1C + Polish RSS links when `GEMINI_API_KEY` is absent (0 PLN)

Usage:
  # Preview which matches are due for analysis (no writes, no upload):
  .\.venv\Scripts\python.exe deploy\sync_ai_insights.py --dry-run

  # Full sync + HF Dataset backup + HF Static Space publish:
  .\.venv\Scripts\python.exe deploy\sync_ai_insights.py `
      --space-repo Stopiszon/plusliga-predictor `
      --dataset-repo Stopiszon/plusliga-live-data
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.runtime_paths import ensure_portable_project_root

ensure_portable_project_root()

from app.ai_analyzer import MatchAiAnalyzer
from app.ai_guardrails import compute_kickoff_utc, parse_iso_utc
from app.ai_insights_store import (
    DEFAULT_AI_CALIBRATION_STATE_PATH,
    DEFAULT_AI_INSIGHTS_PATH,
    append_ai_insight,
    read_ai_insights_latest,
    read_calibration_state,
)
from app.persistence import LivePersistenceSync
from app.service import AppConfig, VolleyballAppService
from deploy.deploy_hf_static import build_static_bundle
from src.stage2.live_store import DEFAULT_LIVE_RESULTS_PATH


def _ttl_hours_for_horizon(hours_to_kickoff: float) -> Optional[float]:
    if hours_to_kickoff < 1.5:
        return None  # Frozen before kickoff (prevents leakage)
    if hours_to_kickoff <= 8.0:
        return 2.5
    if hours_to_kickoff <= 24.0:
        return 16.0
    if hours_to_kickoff <= 96.0:
        return 36.0
    return None  # Too far in the future (> 4 days)


def select_due_matches(
    svc: VolleyballAppService,
    *,
    existing_insights: dict,
    horizon_days: int = 4,
    only_match_id: Optional[str] = None,
    force_refresh: bool = False,
    now_utc: Optional[datetime] = None,
) -> List[str]:
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    up_df = svc._sorted_upcoming_df()
    due: List[str] = []

    for r in up_df.itertuples(index=False):
        mid = str(r.match_id)
        if only_match_id and mid != only_match_id:
            continue
        t_raw = getattr(r, "time", "")
        t_str = "" if (t_raw is None or str(t_raw).lower() == "nan") else str(t_raw).strip()
        kickoff_utc, _ = compute_kickoff_utc(str(r.date), t_str)
        hours_left = (kickoff_utc - now).total_seconds() / 3600.0

        if only_match_id:
            if hours_left >= 0.25 or force_refresh:
                due.append(mid)
            continue

        if hours_left > horizon_days * 24.0:
            continue
        ttl_h = _ttl_hours_for_horizon(hours_left)
        if ttl_h is None:
            continue

        prev = existing_insights.get(mid)
        if prev is None or force_refresh:
            due.append(mid)
            continue

        prev_dt = parse_iso_utc(prev.get("generated_at_utc"))
        if prev_dt is None or (now - prev_dt) >= timedelta(hours=ttl_h):
            due.append(mid)

    return due


def main() -> None:
    parser = argparse.ArgumentParser(description="100% FREE AI Match Analyzer sync for PlusLiga 2026-27")
    parser.add_argument("--horizon-days", type=int, default=4, help="Analyze matches within next N days (default: 4)")
    parser.add_argument("--match-id", default="", help="Optional single match_id to refresh")
    parser.add_argument("--mode", choices=("auto", "rss_only", "hybrid"), default="auto")
    parser.add_argument("--space-repo", default=os.environ.get("HF_SPACE_REPO", ""))
    parser.add_argument("--dataset-repo", default=os.environ.get("HF_DATASET_REPO", ""))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force-refresh", action="store_true")
    parser.add_argument("--force-publish", action="store_true")
    args = parser.parse_args()

    token = (args.token or "").strip().strip('"').strip("'")
    if not args.dry_run and (args.space_repo or args.dataset_repo):
        if not re.fullmatch(r"hf_[A-Za-z0-9]{20,}", token):
            raise SystemExit(
                "[BLAD] Nieprawidlowy lub brakujacy HF_TOKEN (wymagany do zapisu na HF Dataset/Space)."
            )

    persistence = LivePersistenceSync(
        storage_backend="hf_dataset" if (args.dataset_repo and token) else "local",
        hf_dataset_repo=args.dataset_repo or None,
        hf_token=token or None,
        enable_backups=True,
    )

    if persistence.is_hf_active and not args.dry_run:
        sync_info = persistence.pull_on_startup(
            [DEFAULT_LIVE_RESULTS_PATH, DEFAULT_AI_INSIGHTS_PATH, DEFAULT_AI_CALIBRATION_STATE_PATH]
        )
        print(f"[SYNC-PULL] HF Dataset pull: {sync_info}")

    cfg = AppConfig(persistence=LivePersistenceSync(storage_backend="local", enable_backups=True))
    svc = VolleyballAppService(config=cfg)
    svc.initialize()

    existing = read_ai_insights_latest(DEFAULT_AI_INSIGHTS_PATH)
    cal_state = read_calibration_state(DEFAULT_AI_CALIBRATION_STATE_PATH)
    active_lam = 0.0 if cal_state.get("mode") == "shadow" else float(cal_state.get("active_lambda", 1.0))

    due_ids = select_due_matches(
        svc,
        existing_insights=existing,
        horizon_days=args.horizon_days,
        only_match_id=(args.match_id.strip() or None),
        force_refresh=args.force_refresh,
    )
    print(
        f"[AI-SYNC] Kandydaci w oknie {args.horizon_days}d: {len(due_ids)} meczow "
        f"(tryb={args.mode}, cal={cal_state.get('mode')}, lambda={active_lam}, "
        f"api_key={'SET' if (os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')) else 'FREE_FALLBACK'})"
    )
    for mid in due_ids:
        det = svc.get_match_detail(mid)
        print(f"  -> {mid}: {det['date']} {det['time']} | {det['home_team']} vs {det['away_team']}")

    if args.dry_run:
        print("[DRY-RUN] Zakonczono bez wywolan API i bez publikacji.")
        return

    if not due_ids and not args.force_publish:
        print("[NOOP] Brak meczow wymagajacych odswiezenia analizy AI.")
        return

    analyzer = MatchAiAnalyzer()
    up_by_id = svc._sorted_upcoming_df().set_index("match_id", drop=False)
    updated = 0

    for mid in due_ids:
        row = up_by_id.loc[mid]
        det = svc.get_match_detail(mid)
        rec = analyzer.analyze_match(
            row=row,
            match_detail=det,
            set_model=svc._set_model,
            tp_model=svc._tp_model,
            mode=args.mode,
            ai_lambda=active_lam,
        )
        persistence.backup_file(DEFAULT_AI_INSIGHTS_PATH)
        saved = append_ai_insight(rec, DEFAULT_AI_INSIGHTS_PATH)
        updated += 1
        print(
            f"  [OK] {mid} ({saved['grounding_mode']}): "
            f"delta_logit={saved['effective_delta_logit']:+.4f} | "
            f"factors={len(saved['factors_accepted'])} | sources={len(saved['sources'])}"
        )

    if updated > 0 and persistence.is_hf_active and DEFAULT_AI_INSIGHTS_PATH.exists():
        persistence.push_file(DEFAULT_AI_INSIGHTS_PATH, f"AI Match Insights sync ({updated} matches)")
        print(f"[SYNC-PUSH] Zaktualizowano prywatny Dataset: {args.dataset_repo}")

    if args.space_repo and (updated > 0 or args.force_publish):
        from huggingface_hub import HfApi  # type: ignore

        with tempfile.TemporaryDirectory(prefix="hf_plusliga_ai_") as tmp:
            stage_dir = Path(tmp)
            build_static_bundle(stage_dir)
            bundle_kb = (stage_dir / "static" / "bundle.json").stat().st_size / 1024.0
            print(f"[STAGE] Zbudowano bundle.json z analizami AI: {bundle_kb:.1f} KB")
            api = HfApi(token=token)
            api.upload_folder(
                folder_path=str(stage_dir),
                repo_id=args.space_repo,
                repo_type="space",
                commit_message=f"Auto-update AI Match Insights ({updated} matches analyzed, 0 PLN)",
            )
        slug = args.space_repo.replace("/", "-").lower()
        print(f"[PUBLISHED] Aplikacja zaktualizowana: https://{slug}.static.hf.space")


if __name__ == "__main__":
    main()
