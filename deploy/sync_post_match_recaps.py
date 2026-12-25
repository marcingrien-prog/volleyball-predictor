r"""
Post-match AI recaps sync (0 PLN): enriches freshly finished PlusLiga 2026-27 matches with a validated
Gemini narrative built ONLY from verified facts + real Polish post-match articles, then republishes the PWA.

The deterministic recap (verdict, causal signals, lesson) is ALWAYS present in the bundle (no key needed);
this script only adds the optional, guard-validated Gemini narrative + real source links.

Usage:
    python deploy/sync_post_match_recaps.py --days 10 --max-llm 8 [--space-repo ... --dataset-repo ...] [--dry-run]
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.runtime_paths import ensure_portable_project_root

ensure_portable_project_root()

from app.ai_analyzer import DEFAULT_FAST_MODEL, DEFAULT_PRIMARY_MODEL, PolishVolleyballNewsCollector
from app.ai_guardrails import parse_iso_utc
from app.ai_insights_store import DEFAULT_AI_CALIBRATION_STATE_PATH, DEFAULT_AI_INSIGHTS_PATH
from app.external_data_store import (
    DEFAULT_IT_POST_MATCH_RECAPS_PATH,
    DEFAULT_POST_MATCH_RECAPS_PATH,
    all_external_live_paths,
)
from app.it_service import build_it_m_post_match_recaps
from app.persistence import LivePersistenceSync
from app.post_match_recaps import (
    append_post_match_recap,
    generate_llm_recap,
    read_post_match_recaps_latest,
)
from app.service import AppConfig, VolleyballAppService
from deploy.deploy_hf_static import build_static_bundle
from src.stage2.live_store import DEFAULT_LIVE_RESULTS_PATH


def _post_match_sources(collector: PolishVolleyballNewsCollector, diag: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Real Polish articles published on/after the match day (closed registry S1..Sn)."""
    items = collector.collect_for_match(
        home_club_id=diag["home_club_id"],
        home_team=diag["home_team"],
        away_club_id=diag["away_club_id"],
        away_team=diag["away_team"],
        max_sources=6,
        enrich_top=4,
    )
    out: List[Dict[str, Any]] = []
    for it in items:
        pub = parse_iso_utc(it.published_at_utc)
        if pub is None or pub.date().isoformat() < diag["date"]:
            continue
        out.append(
            {
                "id": f"S{len(out) + 1}",
                "title": it.title,
                "url": it.url,
                "domain": it.domain,
                "published_at_utc": it.published_at_utc,
                "snippet": it.snippet or "",
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Post-match AI recaps (0 PLN, PL_M + IT_M)")
    ap.add_argument("--league", choices=["PL_M", "IT_M", "both"], default="both")
    ap.add_argument("--days", type=int, default=10, help="Enrich matches finished in the last N days")
    ap.add_argument("--max-llm", type=int, default=8, help="Max Gemini calls per run (free-tier budget)")
    ap.add_argument("--match-id", default="")
    ap.add_argument("--force-refresh", action="store_true")
    ap.add_argument("--space-repo", default=os.environ.get("HF_SPACE_REPO", ""))
    ap.add_argument("--dataset-repo", default=os.environ.get("HF_DATASET_REPO", ""))
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
    ap.add_argument("--force-publish", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    token = (args.token or "").strip().strip('"').strip("'")
    persistence = LivePersistenceSync(
        storage_backend="hf_dataset" if (args.dataset_repo and token) else "local",
        hf_dataset_repo=args.dataset_repo or None,
        hf_token=token or None,
        enable_backups=True,
    )
    if persistence.is_hf_active and not args.dry_run:
        info = persistence.pull_on_startup(
            [DEFAULT_LIVE_RESULTS_PATH, DEFAULT_AI_INSIGHTS_PATH, DEFAULT_AI_CALIBRATION_STATE_PATH, *all_external_live_paths()]
        )
        print(f"[SYNC-PULL] {info}")

    leagues = ["PL_M", "IT_M"] if args.league == "both" else [args.league]
    cutoff = (datetime.now(timezone.utc) - timedelta(days=args.days)).date().isoformat()
    todo: List[tuple[str, Path, Dict[str, Any]]] = []

    if "PL_M" in leagues:
        svc = VolleyballAppService(config=AppConfig(persistence=LivePersistenceSync(storage_backend="local", enable_backups=True)))
        svc.initialize()
        recaps_pl = svc.get_post_match_recaps()
        stored_pl = read_post_match_recaps_latest(DEFAULT_POST_MATCH_RECAPS_PATH)
        print(f"[RECAPS PL_M] Deterministyczne podsumowania: {len(recaps_pl)} meczow 2026-27")
        for mid, r in recaps_pl.items():
            if args.match_id and mid != args.match_id:
                continue
            if not args.match_id and r["date"] < cutoff:
                continue
            old = stored_pl.get(mid)
            if old and old.get("score") == r["actual"]["score"] and old.get("narrative", {}).get("mode") == "gemini" and not args.force_refresh:
                continue
            todo.append(("PL_M", DEFAULT_POST_MATCH_RECAPS_PATH, r))

    if "IT_M" in leagues:
        recaps_it = build_it_m_post_match_recaps(force_refresh=True)
        stored_it = read_post_match_recaps_latest(DEFAULT_IT_POST_MATCH_RECAPS_PATH)
        print(f"[RECAPS IT_M] Deterministyczne podsumowania: {len(recaps_it)} meczow 2026-27")
        for mid, r in recaps_it.items():
            if args.match_id and mid != args.match_id:
                continue
            if not args.match_id and r["date"] < cutoff:
                continue
            old = stored_it.get(mid)
            if old and old.get("score") == r["actual"]["score"] and old.get("narrative", {}).get("mode") == "gemini" and not args.force_refresh:
                continue
            todo.append(("IT_M", DEFAULT_IT_POST_MATCH_RECAPS_PATH, r))

    print(f"[RECAPS] Do wzbogacenia: {len(todo)} (limit LLM: {args.max_llm})")
    if args.dry_run:
        for lg, _, r in todo:
            print(f"  -> [{lg}] {r['match_id']} {r['date']} {r['actual']['score']} [{r['verdict']['label_pl']}]")
        return

    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    models = [
        os.environ.get("GEMINI_MODEL") or DEFAULT_PRIMARY_MODEL,
        os.environ.get("GEMINI_FAST_MODEL") or DEFAULT_FAST_MODEL,
    ]
    collector = PolishVolleyballNewsCollector()
    done_by_path: Dict[Path, int] = {}
    done = 0
    for lg, out_path, r in todo:
        if not api_key or done >= args.max_llm:
            break
        try:
            sources = _post_match_sources(collector, r)
        except Exception as exc:
            print(f"  [SRC] {r['match_id']}: pominieto zrodla ({exc})")
            sources = []
        res, warns, model = generate_llm_recap(r, sources, api_key=api_key, models=models)
        if res is None:
            print(f"  [SKIP] {r['match_id']}: narracja deterministyczna (guards: {warns[:3]})")
            continue
        used_ids = {sid for f in res["key_factors"] for sid in f["source_ids"]}
        rec = {
            "match_id": r["match_id"],
            "score": r["actual"]["score"],
            "mvp": r["actual"].get("mvp"),
            "narrative": res["narrative"],
            "key_factors": res["key_factors"],
            "sources": [{k: s[k] for k in ("id", "title", "url", "domain", "published_at_utc")} for s in sources if s["id"] in used_ids] or [
                {k: s[k] for k in ("id", "title", "url", "domain", "published_at_utc")} for s in sources[:3]
            ],
            "model": model,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        persistence.backup_file(out_path)
        append_post_match_recap(rec, out_path)
        done += 1
        done_by_path[out_path] = done_by_path.get(out_path, 0) + 1
        print(f"  [OK] [{lg}] {r['match_id']} ({model}) factors={len(res['key_factors'])} sources={len(sources)} warns={warns[:2]}")

    if not api_key:
        print("[RECAPS] Brak GEMINI_API_KEY — tryb deterministyczny (0 zl, bez halucynacji).")

    if persistence.is_hf_active:
        for out_path, cnt in done_by_path.items():
            if cnt > 0 and out_path.exists():
                persistence.push_file(out_path, f"Post-match recaps {out_path.name} ({cnt} new)")

    if args.space_repo and token and (done > 0 or args.force_publish):
        from huggingface_hub import HfApi  # type: ignore

        with tempfile.TemporaryDirectory(prefix="hf_plusliga_recaps_") as tmp:
            stage = Path(tmp)
            build_static_bundle(stage)
            HfApi(token=token).upload_folder(
                folder_path=str(stage),
                repo_id=args.space_repo,
                repo_type="space",
                commit_message=f"Auto-update post-match recaps ({done} enriched, 0 PLN)",
            )
        print(f"[PUBLISHED] https://{args.space_repo.replace('/', '-').lower()}.static.hf.space")


if __name__ == "__main__":
    main()
