"""
Portable runtime path resolver for Dual-Deploy (Windows local PC + Linux Docker / HF Spaces).

Leaves `src/stage2/` completely untouched: only when the original Windows `PROJECT_ROOT`
does not exist on the host OS (e.g. inside Linux container `/app`), remaps module path globals
to the live repository root directory so `matches_clean.parquet`, `player_match_stats_clean.parquet`,
and `outputs/stage3/` resolve seamlessly.
"""

from __future__ import annotations

import os
from pathlib import Path


def resolve_app_root() -> Path:
    env_root = (os.environ.get("APP_PROJECT_ROOT") or "").strip()
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parent.parent


def ensure_portable_project_root() -> Path:
    import src.stage2.bet_ledger as bet_ledger
    import src.stage2.data_loader as data_loader
    import src.stage2.live_store as live_store
    import src.stage2.live_update as live_update
    import src.stage2.predict_upcoming as predict_upcoming

    if data_loader.PROJECT_ROOT.exists():
        return data_loader.PROJECT_ROOT

    root = resolve_app_root()
    data_clean = root / "data_clean"
    data_live = root / "data_live"
    stage3_dir = root / "outputs" / "stage3"
    live_out = stage3_dir / "live"

    data_loader.PROJECT_ROOT = root
    data_loader.DATA_CLEAN_DIR = data_clean

    live_store.PROJECT_ROOT = root
    live_store.DATA_CLEAN_DIR = data_clean
    live_store.DATA_LIVE_DIR = data_live
    live_store.DEFAULT_LIVE_RESULTS_PATH = data_live / "live_results_pl_m_2026_27.jsonl"

    live_update.PROJECT_ROOT = root
    live_update.STAGE3_DIR = stage3_dir
    live_update.LIVE_OUTPUT_DIR = live_out
    live_update.DEFAULT_LIVE_RESULTS_PATH = live_store.DEFAULT_LIVE_RESULTS_PATH

    bet_ledger.DATA_LIVE_DIR = data_live
    bet_ledger.DEFAULT_LEDGER_PATH = data_live / "bets_ledger_pl_m_2026_27.jsonl"
    bet_ledger.DEFAULT_LIVE_RESULTS_PATH = live_store.DEFAULT_LIVE_RESULTS_PATH

    predict_upcoming.PROJECT_ROOT = root
    predict_upcoming.STAGE3_OUTPUT_DIR = stage3_dir
    predict_upcoming.STAGE3_LIVE_DIR = live_out

    try:
        import app.ai_insights_store as ai_store

        ai_store.DATA_LIVE_DIR = data_live
        ai_store.DEFAULT_AI_INSIGHTS_PATH = data_live / "ai_match_insights_pl_m_2026_27.jsonl"
        ai_store.DEFAULT_AI_CALIBRATION_STATE_PATH = data_live / "ai_calibration_state.json"
    except Exception:
        pass

    try:
        import app.external_data_store as ext_store

        ext_store.DATA_LIVE_DIR = data_live
        ext_store.DEFAULT_SET_SCORES_BACKFILL_PATH = data_live / "live_set_scores_backfill_2026_27.jsonl"
        ext_store.DEFAULT_LIVE_PMS_PATH = data_live / "live_pms_pl_m_2026_27.jsonl"
        ext_store.DEFAULT_PREMATCH_LINEUPS_PATH = data_live / "prematch_lineups_pl_m_2026_27.jsonl"
        ext_store.DEFAULT_EXTERNAL_CUPS_PATH = data_live / "external_cups_pl_m_2026_27.jsonl"
    except Exception:
        pass
    return root
