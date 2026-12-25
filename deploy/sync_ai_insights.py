r"""
100% FREE Automated AI Match Intelligence + Pre-Whistle Lineup Diff + Deterministic CEV Fatigue
Sync & Static PWA Publisher for PlusLiga 2026-27.

Smart Pre-Match Horizon (`T - 4 days .. T - 20 min`) with adaptive TTL:
  - > 4 days out: skipped (0 API calls wasted on distant matches!)
  - 24h .. 96h out: refreshed every 36h
  - 8h .. 24h out: refreshed every 16h
  - 1.5h .. 8h out (Matchday): refreshed every 2.5h
  - 0.33h .. 1.5h out (Pre-Whistle Final Protocol, T-90..T-20 min): refreshed every 0.45h
    with official `plusliga.pl` 14-player protocol diff (`sync_prematch_lineups.py`)!
  - < 20 min out or started: frozen (strictly before `PRE_MATCH_LOCK_MINUTES = 15` for clean A/B!)
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.runtime_paths import ensure_portable_project_root

ensure_portable_project_root()

from app.ai_analyzer import MatchAiAnalyzer
from app.ai_guardrails import compute_kickoff_utc, parse_iso_utc
from app.ai_insights_store import (
    DEFAULT_AI_CALIBRATION_STATE_PATH,
    DEFAULT_AI_INSIGHTS_PATH,
    DEFAULT_IT_AI_INSIGHTS_PATH,
    append_ai_insight,
    read_ai_insights_latest,
    read_calibration_state,
)
from app.post_match_recaps import build_team_recap_memory
from app.external_data_store import (
    DEFAULT_EXTERNAL_CUPS_PATH,
    DEFAULT_LIVE_PMS_PATH,
    DEFAULT_PREMATCH_LINEUPS_PATH,
    all_external_live_paths,
    append_prematch_lineup,
    read_external_cups_latest,
    read_live_pms_latest,
    read_prematch_lineups_latest,
)
from app.persistence import LivePersistenceSync
from app.schemas import AiExtractedFactor, AiSourceItem
from app.service import AppConfig, VolleyballAppService
from deploy.deploy_hf_static import build_static_bundle
from deploy.sync_external_cups import compute_deterministic_cup_fatigue, sync_external_cups
from deploy.sync_prematch_lineups import check_match_prematch_lineup
from src.stage2.live_store import DEFAULT_LIVE_RESULTS_PATH


def _ttl_hours_for_horizon(hours_to_kickoff: float) -> Optional[float]:
    if hours_to_kickoff < 0.27:
        return None  # Frozen ~16 min before kickoff (safely ahead of 15-min A/B lock & resilient to GH Actions jitter)
    if hours_to_kickoff <= 1.5:
        return 0.40  # Pre-whistle official 14-player protocol window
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


def _build_roster_context(
    home_cid: str,
    home_team: str,
    away_cid: str,
    away_team: str,
    live_pms: Dict[str, Dict[str, Any]],
) -> str:
    if not live_pms:
        return ""
    lines: List[str] = []
    for cid, tname in ((home_cid, home_team), (away_cid, away_team)):
        players = [r for r in live_pms.values() if r.get("club_id") == cid]
        if not players:
            continue
        players.sort(key=lambda x: min(x.get("score_rank") or 999, x.get("mvp_rank") or 999))
        top_str = ", ".join(
            f"{p['player_name']} ({p.get('position_pl') or 'gracz'}"
            + (f", #{p['score_rank']} pkt" if p.get("score_rank") else "")
            + ")"
            for p in players[:8]
        )
        lines.append(f"- {tname}: {top_str}")
    return "\n".join(lines)


def _build_deterministic_inputs_for_match(
    *,
    match_id: str,
    home_cid: str,
    home_team: str,
    away_cid: str,
    away_team: str,
    match_date: str,
    match_time: str,
    hours_left: float,
    live_pms: Dict[str, Dict[str, Any]],
    cups_by_key: Dict[str, Dict[str, Any]],
    lineups_by_id: Dict[str, Dict[str, Any]],
    now_utc: datetime,
    dry_run: bool = False,
    league_id: str = "PL_M",
) -> Tuple[List[AiExtractedFactor], List[AiSourceItem], str]:
    """
    Build verified deterministic Python factors (pre-whistle 14-player protocol diff + CEV/PP fatigue)
    with zero LLM hallucination risk, plus readable context string for Gemini prose explanation.
    """
    det_factors: List[AiExtractedFactor] = []
    det_sources: List[AiSourceItem] = []
    ctx_lines: List[str] = []
    now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Pre-whistle official protocol check (strictly PL_M only — never call plusliga.pl on IT_M IDs!)
    lp_rec = lineups_by_id.get(match_id) if league_id == "PL_M" else None
    if league_id == "PL_M" and 0.27 <= hours_left <= 1.60 and not dry_run:
        fresh_lp = check_match_prematch_lineup(
            match_id=match_id,
            home_club_id=home_cid,
            away_club_id=away_cid,
            match_date=match_date,
            match_time=match_time,
            live_pms_by_key=live_pms,
            now_utc=now_utc,
        )
        if fresh_lp:
            append_prematch_lineup(fresh_lp, DEFAULT_PREMATCH_LINEUPS_PATH)
            lineups_by_id[match_id] = fresh_lp
            lp_rec = fresh_lp

    if lp_rec:
        lp_sid = "S_PROT"
        det_sources.append(
            AiSourceItem(
                id=lp_sid,
                title=f"Oficjalny protokół meczowy PlusLiga.pl ({home_team} vs {away_team})",
                url=str(lp_rec.get("source_url") or "https://www.plusliga.pl/games/tour/53.html"),
                domain="plusliga.pl",
                published_at_utc=str(lp_rec.get("checked_at_utc") or now_iso),
                source_tier="tier1",
                retrieved_via="official_lineup_diff",
                snippet=(
                    f"{home_team} ({lp_rec.get('home_protocol_status')}, {lp_rec.get('home_protocol_size')} os.) vs "
                    f"{away_team} ({lp_rec.get('away_protocol_status')}, {lp_rec.get('away_protocol_size')} os.)"
                ),
            )
        )
        for side, tname, miss_list, ext_miss_list, crisis_flags in (
            (
                "home",
                home_team,
                lp_rec.get("home_missing_key_players") or [],
                lp_rec.get("home_extended_missing_stars") or [],
                lp_rec.get("home_positional_crisis_flags") or [],
            ),
            (
                "away",
                away_team,
                lp_rec.get("away_missing_key_players") or [],
                lp_rec.get("away_extended_missing_stars") or [],
                lp_rec.get("away_positional_crisis_flags") or [],
            ),
        ):
            confirmed_names = set()
            for mp in miss_list:
                pname = str(mp.get("player_name") or "").strip()
                if not pname:
                    continue
                confirmed_names.add(pname.lower())
                missed_cnt = max(0, int(mp.get("missed_recent_matches") or 0))
                det_factors.append(
                    AiExtractedFactor(
                        category="injury_absence",
                        side=side,
                        player_name=pname,
                        severity="high",
                        confirmation_status="confirmed",
                        confidence=0.98,
                        published_at_utc=str(lp_rec.get("checked_at_utc") or now_iso),
                        season_mentioned="2026-27",
                        missed_recent_matches=missed_cnt,
                        source_ids=[lp_sid],
                        evidence_quote=(
                            f"Brak {pname} w oficjalnym protokole meczowym {tname} na plusliga.pl "
                            f"(opuszczone ostatnie mecze: {missed_cnt})"
                        ),
                        label_pl=f"Protokół meczowy: brak {pname} ({tname})",
                        direction_hint="negative_for_side",
                    )
                )
                ctx_lines.append(
                    f"- Oficjalny protokół PlusLiga.pl: brak {pname} w składzie {tname} "
                    f"(wcześniej opuszczone mecze: {missed_cnt})."
                )
            for mp in ext_miss_list:
                pname = str(mp.get("player_name") or "").strip()
                if not pname or pname.lower() in confirmed_names:
                    continue
                missed_cnt = max(0, int(mp.get("missed_recent_matches") or 0))
                det_factors.append(
                    AiExtractedFactor(
                        category="injury_absence",
                        side=side,
                        player_name=pname,
                        severity="medium",
                        confirmation_status="doubtful",
                        confidence=0.80,
                        published_at_utc=str(lp_rec.get("checked_at_utc") or now_iso),
                        season_mentioned="2026-27",
                        missed_recent_matches=missed_cnt,
                        source_ids=[lp_sid],
                        evidence_quote=(
                            f"Brak {pname} w rozszerzonym protokole {tname} przed cięciem składu "
                            f"(opuszczone mecze: {missed_cnt})"
                        ),
                        label_pl=f"Wstępny protokół: możliwy brak {pname} ({tname})",
                        direction_hint="negative_for_side",
                    )
                )
                ctx_lines.append(
                    f"- Rozszerzony protokół PlusLiga.pl: brak gwiazdy {pname} w {tname} (status doubtful)."
                )
            if crisis_flags:
                ctx_lines.append(
                    f"- Alarm kadrowy protokołu {tname}: {', '.join(str(x) for x in crisis_flags)}."
                )
        if lp_rec.get("is_displaced_venue") and lp_rec.get("venue_city"):
            det_factors.append(
                AiExtractedFactor(
                    category="venue_hca_change",
                    side="home",
                    severity="medium",
                    confirmation_status="confirmed",
                    confidence=0.95,
                    published_at_utc=str(lp_rec.get("checked_at_utc") or now_iso),
                    season_mentioned="2026-27",
                    source_ids=[lp_sid],
                    evidence_quote=f"Mecz {home_team} rozgrywany w zastępczej hali: {lp_rec.get('venue_name')} ({lp_rec.get('venue_city')})",
                    label_pl=f"Zastępcza hala ({lp_rec.get('venue_city')})",
                    direction_hint="negative_for_side",
                )
            )
            ctx_lines.append(f"- Hala zastępcza dla {home_team}: {lp_rec.get('venue_name')} ({lp_rec.get('venue_city')}).")

    # 2. Deterministic CEV / Puchar Polski fatigue
    for side, cid, tname in (("home", home_cid, home_team), ("away", away_cid, away_team)):
        fat = compute_deterministic_cup_fatigue(
            club_id=cid,
            match_date=match_date,
            cups_by_key=cups_by_key,
        )
        if fat.get("has_fatigue") and fat.get("severity"):
            last_c = fat.get("last_cup_match") or {}
            c_sid = f"S_CUP_{side.upper()}"
            det_sources.append(
                AiSourceItem(
                    id=c_sid,
                    title=f"Terminarz pucharowy CEV/PP ({tname}): {fat['summary_pl']}"[:170],
                    url=str(last_c.get("source_url") or "https://siatka.org/wyniki/europejskie-puchary/"),
                    domain="siatka.org",
                    published_at_utc=now_iso,
                    source_tier="tier1",
                    retrieved_via="official_cup_schedule",
                    snippet=f"{tname}: {fat['summary_pl']}",
                )
            )
            det_factors.append(
                AiExtractedFactor(
                    category="european_cup_fatigue",
                    side=side,
                    severity=str(fat["severity"]),
                    confirmation_status="confirmed",
                    confidence=0.95,
                    published_at_utc=now_iso,
                    season_mentioned="2026-27",
                    source_ids=[c_sid],
                    evidence_quote=f"{tname}: {fat['summary_pl']}",
                    label_pl=f"Zmęczenie pucharowe ({tname}): {fat['summary_pl'][:75]}",
                    direction_hint="negative_for_side",
                )
            )
            ctx_lines.append(f"- Zmęczenie CEV/PP dla {tname}: {fat['summary_pl']}.")

    return det_factors, det_sources, "\n".join(ctx_lines)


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
    parser.add_argument("--league", choices=("PL_M", "IT_M", "both"), default="PL_M", help="Target league (default: PL_M)")
    parser.add_argument("--enable-decision-gate", action="store_true", help="Enable 100% FREE gemini-decision-1 4-question verification gate")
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
            [
                DEFAULT_LIVE_RESULTS_PATH,
                DEFAULT_AI_INSIGHTS_PATH,
                DEFAULT_IT_AI_INSIGHTS_PATH,
                DEFAULT_AI_CALIBRATION_STATE_PATH,
                *all_external_live_paths(),
            ]
        )
        print(f"[SYNC-PULL] HF Dataset pull: {sync_info}")

    # Refresh 0-PLN CEV / Puchar Polski schedule before analyzing
    if not args.dry_run:
        try:
            sync_external_cups(DEFAULT_EXTERNAL_CUPS_PATH, DEFAULT_LIVE_RESULTS_PATH, dry_run=False)
        except Exception as exc:
            print(f"[CUPS] Ostrzezenie: pominieto sync pucharow ({exc})")

    cfg = AppConfig(persistence=LivePersistenceSync(storage_backend="local", enable_backups=True))
    svc = VolleyballAppService(config=cfg)
    svc.initialize()

    existing = read_ai_insights_latest(DEFAULT_AI_INSIGHTS_PATH)
    cal_state = read_calibration_state(DEFAULT_AI_CALIBRATION_STATE_PATH)
    active_lam = 0.0 if cal_state.get("mode") == "shadow" else float(cal_state.get("active_lambda", 1.0))
    active_lam_hard = (
        0.0
        if cal_state.get("mode") == "shadow" or cal_state.get("mode_hard") == "shadow"
        else float(cal_state.get("active_lambda_hard", active_lam))
    )
    active_lam_soft = (
        0.0
        if cal_state.get("mode") == "shadow" or cal_state.get("mode_soft") == "shadow"
        else float(cal_state.get("active_lambda_soft", active_lam))
    )

    now = datetime.now(timezone.utc)
    due_ids = (
        select_due_matches(
            svc,
            existing_insights=existing,
            horizon_days=args.horizon_days,
            only_match_id=(args.match_id.strip() or None),
            force_refresh=args.force_refresh,
            now_utc=now,
        )
        if args.league in ("PL_M", "both")
        else []
    )
    print(
        f"[AI-SYNC] Kandydaci PL_M w oknie {args.horizon_days}d: {len(due_ids)} meczow "
        f"(liga={args.league}, tryb={args.mode}, cal={cal_state.get('mode')}, lam_H={active_lam_hard}, lam_S={active_lam_soft}, "
        f"api_key={'SET' if (os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')) else 'FREE_FALLBACK'})"
    )
    for mid in due_ids:
        det = svc.get_match_detail(mid)
        print(f"  -> {mid}: {det['date']} {det['time']} | {det['home_team']} vs {det['away_team']}")

    if args.dry_run:
        print("[DRY-RUN] Zakonczono bez wywolan API i bez publikacji.")
        return

    if not due_ids and args.league == "PL_M" and not args.force_publish:
        print("[NOOP] Brak meczow PL_M wymagajacych odswiezenia analizy AI.")
        return

    live_pms = read_live_pms_latest(DEFAULT_LIVE_PMS_PATH)
    cups_by_key = read_external_cups_latest(DEFAULT_EXTERNAL_CUPS_PATH)
    lineups_by_id = read_prematch_lineups_latest(DEFAULT_PREMATCH_LINEUPS_PATH)

    analyzer = MatchAiAnalyzer()
    up_by_id = svc._sorted_upcoming_df().set_index("match_id", drop=False)
    updated = 0
    use_dec = bool(args.enable_decision_gate or os.environ.get("AI_ENABLE_DECISION_GATE", "1") == "1")

    for mid in due_ids:
        row = up_by_id.loc[mid]
        det = svc.get_match_detail(mid)
        t_raw = row.get("time", "")
        t_str = "" if (t_raw is None or str(t_raw).lower() == "nan") else str(t_raw).strip()
        kickoff_utc, _ = compute_kickoff_utc(str(row["date"]), t_str)
        hours_left = (kickoff_utc - now).total_seconds() / 3600.0

        det_factors, det_sources, det_ctx = _build_deterministic_inputs_for_match(
            match_id=mid,
            home_cid=str(row["home_club_id"]),
            home_team=str(row["home_team"]),
            away_cid=str(row["away_club_id"]),
            away_team=str(row["away_team"]),
            match_date=str(row["date"]),
            match_time=t_str,
            hours_left=hours_left,
            live_pms=live_pms,
            cups_by_key=cups_by_key,
            lineups_by_id=lineups_by_id,
            now_utc=now,
            dry_run=args.dry_run,
        )
        roster_ctx = _build_roster_context(
            str(row["home_club_id"]),
            str(row["home_team"]),
            str(row["away_club_id"]),
            str(row["away_team"]),
            live_pms,
        )

        recap_mem = build_team_recap_memory(
            svc.get_post_match_recaps(),
            home_club_id=str(row["home_club_id"]),
            away_club_id=str(row["away_club_id"]),
            home_team=str(row["home_team"]),
            away_team=str(row["away_team"]),
        )
        rec = analyzer.analyze_match(
            row=row,
            match_detail=det,
            set_model=svc._set_model,
            tp_model=svc._tp_model,
            mode=args.mode,
            ai_lambda=active_lam,
            ai_lambda_hard=active_lam_hard,
            ai_lambda_soft=active_lam_soft,
            now_utc=now,
            deterministic_factors=det_factors,
            deterministic_sources=det_sources,
            roster_context=roster_ctx,
            deterministic_context=det_ctx,
            recap_memory=recap_mem,
            use_decision_gate=use_dec,
        )
        persistence.backup_file(DEFAULT_AI_INSIGHTS_PATH)
        saved = append_ai_insight(rec, DEFAULT_AI_INSIGHTS_PATH)
        updated += 1
        print(
            f"  [OK] {mid} ({saved['grounding_mode']}): "
            f"delta_logit={saved['effective_delta_logit']:+.4f} | "
            f"factors={len(saved['factors_accepted'])} | sources={len(saved['sources'])}"
        )

    # Optional IT_M SuperLega AI sync (0 PLN: Italian Tier-1 RSS + CEV fatigue + Polish narrative)
    updated_it = 0
    if args.league in ("IT_M", "both"):
        try:
            from app.it_service import build_it_m_bootstrap
            from deploy.sync_external_cups import DEFAULT_IT_EXTERNAL_CUPS_PATH
            from src.stage2.it_live_update import run_it_m_live_update
            from src.stage2.set_model import CoherentBo5SetModel
            from src.stage2.total_points_model import ThreeModalTotalPointsModel

            if not args.dry_run:
                try:
                    sync_external_cups(DEFAULT_IT_EXTERNAL_CUPS_PATH, dry_run=False, league_id="IT_M")
                except Exception as exc_itc:
                    print(f"[CUPS-IT] Ostrzezenie: {exc_itc}")

            it_boot = build_it_m_bootstrap(force_refresh=True)
            it_res = run_it_m_live_update(write_outputs=False)
            it_up = it_res["upcoming"]
            it_existing = read_ai_insights_latest(DEFAULT_IT_AI_INSIGHTS_PATH)
            it_cups = read_external_cups_latest(DEFAULT_IT_EXTERNAL_CUPS_PATH)
            it_art = it_boot.get("artifacts") or {}
            it_set_model = CoherentBo5SetModel.from_dict(it_art["set_model"])
            it_tp_model = ThreeModalTotalPointsModel.from_dict(it_art["total_points_model"])
            it_analyzer = MatchAiAnalyzer(league_id="IT_M")

            for _, irow in it_up.iterrows():
                imid = str(irow["match_id"])
                if args.match_id.strip() and imid != args.match_id.strip():
                    continue
                t_str = str(irow.get("time") or "").strip()
                ko_utc, _ = compute_kickoff_utc(str(irow["date"]), t_str)
                h_left = (ko_utc - now).total_seconds() / 3600.0
                if not args.match_id.strip():
                    if h_left > args.horizon_days * 24.0:
                        continue
                    ttl_h = _ttl_hours_for_horizon(h_left)
                    if ttl_h is None:
                        continue
                    prev_it = it_existing.get(imid)
                    if prev_it is not None and not args.force_refresh:
                        p_dt = parse_iso_utc(prev_it.get("generated_at_utc"))
                        if p_dt is not None and (now - p_dt) < timedelta(hours=ttl_h):
                            continue
                idet = (it_boot.get("match_details") or {}).get(imid)
                if not idet:
                    continue
                it_det_factors, it_det_sources, it_det_ctx = _build_deterministic_inputs_for_match(
                    match_id=imid,
                    home_cid=str(irow["home_club_id"]),
                    home_team=str(irow["home_team"]),
                    away_cid=str(irow["away_club_id"]),
                    away_team=str(irow["away_team"]),
                    match_date=str(irow["date"]),
                    match_time=t_str,
                    hours_left=h_left,
                    live_pms={},
                    cups_by_key=it_cups,
                    lineups_by_id={},
                    now_utc=now,
                    dry_run=args.dry_run,
                    league_id="IT_M",
                )
                it_recap_mem = build_team_recap_memory(
                    it_boot.get("post_match_recaps") or {},
                    home_club_id=str(irow["home_club_id"]),
                    away_club_id=str(irow["away_club_id"]),
                    home_team=str(irow["home_team"]),
                    away_team=str(irow["away_team"]),
                )
                irec = it_analyzer.analyze_match(
                    row=irow,
                    match_detail=idet,
                    set_model=it_set_model,
                    tp_model=it_tp_model,
                    mode=args.mode,
                    ai_lambda=active_lam,
                    ai_lambda_hard=active_lam_hard,
                    ai_lambda_soft=active_lam_soft,
                    now_utc=now,
                    deterministic_factors=it_det_factors,
                    deterministic_sources=it_det_sources,
                    deterministic_context=it_det_ctx,
                    recap_memory=it_recap_mem,
                    use_decision_gate=use_dec,
                )
                persistence.backup_file(DEFAULT_IT_AI_INSIGHTS_PATH)
                isaved = append_ai_insight(irec, DEFAULT_IT_AI_INSIGHTS_PATH)
                updated_it += 1
                print(
                    f"  [OK-IT] {imid} ({isaved['grounding_mode']}): "
                    f"delta_logit={isaved['effective_delta_logit']:+.4f} | "
                    f"factors={len(isaved['factors_accepted'])} | sources={len(isaved['sources'])}"
                )
        except Exception as exc_it:
            print(f"[AI-SYNC-IT] Ostrzezenie: {exc_it}")

    if persistence.is_hf_active:
        if updated > 0 and DEFAULT_AI_INSIGHTS_PATH.exists():
            persistence.push_file(DEFAULT_AI_INSIGHTS_PATH, f"AI Match Insights sync ({updated} PL_M matches)")
        if updated_it > 0 and DEFAULT_IT_AI_INSIGHTS_PATH.exists():
            persistence.push_file(DEFAULT_IT_AI_INSIGHTS_PATH, f"AI Match Insights sync ({updated_it} IT_M matches)")
        if DEFAULT_PREMATCH_LINEUPS_PATH.exists():
            persistence.push_file(DEFAULT_PREMATCH_LINEUPS_PATH, "Sync pre-whistle lineups")
        if DEFAULT_EXTERNAL_CUPS_PATH.exists():
            persistence.push_file(DEFAULT_EXTERNAL_CUPS_PATH, "Sync CEV/PP cups (PL_M)")
        from app.external_data_store import DEFAULT_IT_EXTERNAL_CUPS_PATH
        if DEFAULT_IT_EXTERNAL_CUPS_PATH.exists():
            persistence.push_file(DEFAULT_IT_EXTERNAL_CUPS_PATH, "Sync CEV cups (IT_M)")
        if DEFAULT_AI_CALIBRATION_STATE_PATH.exists():
            persistence.push_file(DEFAULT_AI_CALIBRATION_STATE_PATH, "Sync AI A/B calibration state")
        print(f"[SYNC-PUSH] Zaktualizowano prywatny Dataset: {args.dataset_repo}")

    total_updated = updated + updated_it
    if args.space_repo and (total_updated > 0 or args.force_publish):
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
                commit_message=f"Auto-update AI Match Insights ({updated} PL_M + {updated_it} IT_M matches analyzed, 0 PLN)",
            )
        slug = args.space_repo.replace("/", "-").lower()
        print(f"[PUBLISHED] Aplikacja zaktualizowana: https://{slug}.static.hf.space")


if __name__ == "__main__":
    main()
