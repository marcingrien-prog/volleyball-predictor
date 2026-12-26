"""
Stage 5 Automated Tests: AI Match Analyzer, Anti-Hallucination Guardrails, 1C Coherence,
AI+Manual Shock Deduplication, Paired A/B Evaluation, Kill-Switch & Static Bundle Export.

100% offline (mocked news/LLM) and isolated in `tmp_path` — NEVER touches production files.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ai_analyzer import MatchAiAnalyzer
from app.ai_guardrails import (
    evaluate_factors_with_guardrails,
    freshness_decay,
    sanitize_narrative_against_1c,
    verify_1c_coherence,
)
from app.ai_insights_store import (
    append_ai_insight,
    evaluate_paired_ai_ab,
    read_ai_insights_latest,
)
from app.main import create_app
from app.persistence import LivePersistenceSync
from app.schemas import AiExtractedFactor, AiLlmExtractionPayload, AiSourceItem
from app.service import AppConfig, VolleyballAppService

HERO_MATCH_ID = "PL_M_2026-27_1104898"  # BOGDANKA LUK Lublin vs Aluron CMC Warta Zawiercie (2026-12-26)


def _make_service(tmp_path: Path, app_pin: str | None = None) -> VolleyballAppService:
    cfg = AppConfig(
        stage3_dir=PROJECT_ROOT / "outputs" / "stage3",
        live_output_dir=tmp_path / "live_out",
        live_results_path=tmp_path / "data_live" / "live_results_pl_m_2026_27.jsonl",
        ledger_path=tmp_path / "data_live" / "bets_ledger_pl_m_2026_27.jsonl",
        ai_insights_path=tmp_path / "data_live" / "ai_match_insights_pl_m_2026_27.jsonl",
        ai_calibration_state_path=tmp_path / "data_live" / "ai_calibration_state.json",
        app_pin=app_pin,
        persistence=LivePersistenceSync(storage_backend="local", enable_backups=True),
    )
    svc = VolleyballAppService(config=cfg)
    svc.initialize()
    return svc


def _make_client(tmp_path: Path, app_pin: str | None = None) -> TestClient:
    cfg = AppConfig(
        stage3_dir=PROJECT_ROOT / "outputs" / "stage3",
        live_output_dir=tmp_path / "live_out",
        live_results_path=tmp_path / "data_live" / "live_results_pl_m_2026_27.jsonl",
        ledger_path=tmp_path / "data_live" / "bets_ledger_pl_m_2026_27.jsonl",
        ai_insights_path=tmp_path / "data_live" / "ai_match_insights_pl_m_2026_27.jsonl",
        ai_calibration_state_path=tmp_path / "data_live" / "ai_calibration_state.json",
        app_pin=app_pin,
        persistence=LivePersistenceSync(storage_backend="local", enable_backups=True),
    )
    return TestClient(create_app(config=cfg))


def _tier1_source(sid: str = "S1", domain: str = "plusliga.pl", pub: str = "2026-12-25T10:00:00Z", title: str = "LUK Lublin bez Wilfredo Leona w meczu z Zawierciem") -> AiSourceItem:
    return AiSourceItem(
        id=sid,
        title=title,
        url=f"https://www.{domain}/news,test-{sid.lower()}-2026.html",
        domain=domain,
        published_at_utc=pub,
        source_tier="tier1",
        retrieved_via="html_plusliga",
        snippet=title,
    )


def test_guardrails_reject_stale_season_expired_missing_date_and_rumors() -> None:
    now = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
    s_old = AiSourceItem(
        id="S1",
        title="Kontuzja Wilfredo Leona w LUK Lublin (2025)",
        url="https://siatka.org/2025/02/kontuzja-leona",
        domain="siatka.org",
        published_at_utc="2025-02-14T10:00:00Z",
        source_tier="tier1",
        snippet="Wilfredo Leon kontuzja Lublin sezon 2024-25",
    )
    s_exp = _tier1_source("S2", pub="2026-12-10T10:00:00Z", title="Zmęczenie CEV Lublin")
    s_fresh = _tier1_source("S3", pub="2026-12-25T09:00:00Z", title="Plotka o urazie w LUK Lublin")

    factors = [
        AiExtractedFactor(
            category="injury_absence",
            side="home",
            player_name="Wilfredo Leon",
            confirmation_status="confirmed",
            confidence=0.95,
            published_at_utc="2025-02-14T10:00:00Z",
            season_mentioned="2024-25",
            source_ids=["S1"],
            evidence_quote="Wilfredo Leon nie zagra dla Lublin",
        ),
        AiExtractedFactor(
            category="european_cup_fatigue",
            side="home",
            confirmation_status="confirmed",
            confidence=0.90,
            published_at_utc="2026-12-10T10:00:00Z",
            source_ids=["S2"],
            evidence_quote="Lublin zmęczony po CEV",
        ),
        AiExtractedFactor(
            category="injury_absence",
            side="home",
            player_name="Wilfredo Leon",
            confirmation_status="rumor",
            confidence=0.90,
            published_at_utc="2026-12-25T09:00:00Z",
            source_ids=["S3"],
            evidence_quote="Plotka o urazie w Lublin",
        ),
    ]
    res = evaluate_factors_with_guardrails(
        factors=factors,
        sources_by_id={"S1": s_old, "S2": s_exp, "S3": s_fresh},
        home_club_id="pl_m_luk_lublin",
        home_team="BOGDANKA LUK Lublin",
        away_club_id="pl_m_warta_zawiercie",
        away_team="Aluron CMC Warta Zawiercie",
        base_p_home=0.55,
        match_date="2026-12-26",
        match_time="18:00",
        now_utc=now,
    )
    assert res["effective_delta_logit"] == 0.0
    assert len(res["factors_accepted"]) == 0
    reasons = {r["reason"] for r in res["factors_rejected"]}
    assert "REJECT_STALE_SEASON" in reasons
    assert "REJECT_EXPIRED_NEWS" in reasons
    assert "REJECT_RUMOR" in reasons


def test_guardrails_reject_ungrounded_url_banned_domain_and_club_mismatch() -> None:
    now = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
    s_ban = AiSourceItem(
        id="S1",
        title="Lublin kontuzja Leona",
        url="https://www.flashscore.pl/news/lublin",
        domain="flashscore.pl",
        published_at_utc="2026-12-25T08:00:00Z",
        source_tier="banned",
        snippet="Lublin Leon kontuzja",
    )
    s_wrong_club = _tier1_source("S2", title="Asseco Resovia Rzeszów bez rozgrywającego")

    factors = [
        # Hallucinated source_id not in registry
        AiExtractedFactor(
            category="injury_absence",
            side="home",
            role_preset="setter",
            confirmation_status="confirmed",
            confidence=0.9,
            published_at_utc="2026-12-25T08:00:00Z",
            source_ids=["S99"],
            evidence_quote="Lublin bez rozgrywającego",
        ),
        # Banned domain
        AiExtractedFactor(
            category="injury_absence",
            side="home",
            player_name="Wilfredo Leon",
            confirmation_status="confirmed",
            confidence=0.9,
            published_at_utc="2026-12-25T08:00:00Z",
            source_ids=["S1"],
            evidence_quote="Lublin bez Leona",
        ),
        # Entity club mismatch (article mentions Resovia, not Lublin)
        AiExtractedFactor(
            category="injury_absence",
            side="home",
            role_preset="setter",
            confirmation_status="confirmed",
            confidence=0.9,
            published_at_utc="2026-12-25T08:00:00Z",
            source_ids=["S2"],
            evidence_quote="Resovia bez rozgrywającego",
        ),
    ]
    res = evaluate_factors_with_guardrails(
        factors=factors,
        sources_by_id={"S1": s_ban, "S2": s_wrong_club},
        home_club_id="pl_m_luk_lublin",
        home_team="BOGDANKA LUK Lublin",
        away_club_id="pl_m_warta_zawiercie",
        away_team="Aluron CMC Warta Zawiercie",
        base_p_home=0.55,
        match_date="2026-12-26",
        match_time="18:00",
        now_utc=now,
    )
    assert res["effective_delta_logit"] == 0.0
    reasons = {r["reason"] for r in res["factors_rejected"]}
    assert "REJECT_NO_GROUNDED_URL" in reasons
    assert "REJECT_UNTRUSTED_DOMAIN" in reasons
    assert "REJECT_ENTITY_CLUB_MISMATCH" in reasons


def test_guardrails_double_counting_chronic_decay_tail_guard_and_pre_match_lock() -> None:
    assert freshness_decay(0) == 1.0
    assert freshness_decay(1) == 0.7
    assert freshness_decay(2) == 0.4
    assert freshness_decay(3) == 0.0
    assert freshness_decay(5) == 0.0

    now = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
    src = _tier1_source("S1", title="BOGDANKA LUK Lublin forma i uraz Wilfredo Leona")

    # 1. Double-counting recent_form & chronic injury (m=3) must be zeroed
    res_dc = evaluate_factors_with_guardrails(
        factors=[
            AiExtractedFactor(
                category="recent_form",
                side="home",
                confirmation_status="confirmed",
                confidence=0.95,
                published_at_utc="2026-12-25T09:00:00Z",
                source_ids=["S1"],
                evidence_quote="Lublin wygrał 10 meczów z rzędu",
            ),
            AiExtractedFactor(
                category="injury_absence",
                side="home",
                player_name="Wilfredo Leon",
                missed_recent_matches=3,
                confirmation_status="confirmed",
                confidence=0.95,
                published_at_utc="2026-12-25T09:00:00Z",
                source_ids=["S1"],
                evidence_quote="Wilfredo Leon nadal poza składem Lublin",
            ),
        ],
        sources_by_id={"S1": src},
        home_club_id="pl_m_luk_lublin",
        home_team="BOGDANKA LUK Lublin",
        away_club_id="pl_m_warta_zawiercie",
        away_team="Aluron CMC Warta Zawiercie",
        base_p_home=0.55,
        match_date="2026-12-26",
        match_time="18:00",
        now_utc=now,
    )
    assert res_dc["effective_delta_logit"] == 0.0

    # 2. Tail Guard: heavy favorite (>= 0.88) cannot be pushed further up
    s_away = _tier1_source("S2", title="Warta Zawiercie bez podstawowego rozgrywającego")
    res_tail = evaluate_factors_with_guardrails(
        factors=[
            AiExtractedFactor(
                category="injury_absence",
                side="away",
                role_preset="setter",
                confirmation_status="confirmed",
                confidence=0.95,
                published_at_utc="2026-12-25T09:00:00Z",
                source_ids=["S2"],
                evidence_quote="Zawiercie bez rozgrywającego",
            )
        ],
        sources_by_id={"S2": s_away},
        home_club_id="pl_m_luk_lublin",
        home_team="BOGDANKA LUK Lublin",
        away_club_id="pl_m_warta_zawiercie",
        away_team="Aluron CMC Warta Zawiercie",
        base_p_home=0.90,
        match_date="2026-12-26",
        match_time="18:00",
        now_utc=now,
    )
    assert res_tail["effective_delta_logit"] == 0.0

    # 3. Pre-match lock: 5 min before kickoff blocks A/B eligibility and zeros delta
    late_now = datetime(2026, 12, 26, 16, 55, tzinfo=timezone.utc)  # 17:55 CET for 18:00 CET match
    res_late = evaluate_factors_with_guardrails(
        factors=[
            AiExtractedFactor(
                category="injury_absence",
                side="home",
                player_name="Wilfredo Leon",
                confirmation_status="confirmed",
                confidence=0.95,
                published_at_utc="2026-12-26T14:00:00Z",
                source_ids=["S1"],
                evidence_quote="Wilfredo Leon nie zagra w Lublin",
            )
        ],
        sources_by_id={"S1": src},
        home_club_id="pl_m_luk_lublin",
        home_team="BOGDANKA LUK Lublin",
        away_club_id="pl_m_warta_zawiercie",
        away_team="Aluron CMC Warta Zawiercie",
        base_p_home=0.55,
        match_date="2026-12-26",
        match_time="18:00",
        now_utc=late_now,
    )
    assert res_late["eligible_for_ab"] is False
    assert res_late["pre_match_locked_at_utc"] is None
    assert res_late["effective_delta_logit"] == 0.0


def test_narrative_number_guard_catches_contradictory_percentage() -> None:
    raw_1c = {"p_home": 0.62, "p_away": 0.38, "top_exact_score": "3:1", "top_exact_prob": 0.28}
    ai_1c = {"p_home": 0.56, "p_away": 0.44, "top_exact_score": "3:2", "top_exact_prob": 0.22}
    bad_text = "Szanse gospodarzy wzrosły do 84.5% dzięki świetnej dyspozycji."
    cleaned, sanitized = sanitize_narrative_against_1c(bad_text, raw_1c, ai_1c, "Deterministyczny opis 1C.")
    assert sanitized is True
    assert cleaned == "Deterministyczny opis 1C."

    good_text = "Po korekcie gospodarze mają 56.0% szans, więc zapowiada się zacięty mecz."
    kept, sanitized2 = sanitize_narrative_against_1c(good_text, raw_1c, ai_1c, "Deterministyczny opis 1C.")
    assert sanitized2 is False
    assert kept == good_text


def test_full_analyzer_1c_coherence_dedup_pricing_and_fallback(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    row = svc._get_row(HERO_MATCH_ID)
    det = svc.get_match_detail(HERO_MATCH_ID)

    src1 = _tier1_source("S1", "plusliga.pl", "2026-12-25T09:00:00Z", "BOGDANKA LUK Lublin bez Wilfredo Leona")
    src2 = _tier1_source("S2", "siatka.org", "2026-12-25T10:00:00Z", "Oficjalnie: Wilfredo Leon nie zagra dla LUK Lublin")

    def mock_llm(**kwargs):
        payload = AiLlmExtractionPayload(
            factors=[
                AiExtractedFactor(
                    category="injury_absence",
                    side="home",
                    player_name="Wilfredo Leon",
                    confirmation_status="confirmed",
                    confidence=0.95,
                    published_at_utc="2026-12-25T09:00:00Z",
                    source_ids=["S1", "S2"],
                    evidence_quote="Wilfredo Leon nie wystąpi w barwach LUK Lublin",
                    label_pl="Kontuzja: Wilfredo Leon",
                )
            ],
            headline_pl="LUK Lublin osłabiony brakiem Wilfredo Leona przed hitem z Zawierciem.",
            match_flow_pl="Brak lidera na lewym skrzydle obniża siłę ataku gospodarzy i zwiększa szanse gości na przejęcie inicjatywy.",
            reasoning_pl="Dwa niezależne źródła potwierdzają absencję W. Leona, czego surowy rating Glicko-2 jeszcze nie uwzględnia.",
            watch_before_whistle_pl="Sprawdź zastępstwo na przyjęciu w protokole na 30 min przed meczem.",
            overall_confidence="high",
        )
        return payload.model_dump_json(), []

    analyzer = MatchAiAnalyzer(api_key="test-free-key", llm_caller=mock_llm)
    rec = analyzer.analyze_match(
        row=row,
        match_detail=det,
        set_model=svc._set_model,
        tp_model=svc._tp_model,
        now_utc=datetime(2026, 12, 25, 14, 0, tzinfo=timezone.utc),
        pre_fetched_sources=[src1, src2],
    )
    assert rec.status == "ok"
    assert rec.eligible_for_ab is True
    assert rec.effective_delta_logit < -0.20
    assert rec.ai_1c["p_home"] < rec.raw_1c["p_home"]
    assert abs(rec.ai_1c["p_home"] + rec.ai_1c["p_away"] - 1.0) < 1e-3
    assert abs(sum(x["prob"] for x in rec.ai_1c["exact_scores"]) - 1.0) < 1e-3
    assert rec.ai_1c["tp"]["p_over_175_5"] > rec.ai_1c["tp"]["p_over_180_5"] > rec.ai_1c["tp"]["p_over_185_5"]

    # Persist and test API endpoints + deduplication + pricing
    append_ai_insight(rec, svc.config.ai_insights_path)
    with _make_client(tmp_path) as client:
        det_api = client.get(f"/api/match/{HERO_MATCH_ID}").json()
        assert det_api["ai_analysis"] is not None
        assert det_api["ai_badge"]["has_material_shift"] is True

        # Pricing with AI vs Raw 1C
        p_raw = client.post(
            "/api/price",
            json={"match_id": HERO_MATCH_ID, "market": "ml", "odds": [1.95, 1.90], "ai_mode": "off"},
        ).json()
        p_ai = client.post(
            "/api/price",
            json={"match_id": HERO_MATCH_ID, "market": "ml", "odds": [1.95, 1.90], "ai_mode": "full"},
        ).json()
        assert p_raw["ai_applied"] is False
        assert p_ai["ai_applied"] is True
        assert p_ai["selections"][0]["p_model"] < p_raw["selections"][0]["p_model"]
        assert "AI_ADJUSTED" in p_ai["selections"][0]["flags"]

        # Deduplication: manual Shock for Wilfredo Leon + ai_mode="full" must NOT double-count!
        sh_dedup = client.post(
            "/api/shock",
            json={
                "match_id": HERO_MATCH_ID,
                "home_absent": ["player:Wilfredo Leon"],
                "away_absent": [],
                "ai_mode": "full",
            },
        ).json()
        assert any("Deduplikacja AI+Shock" in w for w in sh_dedup["warnings"])
        assert abs(sh_dedup["delta_shock_logit"]) < 0.55  # Not double-counted (~ -0.37, not -0.70!)

    # Tier-3 Zero-Key Fallback test (0 PLN, no API key)
    fallback_analyzer = MatchAiAnalyzer(api_key="", llm_caller=mock_llm)
    fb_rec = fallback_analyzer.analyze_match(
        row=row,
        match_detail=det,
        set_model=svc._set_model,
        tp_model=svc._tp_model,
        now_utc=datetime(2026, 12, 25, 14, 0, tzinfo=timezone.utc),
        pre_fetched_sources=[src1],
    )
    assert fb_rec.status == "fallback"
    assert fb_rec.effective_delta_logit == 0.0
    assert len(fb_rec.match_flow_pl) > 30
    assert len(fb_rec.sources) == 1


def test_paired_ab_evaluation_and_kill_switch_trigger(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    from src.stage2.live_store import load_pl_m_with_live_overlay

    played, _, _ = load_pl_m_with_live_overlay(svc.config.live_results_path)
    p26 = played.loc[played["season"] == "2026-27"].tail(16).reset_index(drop=True)

    # Create 15 bad AI pre-match predictions that push probability strongly in the WRONG direction
    insights = {}
    for r in p26.itertuples(index=False):
        mid = str(r.match_id)
        y_h = int(r.y_home)
        p_raw = 0.65 if y_h == 1 else 0.35
        p_ai = 0.45 if y_h == 1 else 0.55  # Deliberately degrades LogLoss
        insights[mid] = {
            "match_id": mid,
            "kickoff_utc": f"{r.date}T18:00:00Z",
            "pre_match_locked_at_utc": f"{r.date}T15:00:00Z",
            "eligible_for_ab": True,
            "effective_delta_logit": -0.35 if y_h == 1 else 0.35,
            "raw_1c": {
                "p_home": p_raw,
                "exact_scores": [{"score": s, "prob": 1 / 6} for s in ("3:0", "3:1", "3:2", "2:3", "1:3", "0:3")],
            },
            "ai_1c": {
                "p_home": p_ai,
                "exact_scores": [{"score": s, "prob": 1 / 6} for s in ("3:0", "3:1", "3:2", "2:3", "1:3", "0:3")],
            },
        }

    ab, cal_state, tags = evaluate_paired_ai_ab(played, insights, {"mode": "active", "active_lambda": 1.0})
    assert ab["n"] == 16
    assert ab["n_shifted"] == 16
    assert ab["paired_nonzero"]["delta_log_loss"] > 0.10
    assert cal_state["mode"] == "shadow"
    assert cal_state["active_lambda"] == 0.0
    assert cal_state["kill_switch_triggered"] is True
    assert all(v == "drop" for v in tags.values())


def test_python_vs_js_static_engine_parity(tmp_path: Path) -> None:
    """Verify Python 1C overlay and JS StaticVolleyballEngine match within < 1e-3 after 0.52->0.62 fix."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js not installed in test environment")

    svc = _make_service(tmp_path)
    from src.stage2.live_update import load_stage3_production_artifacts

    _, art = load_stage3_production_artifacts(svc.config.stage3_dir)
    row = svc._get_row(HERO_MATCH_ID)
    det = svc.get_match_detail(HERO_MATCH_ID)
    det["core_hca_logit"] = round(float(row["core_hca_logit"]), 6)
    det["avg_pts_per_set_ewma"] = round(float(row["avg_pts_per_set_ewma"]), 4)
    det["p_home_exact"] = round(float(row["p_home"]), 8)
    det["rd_rss_exact"] = round(float(row["uncertainty_rd_sum"]), 4)

    py_shock = svc.compute_shock(
        __import__("app.schemas", fromlist=["ShockRequest"]).ShockRequest(
            match_id=HERO_MATCH_ID,
            home_absent=["player:Wilfredo Leon"],
            away_absent=[],
            ou_line=180.5,
        )
    )

    bundle = {
        "bootstrap": svc.get_bootstrap(),
        "matches_detailed": [det],
        "ai_insights": {},
        "players": svc.search_players("", limit=500),
        "artifacts": {
            "set_model_pl_m": svc._set_model.to_dict() if svc._set_model is not None else art["final_set_models"]["PL_M"],
            "total_points_model": svc._tp_model.to_dict() if svc._tp_model is not None else art["total_points_model"],
        },
    }
    bundle_file = tmp_path / "bundle.json"
    bundle_file.write_text(json.dumps(bundle), encoding="utf-8")

    js_path = (PROJECT_ROOT / "app" / "static" / "static_engine.js").as_uri()
    script = f"""
    import fs from 'fs';
    import {{ StaticVolleyballEngine }} from '{js_path}';
    const bundle = JSON.parse(fs.readFileSync({json.dumps(str(bundle_file))}, 'utf8'));
    const eng = new StaticVolleyballEngine(bundle);
    const out = eng.computeShock({{
      match_id: {json.dumps(HERO_MATCH_ID)},
      home_absent: ['player:Wilfredo Leon'],
      away_absent: [],
      ou_line: 180.5
    }});
    console.log(JSON.stringify(out));
    """
    proc = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    js_shock = json.loads(proc.stdout)

    assert abs(js_shock["p_home"] - py_shock["p_home"]) < 5e-4
    assert abs(js_shock["p_home_m15"] - py_shock["p_home_m15"]) < 5e-4
    assert abs(js_shock["p_5sets"] - py_shock["p_5sets"]) < 5e-4
    assert abs(js_shock["tp"]["mean"] - py_shock["tp"]["mean"]) < 0.2
    for je, pe in zip(js_shock["exact_scores"], py_shock["exact_scores"]):
        assert abs(je["prob"] - pe["prob"]) < 5e-4
