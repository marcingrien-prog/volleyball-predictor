"""Stage 11 Comprehensive Unit & Parity Tests (GlobalRidgeGraph, Pool v3, Risk v2, AI v2, IT_M Parity, S7a)."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from app.ai_analyzer import (
    ItalianVolleyballNewsCollector,
    MatchAiAnalyzer,
    PolishVolleyballNewsCollector,
    _GARBAGE_ARTICLE_RE,
    _build_extraction_prompts,
    _build_gemini_safe_schema,
)
from app.ai_guardrails import build_club_aliases, classify_source_tier
from app.ai_insights_store import evaluate_paired_ai_ab
from app.post_match_recaps import build_team_recap_memory
from app.schemas import AiLlmExtractionPayload, AiSourceItem
from app.stage9_consensus import (
    STAGE11_LOGIT_WEIGHTS,
    compute_match_risk_profile,
    stage9_hybrid_probs,
)
from app.stage9_models.global_ridge_graph import GlobalRidgeGraph
from app.stage9_models.roster_transfer_prior import CrossLeagueRosterTransferPrior
from deploy.sync_prematch_lineups import diff_protocol_against_live_pms
from src.stage2.it_live_store import IT_M_2026_27_DEFAULT_CLUBS, resolve_it_m_club

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_global_ridge_graph_strictly_causal_and_coherent():
    m = GlobalRidgeGraph()
    hist = [
        {
            "date": "2026-10-18",
            "season": "2026-27",
            "home_club_id": "A",
            "away_club_id": "B",
            "home_sets": 3,
            "away_sets": 0,
            "set_scores": [
                {"home_pts": 25, "away_pts": 18},
                {"home_pts": 25, "away_pts": 19},
                {"home_pts": 25, "away_pts": 20},
            ],
        },
        {
            "date": "2026-10-20",
            "season": "2026-27",
            "home_club_id": "B",
            "away_club_id": "C",
            "home_sets": 3,
            "away_sets": 1,
            "set_scores": [
                {"home_pts": 25, "away_pts": 20},
                {"home_pts": 22, "away_pts": 25},
                {"home_pts": 25, "away_pts": 18},
                {"home_pts": 25, "away_pts": 21},
            ],
        },
        {
            "date": "2026-10-22",
            "season": "2026-27",
            "home_club_id": "C",
            "away_club_id": "D",
            "home_sets": 3,
            "away_sets": 2,
            "home_points_est": 108,
            "away_points_est": 102,
        },
        {
            "date": "2026-10-25",
            "season": "2026-27",
            "home_club_id": "A",
            "away_club_id": "C",
            "home_sets": 3,
            "away_sets": 0,
            "home_points_est": 75,
            "away_points_est": 55,
        },
        {
            "date": "2026-10-28",
            "season": "2026-27",
            "home_club_id": "D",
            "away_club_id": "A",
            "home_sets": 0,
            "away_sets": 3,
            "home_points_est": 54,
            "away_points_est": 75,
        },
        {
            "date": "2026-10-30",
            "season": "2026-27",
            "home_club_id": "B",
            "away_club_id": "D",
            "home_sets": 3,
            "away_sets": 1,
            "home_points_est": 96,
            "away_points_est": 80,
        },
    ]
    for r in hist:
        m.update(r)

    pred = m.predict({"date": "2026-11-05", "season": "2026-27", "home_club_id": "A", "away_club_id": "D"})
    assert 0.70 < pred["p_home"] < 0.999
    sp = pred["set_probs"]
    # Exact 1C coherence: sum(3:0,3:1,3:2) == p_home
    assert abs((sp["3:0"] + sp["3:1"] + sp["3:2"]) - pred["p_home"]) < 1e-12
    assert abs(sum(sp.values()) - 1.0) < 1e-12
    assert pred["diagnostics"]["ridge_winsor_diff"] > 2.0


def test_stage11_unnormalized_logit_pool_and_js_parity():
    ph, pa = stage9_hybrid_probs(0.75, 0.70, 0.72, 0.68, 0.74, 0.76)
    assert abs(ph + pa - 1.0) < 1e-12
    # Unnormalized sum(w)=1.1277 sharpens strong consensus > 0.75
    assert ph > 0.75

    # Verify JS mirror contains identical Stage-11 weights and isPl fix
    js_txt = (PROJECT_ROOT / "app" / "static" / "static_engine.js").read_text(encoding="utf-8")
    for k, val in STAGE11_LOGIT_WEIGHTS.items():
        assert f"{k}: {val}" in js_txt
    assert 'startsWith("PL_") ? 1 : 0' in js_txt
    assert 'endsWith("_M") ? 1 : 0' in js_txt
    assert "baseErr + 15.0 * stdP" in js_txt


def test_minefield_v2_risk_profile():
    # High-confidence unanimous match -> clean
    clean = compute_match_risk_profile(
        0.82, 6, 6, engine_probs=[0.81, 0.83, 0.80, 0.82, 0.84, 0.82]
    )
    assert clean["tier"] == "clean"
    assert clean["error_risk_score"] < 25.0

    # Split-vote close match -> minefield with higher std_p penalty
    mf = compute_match_risk_profile(
        0.54, 4, 6, engine_probs=[0.55, 0.42, 0.61, 0.48, 0.57, 0.59]
    )
    assert mf["tier"] == "minefield"
    assert mf["is_minefield"] is True
    assert mf["engine_std_pp"] > 5.0


def test_it_m_club_registry_and_travel_matrix_fixed():
    assert len(IT_M_2026_27_DEFAULT_CLUBS) == 12
    assert "it_m_tinet_prata_di_pordenone" in IT_M_2026_27_DEFAULT_CLUBS
    assert "it_m_m_g_grottazzolina" not in IT_M_2026_27_DEFAULT_CLUBS
    assert resolve_it_m_club("Prata") == "it_m_tinet_prata_di_pordenone"

    mat = json.loads((PROJECT_ROOT / "app" / "data" / "arena_travel_matrix_it.json").read_text(encoding="utf-8"))
    prata = mat["clubs"]["it_m_tinet_prata_di_pordenone"]
    assert prata["canonical_name"] == "Tinet Prata di Pordenone"
    assert prata["arena_name"] == "PalaPrata"
    assert isinstance(prata["historical_venues"], list)
    assert mat["clubs"]["it_m_m_g_grottazzolina"]["active_2026_27"] is False


def test_ai_v2_schema_flattening_and_spam_and_it_guardrails():
    raw_schema = AiLlmExtractionPayload.model_json_schema()
    flat = _build_gemini_safe_schema(raw_schema)
    dumped = json.dumps(flat)
    assert "$defs" not in dumped
    assert "$ref" not in dumped
    assert "anyOf" not in dumped

    # Multi-sport / ticket / TV spam blocked
    assert _GARBAGE_ARTICLE_RE.search("GKS Katowice: Trener Rafał Górak przed meczem Ekstraklasy")
    assert _GARBAGE_ARTICLE_RE.search("O której dzisiaj mecz PlusLigi? Transmisja na żywo")
    assert _GARBAGE_ARTICLE_RE.search("BILETY! Sprzedaż biletów na mecz Skry")
    assert not _GARBAGE_ARTICLE_RE.search("Bartosz Kurek z kontuzją przed hitem PlusLigi")

    # Italian Tier-1 sources & football spam banlist
    assert classify_source_tier("https://www.volleyball.it/notizie/superlega-perugia") == "tier1"
    assert classify_source_tier("https://www.ivolleymagazine.it/2026/12/trentino-news") == "tier1"
    assert classify_source_tier("https://gol24.pl/gks-katowice-pilka") == "banned"
    assert classify_source_tier("https://transfery.info/gks-katowice") == "banned"
    assert "perugia" in build_club_aliases("it_m_sir_safety_perugia", "Sir Susa Vim Perugia")

    # Snippet preserves > 490 chars (fixes BUG AI-1)
    src = AiSourceItem(
        id="S1",
        title="Kontuzja gwiazdy",
        url="https://www.polsatsport.pl/wiadomosc/2026-12-20/test/",
        domain="polsatsport.pl",
        source_tier="tier1",
        snippet="A" * 1800,
    )
    assert len(src.snippet) == 1800


def test_ai_v2_two_pass_reasoning_and_stage9_context_injection():
    calls = []

    def fake_llm(**kwargs):
        calls.append(kwargs)
        payload = {
            "factors": [],
            "headline_pl": "Wyrównane starcie przy rozbieżności modeli",
            "match_flow_pl": "Mecz zapowiada się na zacięte 4-5 setów.",
            "reasoning_pl": "Silniki Stage-11 są podzielone, co zwiększa niepewność przedmeczową.",
            "watch_before_whistle_pl": "Sprawdź składy na 30 minut przed meczem.",
            "overall_confidence": "low",
        }
        return json.dumps(payload), []

    match_detail = {
        "match_id": "PL_M_2026-27_TEST",
        "date": "2026-12-28",
        "time": "17:30",
        "home_team": "BOGDANKA LUK Lublin",
        "away_team": "Aluron CMC Warta Zawiercie",
        "p_home": 0.55,
        "p_away": 0.45,
        "fair_odds_home": 1.82,
        "fair_odds_away": 2.22,
        "top_exact_score": "3:1",
        "top_exact_prob": 0.24,
        "p_3sets": 0.30,
        "p_4sets": 0.40,
        "p_5sets": 0.30,
        "home_rating": 1680.0,
        "away_rating": 1670.0,
        "tp": {"median": 186.0, "iqr_low": 168.0, "iqr_high": 203.0},
        "stage9_consensus": {
            "p_hybrid_home": 0.54,
            "votes_home": 4,
            "total_engines": 6,
            "agreement": "divergence",
            "global_ridge": {"p_home": 0.48},
            "vortex": {"p_home": 0.59},
            "risk_profile": {
                "tier": "minefield",
                "label_pl": "Ryzyko błędu",
                "error_risk_score": 47.2,
                "engine_std_pp": 4.8,
                "is_minefield": True,
                "reasons_pl": ["Rozbieżność silników (4/6)"],
            },
        },
    }
    sys_i, prm = _build_extraction_prompts(
        match_detail=match_detail,
        sources=[],
        today_iso="2026-12-21",
        recap_memory="- Lublin: residual +1.97 W vs 1C",
        league_id="PL_M",
    )
    assert "KONSENSUS 6 SILNIKÓW STAGE-11" in prm
    assert "UWAGA SPLIT-VOTE" in prm
    assert "PAMIĘĆ RECAPÓW POMECZOWYCH" in prm

    # Verify Italian analyzer uses ItalianVolleyballNewsCollector by default
    it_an = MatchAiAnalyzer(league_id="IT_M", llm_caller=fake_llm, api_key="test-key")
    assert isinstance(it_an.news_collector, ItalianVolleyballNewsCollector)


def test_extended_precut_lineup_detects_missing_top30_star():
    live_pms = {
        f"p{i}": {
            "club_id": "pl_m_test",
            "player_id": f"p{i}",
            "player_name": "Wilfredo Leon" if i == 1 else f"Gracz Testowy{i:02d}",
            "position_pl": "Atakujący" if i == 1 else "Przyjmujący",
            "score_rank": 5 if i == 1 else 60 + i,
            "mvp_rank": 4 if i == 1 else 60 + i,
            "missed_recent_matches": 0,
        }
        for i in range(1, 12)
    }
    # 16-player pre-cut travel squad missing Top-5 star Wilfredo Leon
    prot = [{"norm_name": f"gracz testowy{i:02d}", "position_pl": "Przyjmujący"} for i in range(2, 18)]
    res = diff_protocol_against_live_pms(
        club_id="pl_m_test", protocol_roster=prot, live_pms_by_key=live_pms
    )
    assert res["protocol_status"] == "full_squad_pre_cut"
    assert res["missing_key_players"] == []
    assert len(res["extended_missing_stars"]) == 1
    assert res["extended_missing_stars"][0]["player_name"] == "Wilfredo Leon"
    assert res["extended_missing_stars"][0]["confirmation_hint"] == "doubtful"


def test_closed_loop_map_calibration_updates_active_lambdas():
    # Create 6 synthetic pre-match frozen settled matches where SOFT AI delta helps LL
    played_rows = []
    insights_by_id = {}
    for i in range(6):
        mid = f"M_{i}"
        played_rows.append(
            {
                "match_id": mid,
                "season": "2026-27",
                "date": f"2026-12-0{i+1}",
                "y_home": 1,
                "y_exact_idx": 1,
            }
        )
        insights_by_id[mid] = {
            "match_id": mid,
            "eligible_for_ab": True,
            "pre_match_locked_at_utc": "2026-12-01T10:00:00Z",
            "kickoff_utc": "2026-12-01T17:00:00Z",
            "raw_delta_logit": 0.20,
            "effective_delta_logit": 0.20,
            "factors_accepted": [{"category": "european_cup_fatigue", "delta_logit": 0.20}],
            "raw_1c": {"p_home": 0.55},
            "ai_1c": {"p_home": 0.60},
        }
    ab_rep, new_state, _ = evaluate_paired_ai_ab(
        pd.DataFrame(played_rows),
        insights_by_id,
        cal_state={
            "mode": "active",
            "active_lambda": 1.0,
            "active_lambda_hard": 1.0,
            "active_lambda_soft": 1.0,
            "mode_hard": "active",
            "mode_soft": "active",
        },
    )
    # With n_soft = 6 >= 5, active_lambda_soft must update from 1.0 toward Empirical-Bayes MAP!
    assert ab_rep["map_telemetry"]["n_soft"] == 6
    assert new_state["active_lambda_soft"] == round(min(1.0, max(0.15, ab_rep["map_telemetry"]["map_lambda_soft"])), 3)
    assert new_state["active_lambda_soft"] < 1.0


def test_build_team_recap_memory_and_s7a_safe_gating():
    recaps = {
        "m1": {
            "match_id": "m1",
            "date": "2026-11-01",
            "home_club_id": "H",
            "away_club_id": "A",
            "home_sets": 3,
            "away_sets": 2,
            "p_home_prematch": 0.30,
            "verdict": "upset",
            "lesson": {"type": "variance"},
        }
    }
    mem = build_team_recap_memory(
        recaps, home_club_id="H", away_club_id="A", home_team="GKS Katowice", away_team="Warta Zawiercie"
    )
    assert "+0.70 W" in mem
    assert "-0.70 W" in mem

    # S7a returns zero cleanly when no dated lineups match unknown clubs
    prior = CrossLeagueRosterTransferPrior(league_id="PL_M", season="2026-27")
    res = prior.score_match(
        home_club_id="unknown_h",
        away_club_id="unknown_a",
        match_date="2026-12-22",
        home_season_games=5,
        away_season_games=5,
    )
    assert res["active"] is False
    assert res["delta_logit"] == 0.0


def test_it_m_players_catalog_builds_without_error():
    from app.it_service import _build_it_players_catalog

    players = _build_it_players_catalog(set())
    assert isinstance(players, list)
    assert len(players) > 100
    assert "shock_logit" in players[0] and "player_name" in players[0]
    assert players[0]["player_name"] == players[0]["player_name"].lower()
    assert "display_name" in players[0]


def test_stage12_v9_glicko2_v2_and_subengines_and_recap_memory_fixes():
    import numpy as np
    from app.ai_guardrails import sanitize_narrative_against_1c
    from app.stage9_models.glicko2_v2 import (
        GLICKO2_V2_CALIBRATORS,
        IT_M_TIER1_SET_MODEL_V9,
        apply_log_mono_tail,
        calibrate_glicko2_v2_logit,
    )
    from app.stage9_models.vortex_rally_engine import VortexRallyEquilibrium
    from app.stage9_models.hodge_graph_field import VolleyHodgeField
    from app.stage9_models.cross_league_roster_field import CrossLeagueRosterField
    from deploy.sync_external_cups import _match_pl_m_club_from_text
    from deploy.sync_superlega_live import merge_match_records

    # 1. Glicko2-v2 log_mono tail is strictly monotonic and preserves below-threshold logits
    thr = GLICKO2_V2_CALIBRATORS["PL_M"]["tail_thr"]
    assert abs(apply_log_mono_tail(1.0, 0.35277, thr) - 1.0) < 1e-12
    z_a = apply_log_mono_tail(2.0, 0.35277, thr)
    z_b = apply_log_mono_tail(3.5, 0.35277, thr)
    assert thr < z_a < z_b < 3.5
    p_neu, _, hca_neu = calibrate_glicko2_v2_logit(0.0, 0.25, True, league_id="PL_M")
    assert abs(p_neu - 0.5) < 1e-9 and hca_neu == 0.0
    assert 0.5 < IT_M_TIER1_SET_MODEL_V9["sigma_u"] < 0.8

    # 2. GlobalRidgeGraph v2: exact neutral-court Home<->Away symmetry & np.ndarray set_scores support
    gr = GlobalRidgeGraph()
    eq_pred = gr.predict({
        "date": "2026-12-20", "season": "2026-27",
        "home_club_id": "X", "away_club_id": "Y", "is_neutral_venue": True,
    })
    assert abs(eq_pred["p_home"] - 0.5) < 1e-9
    gr.update({
        "date": "2026-12-10", "season": "2026-27", "home_club_id": "X", "away_club_id": "Y",
        "home_sets": 3, "away_sets": 0,
        "set_scores": np.array([{"home_pts": 25, "away_pts": 15}, {"home_pts": 25, "away_pts": 16}, {"home_pts": 25, "away_pts": 17}], dtype=object),
    })
    assert len(gr._history) == 1 and gr._history[0][6] > 6.5

    # 3. Sub-engine v2 defaults (uncapped beta_temp, curl_direct_weight=0.0, drought phase decay)
    vx = VortexRallyEquilibrium()
    assert vx.temp_beta_max == 3.0
    hdg = VolleyHodgeField()
    assert hdg.temp_max == 3.0 and hdg.curl_direct_weight == 0.0 and hdg.use_winsor_setscores is True
    crs = CrossLeagueRosterField(auto_load_data=False)
    assert crs.temp_beta_max == 3.0

    # 4. build_team_recap_memory handles nested production schema (actual/pre/verdict.key/lesson.key)
    nested_recaps = {
        "m2": {
            "match_id": "m2",
            "date": "2026-12-10",
            "home_club_id": "H",
            "away_club_id": "A",
            "actual": {"home_sets": 3, "away_sets": 2},
            "pre": {"p_home_pct": 30.0},
            "verdict": {"key": "upset"},
            "lesson": {"key": "variance"},
        }
    }
    mem_n = build_team_recap_memory(
        nested_recaps, home_club_id="H", away_club_id="A", home_team="Home Club", away_team="Away Club"
    )
    assert "+0.70 W" in mem_n and "wariancja=1" in mem_n and "ost.5: [upset]" in mem_n

    # 5. Narrative Number Guard allows Stage-12 consensus & live box_stats percentages
    raw_s = {"p_home": 0.62, "p_away": 0.38}
    txt = "Model daje gospodarzom 62%, a silnik Ridge wskazuje 68% przy skuteczności ataku 55.9%."
    out_txt, replaced = sanitize_narrative_against_1c(
        txt, raw_s, raw_s, "FALLBACK", extra_allowed_pcts=[68.0, 55.9]
    )
    assert replaced is False and out_txt == txt

    # 6. CEV false-positive exclusion (Serbian Milanovac & German Düren never match Allianz Milano)
    it_aliases = {"it_m_powervolley_milano": ["milano", "allianz milano", "powervolley"]}
    assert _match_pl_m_club_from_text("Takovo Gornji Milanovac", it_aliases) is None
    assert _match_pl_m_club_from_text("SWD powervolleys Düren", it_aliases) is None
    assert _match_pl_m_club_from_text("Allianz Milano", it_aliases) == "it_m_powervolley_milano"

    # 7. SuperLega synthetic _G placeholder purge when real numeric match_id arrives
    merged = merge_match_records(
        {
            "IT_M_2026-27_G67": {
                "match_id": "IT_M_2026-27_G67",
                "season": "2026-27",
                "date": "2026-12-26",
                "home_club_id": "it_m_sir_safety_perugia",
                "away_club_id": "it_m_itas_trentino",
                "status": "scheduled",
            }
        },
        [
            {
                "match_id": "IT_M_2026-27_89421",
                "season": "2026-27",
                "date": "2026-12-26",
                "home_club_id": "it_m_sir_safety_perugia",
                "away_club_id": "it_m_itas_trentino",
                "status": "scheduled",
            }
        ],
    )
    assert len(merged) == 1 and merged[0]["match_id"] == "IT_M_2026-27_89421"

