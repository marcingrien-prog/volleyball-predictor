"""
Stage 12 (v10.0) End-to-End Audit, Mathematical Parity, IT_M API & PWA Integrity Test Suite.

Covers all 5 audit pillars upgraded across Phases 1A..3B:
  - IT_M SuperLega backend (`it_service.py`) & FastAPI routes (`main.py`)
  - Markov LUT bicubic interpolation accuracy (`< 1e-5` vs exact DP)
  - Stage-9 Level-2 Pre-2026-27 checkpoint bit-parity (`< 1e-6`)
  - AI guardrails: EU CET/CEST DST, Student's t, unshrunk MAP lambda, Shadow auto-recovery, VORP shocks
  - S7a positional Z-score (elite liberos & setters positive!)
  - Logistics rail/flight cap, secondary arena, altitude, Two-Leg 2-Set Clinch & Golden Set
  - Kelly `Core_MatchOnly` 0.85x multiplier & raw vs post-tax CLV separation
  - 6-file PWA v10.0 cache consistency, CSP safety (no inline onerror=), and static bundle coherence
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.ai_guardrails import _EuropeWarsawFallbackTZ, _rank_to_live_shock_logit
from app.ai_insights_store import (
    _student_t_95,
    evaluate_paired_ai_ab,
)
from app.coherent_overlay import compute_two_leg_clinch_probs
from app.it_service import (
    build_it_m_bootstrap,
    compute_it_ou,
    compute_it_price,
    compute_it_shock,
)
from app.league_common import build_motivation_flags, compute_table_ranks, detect_playoff_return_leg
from app.main import app as fastapi_app
from app.schemas import OuRequest, PriceRequest, ShockRequest
from app.stage9_logistics import PlusLigaTravelLogistics
from app.stage9_models.base import _solve_set_markov_chain_exact, solve_set_markov_chain
from app.stage9_models.roster_transfer_prior import (
    _norm_player_name,
    build_frozen_preseason_player_skills,
)
from src.stage2.bet_ledger import log_bet, set_closing_odds
from src.stage2.betting_math import (
    price_market,
    super_przewaga_probs,
)
from src.stage2.coldstart_shock import PreMatchShockAdjuster
from src.stage2.set_model import CoherentBo5SetModel, compute_causal_seasonal_sweep_bias

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_markov_lut_bicubic_parity_vs_exact_dp():
    rng = np.random.default_rng(42)
    max_err_25 = 0.0
    max_err_15 = 0.0
    for _ in range(120):
        ph = float(rng.uniform(0.45, 0.84))
        pa = float(rng.uniform(0.45, 0.84))
        e25 = abs(solve_set_markov_chain(ph, pa, 25) - _solve_set_markov_chain_exact(ph, pa, 25))
        e15 = abs(solve_set_markov_chain(ph, pa, 15) - _solve_set_markov_chain_exact(ph, pa, 15))
        max_err_25 = max(max_err_25, e25)
        max_err_15 = max(max_err_15, e15)
    assert max_err_25 < 1e-5, f"25-pt Markov LUT error too high: {max_err_25}"
    assert max_err_15 < 1e-5, f"15-pt Markov LUT error too high: {max_err_15}"


def test_eu_warsaw_dst_fallback_cet_and_cest():
    tz = _EuropeWarsawFallbackTZ()
    # Winter (Jan -> CET UTC+1)
    assert tz.utcoffset(datetime(2027, 1, 15, 18, 0)).total_seconds() == 3600
    assert tz.tzname(datetime(2027, 1, 15, 18, 0)) == "CET"
    # Summer / Play-Offs (April -> CEST UTC+2)
    assert tz.utcoffset(datetime(2027, 4, 20, 18, 0)).total_seconds() == 7200
    assert tz.tzname(datetime(2027, 4, 20, 18, 0)) == "CEST"
    # Last Sunday of March 2027 is March 28 at 02:00
    assert tz.utcoffset(datetime(2027, 3, 28, 1, 30)).total_seconds() == 3600
    assert tz.utcoffset(datetime(2027, 3, 28, 3, 30)).total_seconds() == 7200


def test_student_t_shadow_recovery_and_unshrunk_map_lambda():
    # Exact Student's t critical value > normal 1.645 for small df and converges as df grows
    assert _student_t_95(9) > 1.80
    assert _student_t_95(200) < 1.66

    played_rows = []
    insights_by_id = {}
    # Create 18 shadow-mode records where shadow_ai_1c clearly improves over raw_1c
    for i in range(18):
        mid = f"PL_M_2026-27_TEST_{i:02d}"
        played_rows.append(
            {
                "match_id": mid,
                "season": "2026-27",
                "date": f"2026-11-{(i % 20) + 1:02d}",
                "home_sets": 3,
                "away_sets": 1,
                "y_home": 1,
                "y_exact_idx": 1,
            }
        )
        insights_by_id[mid] = {
            "match_id": mid,
            "eligible_for_ab": True,
            "pre_match_locked_at_utc": f"2026-11-{(i % 20) + 1:02d}T14:00:00Z",
            "kickoff_utc": f"2026-11-{(i % 20) + 1:02d}T17:30:00Z",
            "calibration_mode_used": "shadow",
            "ai_lambda_applied": 0.0,
            "effective_delta_logit": 0.0,
            "shadow_delta_logit": 0.35,
            "raw_1c": {
                "p_home": 0.55,
                "p_away": 0.45,
                "exact_scores": [
                    {"score": "3:0", "prob": 0.22},
                    {"score": "3:1", "prob": 0.20},
                    {"score": "3:2", "prob": 0.13},
                    {"score": "2:3", "prob": 0.12},
                    {"score": "1:3", "prob": 0.17},
                    {"score": "0:3", "prob": 0.16},
                ],
                "top_exact_score": "3:0",
            },
            "ai_1c": {
                "p_home": 0.55,
                "p_away": 0.45,
                "exact_scores": [
                    {"score": "3:0", "prob": 0.22},
                    {"score": "3:1", "prob": 0.20},
                    {"score": "3:2", "prob": 0.13},
                    {"score": "2:3", "prob": 0.12},
                    {"score": "1:3", "prob": 0.17},
                    {"score": "0:3", "prob": 0.16},
                ],
                "top_exact_score": "3:0",
            },
            "shadow_ai_1c": {
                "p_home": 0.64,
                "p_away": 0.36,
                "exact_scores": [
                    {"score": "3:0", "prob": 0.28},
                    {"score": "3:1", "prob": 0.23},
                    {"score": "3:2", "prob": 0.13},
                    {"score": "2:3", "prob": 0.10},
                    {"score": "1:3", "prob": 0.14},
                    {"score": "0:3", "prob": 0.12},
                ],
                "top_exact_score": "3:0",
            },
            "factors_accepted": [{"category": "injury_absence", "impact_logit_side": -0.35}],
        }

    played_df = pd.DataFrame(played_rows)
    # Start in shadow mode -> auto-recovery MUST detect improvement via shadow_ai_1c!
    ab, new_state, _ = evaluate_paired_ai_ab(
        played_df,
        insights_by_id,
        cal_state={"mode": "shadow", "active_lambda": 0.0, "mode_hard": "shadow", "active_lambda_hard": 0.0},
    )
    assert ab["paired_all"]["delta_log_loss"] < -0.05
    assert ab["paired_all"]["t_crit_95"] > 1.70
    assert ab["paired_all"]["power_sufficient"] is False
    assert new_state["mode"] == "active", f"Shadow mode failed to auto-recover: {new_state}"
    assert new_state["active_lambda"] > 0.0
    # MAP lambda estimator uses unshrunk shadow_delta_logit (not zero effective_delta_logit!)
    assert ab["map_telemetry"]["n_hard"] == 18
    assert ab["map_telemetry"]["map_lambda_hard"] > 0.70


def test_s7a_positional_zscore_rewards_elite_liberos_and_setters():
    sk_pl = build_frozen_preseason_player_skills("2026-27", "PL_M")
    sk_it = build_frozen_preseason_player_skills("2026-27", "IT_M")
    assert sk_pl[_norm_player_name("pawel zatorski")][0] > 0.5
    assert sk_pl[_norm_player_name("jakub popiwczak")][0] > 0.0
    assert sk_pl[_norm_player_name("marcin janusz")][0] > 0.0
    assert sk_pl[_norm_player_name("wilfredo leon venero")][0] > 0.8
    assert sk_it[_norm_player_name("simone giannelli")][0] > 1.0
    assert sk_it[_norm_player_name("fabio balaso")][0] > 0.0


def test_vorp_setter_and_libero_shock_scaling():
    adj = PreMatchShockAdjuster(gender="M")
    assert adj.presets["setter_elite"] < adj.presets["setter"] < adj.presets["setter_backup"] < 0.0
    assert abs(adj.presets["libero"] - (-0.050)) < 1e-9  # Backward-compatible Stage 3 contract

    # Live VORP ranking tiers in ai_guardrails
    s_elite = _rank_to_live_shock_logit({"position_pl": "Rozgrywający", "mvp_rank": 10, "sets": 45})
    s_backup = _rank_to_live_shock_logit({"position_pl": "Rozgrywający", "mvp_rank": None, "sets": 8})
    l_elite = _rank_to_live_shock_logit({"position_pl": "Libero", "rec_rank": 5, "sets": 40})
    l_std = _rank_to_live_shock_logit({"position_pl": "Libero", "rec_rank": None, "sets": 15})
    assert s_elite < s_backup < 0.0
    assert l_elite < l_std < 0.0


def test_kelly_core_matchonly_multiplier_and_clv_raw_vs_tax(tmp_path: Path):
    res_full = price_market(
        probs=[0.65, 0.35],
        odds=[1.60, 2.50],
        labels=["home", "away"],
        market="ml",
        rd_sum=95.0,
        tax_rate=0.0,
        bankroll=100.0,
        model_mode="Full_Boxscore",
        has_live_boxscore=True,
    )
    res_core = price_market(
        probs=[0.65, 0.35],
        odds=[1.60, 2.50],
        labels=["home", "away"],
        market="ml",
        rd_sum=95.0,
        tax_rate=0.0,
        bankroll=100.0,
        model_mode="Core_MatchOnly",
        has_live_boxscore=False,
    )
    assert res_core["multipliers"]["m_mode"] == 0.85
    assert res_full["multipliers"]["m_mode"] == 1.00
    assert res_core["selections"][0]["stake_pct"] < res_full["selections"][0]["stake_pct"]

    # Super Przewaga backward compatibility + hysteresis option
    p_sp_def = super_przewaga_probs(0.60, 0.40, 0.12, 0.12)
    p_sp_hys = super_przewaga_probs(0.60, 0.40, 0.12, 0.12, hysteresis_2_0_share=0.145)
    assert p_sp_def == pytest.approx((0.62, 0.42), abs=1e-9)
    assert p_sp_hys[0] < p_sp_def[0]

    # BetLedger splits raw CLV vs post-tax CLV cleanly
    led_path = tmp_path / "ledger.jsonl"
    entry, _ = log_bet(
        match_id="PL_M_2026-27_R1_01",
        date="2026-12-28",
        home_team="A",
        away_team="B",
        market="ml",
        selection="home",
        odds_taken=2.20,
        stake_units=1.0,
        p_model=0.58,
        rd_sum=95.0,
        tax_rate=0.12,
        ledger_path=led_path,
    )
    upd = set_closing_odds(
        entry["bet_id"],
        closing_odds_vec=[1.95, 1.95],
        selection_index=0,
        ledger_path=led_path,
    )
    assert upd["clv_raw_pct"] > upd["clv_odds_pct"]
    assert upd["clv_raw_pct"] > 9.0  # 2.20 vs 1.95 raw market beat!


def test_logistics_clinch_and_causal_sweep_bias():
    log_it = PlusLigaTravelLogistics(league_id="IT_M")
    tr = log_it.domestic_travel("it_m_powervolley_milano", "it_m_top_volley_latina_cisterna_volley")
    assert tr["est_road_km"] > 550.0
    assert tr["est_travel_hours"] < 6.5  # Rail/flight cap applied
    assert log_it.get_club_capacity("it_m_powervolley_milano", "Unipol Forum") == 12700
    assert log_it.get_club_altitude("it_m_sir_safety_perugia") == 400.0

    # Two-leg clinch telemetry
    is_ret, tel = detect_playoff_return_leg(
        is_playoff=True,
        match_date_str="2027-04-12",
        home_club_id="club_a",
        h2h_recent=[{"date": "2027-04-08", "home_club_id": "club_b", "score": "1:3"}],
        p_3_0=0.30,
        p_3_1=0.25,
        p_3_2=0.15,
        p_2_3=0.12,
        p_1_3=0.10,
        p_0_3=0.08,
    )
    assert is_ret is True and tel is not None
    # Club A won 3:1 away in Leg 1 -> needs 2 sets at home (82%), 0:3/1:3 -> Golden Set (18%)
    assert tel["p_home_advance_direct"] == pytest.approx(0.82, abs=1e-4)
    assert tel["p_golden_set"] == pytest.approx(0.18, abs=1e-4)

    # CoherentBo5SetModel sweep_bias preserves exact ML coherence (max_ml_err == 0.0)
    sm = CoherentBo5SetModel(sigma_u=0.565, tau_5=0.70, hca_5_mult=0.23, set4_bias=0.12, c_rd=0.226, sweep_bias=0.31)
    pred = sm.predict_from_match_prob(np.array([0.75, 0.50, 0.25]))
    ml_sum = pred["p_exact"][:, :3].sum(axis=1)
    assert float(np.max(np.abs(ml_sum - pred["p_home"]))) < 1e-6
    # Positive sweep_bias increases P(3 sets) vs zero sweep_bias
    sm0 = CoherentBo5SetModel(sigma_u=0.565, tau_5=0.70, hca_5_mult=0.23, set4_bias=0.12, c_rd=0.226, sweep_bias=0.0)
    pred0 = sm0.predict_from_match_prob(np.array([0.75, 0.50, 0.25]))
    assert float(pred["p_3sets"][0]) > float(pred0["p_3sets"][0])

    # Table ranks & motivation flags
    ranks = compute_table_ranks([
        {"club_id": "c1", "league_points": 20, "wins": 7, "sets_for": 21, "sets_against": 0},
        {"club_id": "c2", "league_points": 20, "wins": 7, "sets_for": 21, "sets_against": 5},
    ])
    assert ranks["c1"] == 1 and ranks["c2"] == 2
    flags = build_motivation_flags(
        home_profile={"played": 23, "league_points": 32, "table_rank": 8},
        away_profile={"played": 23, "league_points": 5, "table_rank": 14},
        home_fallback_rank=8,
        away_fallback_rank=14,
        cut_top8=33,
        cut_rel=18,
        n_clubs=14,
        regular_season_games=26,
        late_window_games=7,
        is_playoff=False,
    )
    assert any("MOTIVATION_EDGE_HOME" in f for f in flags)


def test_it_m_service_and_fastapi_routes_e2e():
    boot = build_it_m_bootstrap()
    assert boot["league_id"] == "IT_M"
    live_acc = boot["model_accuracy"]["it_m_2026_27_live"]
    assert live_acc["model_evaluated"] == "v9_Champion_1C"
    assert live_acc["winner_acc_pct"] >= 75.0
    assert live_acc["ou_live_audit"]["n"] > 0
    assert abs(live_acc["ou_live_audit"]["bias_pts"]) < 4.0  # Down from +6.22 pts!
    assert live_acc["exact_top3_pct"] is not None

    mid = boot["matches"][0]["match_id"]
    shk = compute_it_shock(ShockRequest(match_id=mid, home_absent=["setter"]))
    assert shk["match_id"] == mid and shk["delta_shock_logit"] < 0.0
    ou = compute_it_ou(OuRequest(match_id=mid, line=180.5))
    assert abs(ou["p_over"] + ou["p_under"] - 1.0) < 1e-5
    prc = compute_it_price(PriceRequest(match_id=mid, market="ml", odds=[1.85, 2.05], tax_rate=0.0))
    assert prc["match_id"] == mid and len(prc["selections"]) == 2

    # FastAPI IT_M routes
    with TestClient(fastapi_app) as client:
        r_boot = client.get("/api/bootstrap?league=IT_M")
        assert r_boot.status_code == 200
        assert r_boot.json()["league_id"] == "IT_M"

        r_m = client.get(f"/api/match/{mid}")
        assert r_m.status_code == 200
        assert r_m.json()["match_id"] == mid

        r_ou = client.post("/api/ou", json={"match_id": mid, "line": 180.5})
        assert r_ou.status_code == 200

        r_shk = client.post("/api/shock", json={"match_id": mid, "home_absent": ["setter"], "away_absent": []})
        assert r_shk.status_code == 200 and r_shk.json()["has_shock"] is True

        r_aud = client.get("/api/audit?league=IT_M")
        assert r_aud.status_code == 200 and r_aud.json()["league_id"] == "IT_M"


def test_pwa_v10_6file_integrity_and_csp_safety():
    idx = (PROJECT_ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    sw = (PROJECT_ROOT / "app" / "static" / "sw.js").read_text(encoding="utf-8")
    appjs = (PROJECT_ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
    uijs = (PROJECT_ROOT / "app" / "static" / "ui_components.js").read_text(encoding="utf-8")
    css = (PROJECT_ROOT / "app" / "static" / "styles.css").read_text(encoding="utf-8")
    man = (PROJECT_ROOT / "app" / "static" / "manifest.webmanifest").read_text(encoding="utf-8")
    mcw = PROJECT_ROOT / "app" / "static" / "mc_worker.js"
    mcw_txt = mcw.read_text(encoding="utf-8")

    assert mcw.exists()
    assert "?v=11.0" in idx
    assert 'CACHE_NAME = "plusliga-oled-v11.0"' in sw
    assert "/static/mc_worker.js?v=11.0" in sw
    assert "icon-512.png" not in sw  # Stripped 396KB icon from initial SW precache!
    assert 'BUNDLE_VERSION = "11.0"' in appjs
    assert 'ASSET_VERSION = "11.0"' in uijs
    assert "?v=11.0" in man

    # v11.0 Visual Overhaul integrity checks
    assert "theme-icon-carbon" in idx
    assert 'data-theme="carbon"' in css
    assert 'data-league="IT_M"' in css
    assert "background-attachment: fixed" not in css
    assert "renderEngineSpectrumSvg" in uijs and "renderEngineSpectrumSvg" in appjs
    assert "renderFormSparklineSvg" in uijs and "renderFormSparklineSvg" in appjs
    assert "renderMiniSparklineSvg" in uijs and "renderMiniSparklineSvg" in appjs
    assert "renderTacticalAdvantageZones" in uijs and "renderTacticalAdvantageZones" in appjs
    assert "renderPlayoffBracketSvg" in uijs and "renderPlayoffBracketSvg" in appjs
    assert "matchday-carousel" in appjs and "mc-versus" in appjs and "recap-scoreboard" in appjs
    assert "bracket" in mcw_txt and "qfPairs" in mcw_txt and "champion" in mcw_txt

    # CSP hygiene: zero inline onerror= or onclick= handlers in ui_components.js & index.html
    assert "onerror=" not in uijs
    assert "onclick=" not in uijs
    assert "onerror=" not in idx
    assert "onclick=" not in idx
    # No dead removed modal bindings in app.js
    assert "btn-closing-save" not in appjs
    assert "btn-logbet-confirm" not in appjs
    assert "modal-closing" not in idx
    assert "modal-log-bet" not in idx
    # All 12 active SuperLega logos precached
    for club_logo in (
        "it_m_sir_safety_perugia.png",
        "it_m_itas_trentino.png",
        "it_m_cucine_lube_civitanova.png",
        "it_m_gas_sales_bluenergy_piacenza.png",
        "it_m_verona_volley.png",
        "it_m_powervolley_milano.png",
        "it_m_modena_volley.png",
        "it_m_vero_volley_monza.png",
        "it_m_pallavolo_padova.png",
        "it_m_top_volley_latina_cisterna_volley.png",
        "it_m_cuneo_volley.png",
        "it_m_tinet_prata_di_pordenone.png",
    ):
        assert f"/static/logos/{club_logo}?v=11.0" in sw


def test_v11_club_rating_trend_telemetry_pl_and_it():
    with TestClient(fastapi_app) as client:
        r_pl = client.get("/api/bootstrap?league=PL_M")
        assert r_pl.status_code == 200
        pl_boot = r_pl.json()
    pl_ratings = pl_boot.get("ratings") or []
    assert len(pl_ratings) >= 12
    # Every club with played matches exposes a rating_trend ending at its live rating
    for r in pl_ratings:
        tr = r.get("rating_trend")
        assert isinstance(tr, list) and len(tr) >= 2
        assert abs(float(tr[-1]) - float(r["rating"])) <= 0.6

    it_boot = build_it_m_bootstrap()
    it_ratings = it_boot.get("ratings") or []
    assert len(it_ratings) >= 10
    for r in it_ratings:
        tr = r.get("rating_trend")
        assert isinstance(tr, list) and len(tr) >= 2
        assert abs(float(tr[-1]) - float(r["rating"])) <= 0.6
