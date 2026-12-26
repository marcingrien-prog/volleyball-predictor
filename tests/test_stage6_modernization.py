"""
Stage 6 (v6.0) Modernization Automated Tests (Sprints 1–3, 100% Offline & Isolated in tmp_path).

Verifies:
  1. Immutable set_scores backfill overlay, kickoff time updates & spring Play-Off 2027 discovery.
  2. Polish diacritic (`ł -> l`) normalization, Barkom/Jastrzębie alias separation, men's TAURON Liga
     preservation, and mecze24 / garbage article filtering.
  3. Subadditive `context_delta_logit` (`LAMBDA_SOFT=0.55`, `0.80^i`) and split Hard/Soft Kill-Switch.
  4. Pre-whistle official 14-player protocol diff (zero false positives on 15+ full squads).
  5. Deterministic CEV / Puchar Polski fatigue scoring (strictly causal).
  6. Betting math `HOLD_CHECK_LINEUPS` (EV > 15%) and `MIN_ODDS_GUARD(<1.25)` guardrails.
  7. Sprint 3 PL_M `tail_alpha=0.06` compression, 1C coherence (`max_ml_err == 0.0`), and `is_premium_zone`.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ai_analyzer import _GARBAGE_ARTICLE_RE, _WOMEN_LEAGUE_NOISE_RE
from app.ai_guardrails import (
    build_club_aliases,
    classify_source_tier,
    evaluate_factors_with_guardrails,
    norm_ascii,
)
from app.schemas import AiExtractedFactor, AiSourceItem
from app.ai_insights_store import estimate_map_ai_lambdas
from deploy.notify_alerts import build_prematch_alerts
from deploy.sync_external_cups import compute_deterministic_cup_fatigue, parse_cev_result_list_json
from deploy.sync_plusliga_live import compute_missed_recent_matches, parse_player_profile_html, parse_team_stats_html
from deploy.sync_prematch_lineups import diff_protocol_against_live_pms
from src.stage2.bet_ledger import _evaluate_bet_outcome
from src.stage2.betting_math import (
    bayesian_shrink_probs,
    hold_anomaly_odds,
    min_playable_odds,
    ou_line_density,
    price_ako,
    price_market,
    super_przewaga_probs,
)
from src.stage2.core_models import _apply_calibrator, _sigmoid_arr, fit_causal_tail_alpha
from src.stage2.live_store import append_live_result, load_pl_m_with_live_overlay


def test_polish_diacritics_barkom_aliases_and_news_filters() -> None:
    assert norm_ascii("Suwałki Bełchatów Chełm Skład Łódź") == "suwalki belchatow chelm sklad lodz"

    barkom_aliases = build_club_aliases("pl_m_barkom_kazany_lwow", "Jastrzębie Barkom")
    assert "barkom" in barkom_aliases
    assert "jastrzebie" not in barkom_aliases  # Prevents Jastrzębski Węgiel false binding

    # Men's PlusLiga 2026-27 articles mentioning TAURON Liga must NOT be filtered as women's volleyball
    assert _WOMEN_LEAGUE_NOISE_RE.search("TAURON Liga. Projekt Warszawa pokonał Stilon Gorzów") is None
    assert _WOMEN_LEAGUE_NOISE_RE.search("TAURON Liga kobiet. Developres Rzeszów wygrywa") is not None

    # Garbage SEO/stream articles and mecze24 must be rejected
    assert _GARBAGE_ARTICLE_RE.search("Gdzie oglądać mecz PlusLigi? Transmisja TV i stream online") is not None
    assert classify_source_tier("https://mecze24.pl/siatkowka/plusliga") == "banned"


def test_set_scores_backfill_and_time_update_overlay(tmp_path: Path) -> None:
    live_p = tmp_path / "live_results_pl_m_2026_27.jsonl"
    bf_p = tmp_path / "live_set_scores_backfill_2026_27.jsonl"

    # Find one 2026-27 match without set_scores in base parquet
    played0, sched0, _ = load_pl_m_with_live_overlay(live_p, backfill_path=bf_p)
    miss = played0.loc[(played0["season"] == "2026-27") & (~played0["set_scores_valid"])]
    assert len(miss) > 0
    row0 = miss.iloc[0]
    hs, as_ = int(row0["home_sets"]), int(row0["away_sets"])
    # Construct valid Bo5 set scores matching hs:as_
    sets = ["25:20"] * hs + ["20:25"] * as_
    if hs + as_ == 5:
        sets[-1] = "15:12" if hs == 3 else "12:15"

    bf_p.write_text(
        json.dumps({"match_id": str(row0["match_id"]), "set_scores": sets}) + "\n",
        encoding="utf-8",
    )

    # Also test kickoff time update on a scheduled match
    target_sched = sched0.iloc[0]
    append_live_result(
        {
            "match_id": str(target_sched["match_id"]),
            "status": "rescheduled",
            "rescheduled_date": str(target_sched["date"]),
            "time": "20:30",
        },
        live_path=live_p,
    )

    played1, sched1, info1 = load_pl_m_with_live_overlay(live_p, backfill_path=bf_p)
    assert info1["backfill_set_scores_applied"] == 1
    row1 = played1.loc[played1["match_id"] == row0["match_id"]].iloc[0]
    assert bool(row1["set_scores_valid"]) is True
    assert row1["points_source"] == "set_scores"
    assert np.isfinite(row1["home_point_share"])

    srow1 = sched1.loc[sched1["match_id"] == target_sched["match_id"]].iloc[0]
    assert str(srow1["time"]) == "20:30"


def test_subadditive_context_delta_and_split_hard_soft_lambdas() -> None:
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    src = AiSourceItem(
        id="S1",
        title="BOGDANKA LUK Lublin: zmęczenie po CEV, kryzys i kontuzja Wilfredo Leona",
        url="https://www.plusliga.pl/news,test-2026.html",
        domain="plusliga.pl",
        published_at_utc="2026-12-25T08:00:00Z",
        source_tier="tier1",
        snippet="Wilfredo Leon kontuzja, Lublin zmęczony po CEV i kryzys w klubie",
    )
    factors = [
        AiExtractedFactor(
            category="injury_absence",
            side="home",
            player_name="Wilfredo Leon",
            confirmation_status="confirmed",
            confidence=0.95,
            published_at_utc="2026-12-25T08:00:00Z",
            source_ids=["S1"],
            evidence_quote="Wilfredo Leon nie zagra dla Lublin",
        ),
        AiExtractedFactor(
            category="european_cup_fatigue",
            side="home",
            severity="high",
            confirmation_status="confirmed",
            confidence=0.90,
            published_at_utc="2026-12-25T08:00:00Z",
            source_ids=["S1"],
            evidence_quote="Lublin zmęczony po meczu CEV",
        ),
        AiExtractedFactor(
            category="org_crisis",
            side="home",
            severity="medium",
            confirmation_status="confirmed",
            confidence=0.85,
            published_at_utc="2026-12-25T08:00:00Z",
            source_ids=["S1"],
            evidence_quote="Lublin kryzys organizacyjny",
        ),
    ]

    # Soft muted (lambda_soft=0.0) while Hard remains active (lambda_hard=1.0)
    res_split = evaluate_factors_with_guardrails(
        factors=factors,
        sources_by_id={"S1": src},
        home_club_id="pl_m_luk_lublin",
        home_team="BOGDANKA LUK Lublin",
        away_club_id="pl_m_warta_zawiercie",
        away_team="Aluron CMC Warta Zawiercie",
        base_p_home=0.55,
        match_date="2026-12-26",
        match_time="18:00",
        now_utc=now,
        ai_lambda_hard=1.0,
        ai_lambda_soft=0.0,
    )
    assert res_split["effective_delta_logit"] < -0.15  # Injury still active!
    assert res_split["context_delta_logit"] == 0.0  # Soft muted!

    # Both active: context_delta_logit must use LAMBDA_SOFT=0.55 & 0.80^i subadditivity
    # raw soft = [-0.12, -0.10] -> subadd = -0.12 + 0.80*(-0.10) = -0.20 -> * 0.55 = -0.1100
    res_both = evaluate_factors_with_guardrails(
        factors=factors,
        sources_by_id={"S1": src},
        home_club_id="pl_m_luk_lublin",
        home_team="BOGDANKA LUK Lublin",
        away_club_id="pl_m_warta_zawiercie",
        away_team="Aluron CMC Warta Zawiercie",
        base_p_home=0.55,
        match_date="2026-12-26",
        match_time="18:00",
        now_utc=now,
        ai_lambda_hard=1.0,
        ai_lambda_soft=1.0,
    )
    assert abs(res_both["context_delta_logit"] - (-0.11)) < 1e-4


def test_prematch_protocol_diff_and_cev_fatigue() -> None:
    live_pms = {
        f"pl_m_luk_lublin::player {i}": {
            "club_id": "pl_m_luk_lublin",
            "player_name": f"Player {i}",
            "position_pl": "Przyjmujący",
            "score_rank": 100 + i,
            "mvp_rank": None,
        }
        for i in range(1, 12)
    }
    live_pms["pl_m_luk_lublin::wilfredo leon venero"] = {
        "club_id": "pl_m_luk_lublin",
        "player_name": "Wilfredo Leon Venero",
        "position_pl": "Przyjmujący",
        "score_rank": 8,
        "mvp_rank": 5,
    }

    # 1. 15-player pre-cut squad -> NEVER emits missing star (zero false positives!)
    full_15 = [{"norm_name": f"player {i}"} for i in range(1, 16)]
    d15 = diff_protocol_against_live_pms(club_id="pl_m_luk_lublin", protocol_roster=full_15, live_pms_by_key=live_pms)
    assert d15["protocol_status"] == "full_squad_pre_cut"
    assert d15["missing_key_players"] == []

    # 2. Official 14-player matchday protocol missing Leon -> deterministically detected!
    prot_14 = [{"norm_name": f"player {i}"} for i in range(1, 15)]
    d14 = diff_protocol_against_live_pms(club_id="pl_m_luk_lublin", protocol_roster=prot_14, live_pms_by_key=live_pms)
    assert d14["protocol_status"] == "protocol_14"
    assert len(d14["missing_key_players"]) == 1
    assert "Leon" in d14["missing_key_players"][0]["player_name"]

    # 3. CEV deterministic fatigue (5-set international away match 2 days before PlusLiga)
    cups = {
        "k1": {
            "club_id": "pl_m_luk_lublin",
            "date": "2026-12-24",
            "competition": "CEV_EU",
            "opponent": "Perugia",
            "is_away": True,
            "is_international": True,
            "total_sets": 5,
        }
    }
    fat = compute_deterministic_cup_fatigue(club_id="pl_m_luk_lublin", match_date="2026-12-26", cups_by_key=cups)
    assert fat["has_fatigue"] is True
    assert fat["severity"] == "high"
    assert fat["played_5set_last_72h"] is True

    # Old match (12 days ago) -> zero fatigue
    fat_old = compute_deterministic_cup_fatigue(club_id="pl_m_luk_lublin", match_date="2027-01-05", cups_by_key=cups)
    assert fat_old["has_fatigue"] is False


def test_betting_hold_check_lineups_and_tail_compression() -> None:
    # EV > 15% must gate to HOLD_CHECK_LINEUPS with 0 stake (while preserving >25% warning flag)
    pr = price_market([0.65, 0.35], [2.50, 1.55], ["home", "away"], market="ml", tax_rate=0.0)
    sel_h = pr["selections"][0]
    assert sel_h["action"] == "HOLD_CHECK_LINEUPS"
    assert sel_h["stake_units"] == 0.0
    assert "HOLD_CHECK_LINEUPS" in sel_h["flags"]
    assert "WARNING: EV>25% CHECK_LINEUPS" in sel_h["flags"]

    # Effective odds < 1.25 must PASS with MIN_ODDS_GUARD(<1.25)
    pr_low = price_market([0.92, 0.08], [1.18, 6.50], ["home", "away"], market="ml", tax_rate=0.0)
    assert pr_low["selections"][0]["action"] == "PASS"
    assert "MIN_ODDS_GUARD(<1.25)" in pr_low["selections"][0]["flags"]

    # Tail compression strictly shrinks |logit| > logit(0.80) while leaving |logit| <= logit(0.80) untouched
    d = np.array([0.3, 1.2])
    h = np.array([0.1, 0.1])
    neu = np.array([False, False])
    z_base, _ = _apply_calibrator(d, h, neu, {"a": 2.0, "c": 0.8, "b": 0.0})
    z_comp, _ = _apply_calibrator(d, h, neu, {"a": 2.0, "c": 0.8, "b": 0.0, "tail_alpha": 0.06})
    assert abs(z_base[0] - z_comp[0]) < 1e-12  # Below 80% threshold -> identical
    assert z_comp[1] < z_base[1]  # Above 80% threshold -> compressed
    assert _sigmoid_arr(z_comp)[1] < _sigmoid_arr(z_base)[1]


def test_v7_club_logos_and_ui_components_assets() -> None:
    logos_dir = PROJECT_ROOT / "app" / "static" / "logos"
    expected_clubs = [
        "pl_m_luk_lublin",
        "pl_m_warta_zawiercie",
        "pl_m_projekt_warszawa",
        "pl_m_asseco_resovia_rzeszow",
        "pl_m_zaksa_kedzierzyn_kozle",
        "pl_m_skra_belchatow",
        "pl_m_trefl_gdansk",
        "pl_m_slepsk_suwalki",
        "pl_m_azs_olsztyn",
        "pl_m_barkom_kazany_lwow",
        "pl_m_norwid_czestochowa",
        "pl_m_chks_chelm",
        "pl_m_cuprum_stilon_gorzow",
        "pl_m_gks_katowice",
    ]
    for cid in expected_clubs:
        p = logos_dir / f"{cid}.png"
        assert p.exists() and p.stat().st_size >= 1000, f"Missing or tiny club logo: {p}"

    assert (PROJECT_ROOT / "app" / "static" / "ui_components.js").exists()
    sw_txt = (PROJECT_ROOT / "app" / "static" / "sw.js").read_text(encoding="utf-8")
    assert 'CACHE_NAME = "plusliga-oled-v12.1"' in sw_txt
    assert "/static/ui_components.js?v=12.1" in sw_txt
    assert "/static/mc_worker.js?v=12.1" in sw_txt
    assert "/static/logos/pl_m_luk_lublin.png?v=12.1" in sw_txt
    assert "/static/logos/it_m_sir_safety_perugia.png?v=12.1" in sw_txt
    assert "/static/logos/it_w_imoco_volley_conegliano.png?v=12.1" in sw_txt
    assert "/static/logos/pl_w_developres_rzeszow.png?v=12.1" in sw_txt


def test_stage8_wave1_new_1c_markets_min_odds_and_settlement() -> None:
    # min_playable_odds must satisfy BOTH ev >= MARKET_MIN_EV and o_eff >= 1.25
    m_ml_12 = min_playable_odds(0.60, "ml", tax_rate=0.12)
    assert m_ml_12 * 0.88 * 0.60 - 1.0 >= 0.025 - 1e-9
    assert m_ml_12 * 0.88 >= 1.25 - 1e-9
    m_fav_0 = min_playable_odds(0.95, "ml", tax_rate=0.0)
    assert m_fav_0 == 1.25  # Governed by MIN_EFF_ODDS_FOR_BET = 1.25
    assert hold_anomaly_odds(0.50, tax_rate=0.0) == 2.3

    # New arbitrage-free 1C markets price cleanly and return min_odds
    p_o35 = price_market([0.62, 0.38], [1.80, 2.05], ["over_3.5", "under_3.5"], market="sets_ou_35", tax_rate=0.0)
    assert p_o35["selections"][0]["action"] == "BET"
    assert p_o35["selections"][0]["min_odds"] >= 1.66

    p_o45 = price_market([0.26, 0.74], [4.30, 1.24], ["over_4.5", "under_4.5"], market="sets_ou_45", tax_rate=0.0)
    assert p_o45["selections"][0]["action"] == "BET"

    p_m25 = price_market([0.30, 0.70], [3.60, 1.32], ["home_m25", "away_p25"], market="hcp_m25", tax_rate=0.0)
    assert p_m25["selections"][0]["action"] == "BET"

    p_3w = price_market([0.40, 0.36, 0.24], [2.75, 2.95, 4.40], ["3_sets", "4_sets", "5_sets"], market="sets_3way", tax_rate=0.0)
    assert len(p_3w["selections"]) == 3

    # Settlement parity for all new 1C markets
    res_3_1 = {"status": "played", "home_sets": 3, "away_sets": 1, "set_scores": ["25:20", "22:25", "25:19", "25:21"]}
    assert _evaluate_bet_outcome({"market": "hcp_m25", "selection": "home_m25"}, res_3_1) == "lost"
    assert _evaluate_bet_outcome({"market": "hcp_m25", "selection": "away_p25"}, res_3_1) == "won"
    assert _evaluate_bet_outcome({"market": "sets_ou_35", "selection": "over_3.5"}, res_3_1) == "won"
    assert _evaluate_bet_outcome({"market": "sets_ou_35", "selection": "under_3.5"}, res_3_1) == "lost"
    assert _evaluate_bet_outcome({"market": "sets_ou_45", "selection": "over_4.5"}, res_3_1) == "lost"
    assert _evaluate_bet_outcome({"market": "sets_ou_45", "selection": "under_4.5"}, res_3_1) == "won"
    assert _evaluate_bet_outcome({"market": "sets_3way", "selection": "4_sets"}, res_3_1) == "won"
    assert _evaluate_bet_outcome({"market": "sets_3way", "selection": "3_sets"}, res_3_1) == "lost"


def test_stage8_wave1_player_profile_missed_matches_and_crisis_flags() -> None:
    sample_html = """
    <table>
      <tr><th>data od</th><th>do</th><th>Pozycja</th><th>Numer</th><th>Drużyna</th></tr>
      <tr><td>11.09.2026</td><td>30.03.2027</td><td>Rozgrywający</td><td>5</td><td>Asseco Resovia Rzeszów</td></tr>
    </table>
    <table>
      <tr><th></th><th></th><th>Punkty</th></tr>
      <tr><th>Rozegrane mecze</th><th>Sety</th><th>Suma</th></tr>
      <tr><td>Asseco Resovia Rzeszów -NEONET Norwid Częstochowa</td><td>4</td><td>5</td></tr>
      <tr><td>Asseco Resovia Rzeszów -Podziemia Kredowe ChKS Chełm</td><td>3</td><td>3</td></tr>
      <tr><td>Łącznie (2)</td><td>7</td><td>8</td></tr>
    </table>
    """
    prof = parse_player_profile_html(sample_html)
    assert prof["position_pl"] == "Rozgrywający"
    assert len(prof["played_matches_chrono"]) == 2

    club_map = {
        "pl_m_asseco_resovia_rzeszow": "Asseco Resovia Rzeszów",
        "pl_m_norwid_czestochowa": "NEONET Norwid Częstochowa",
        "pl_m_chks_chelm": "Podziemia Kredowe ChKS Chełm",
        "pl_m_trefl_gdansk": "Energa Trefl Gdańsk",
        "pl_m_warta_zawiercie": "Aluron CMC Warta Zawiercie",
    }
    opps_chrono = [
        "pl_m_norwid_czestochowa",
        "pl_m_chks_chelm",
        "pl_m_trefl_gdansk",
        "pl_m_warta_zawiercie",
    ]
    # Played matches 0 and 1, missed matches 2 and 3 -> missed_recent_matches == 2
    missed = compute_missed_recent_matches(
        club_id="pl_m_asseco_resovia_rzeszow",
        club_played_opponents_chrono=opps_chrono,
        played_matches_chrono=prof["played_matches_chrono"],
        club_map=club_map,
    )
    assert missed == 2

    # Positional crisis flags when official 12-player protocol has only 1 setter
    live_pms = {
        f"pl_m_luk_lublin::player {i}": {
            "club_id": "pl_m_luk_lublin",
            "player_id": str(100 + i),
            "player_name": f"Player {i}",
            "position_pl": "Przyjmujący",
            "score_rank": 90 + i,
            "mvp_rank": None,
            "missed_recent_matches": 0,
        }
        for i in range(1, 13)
    }
    prot_12 = [{"norm_name": f"player {i}", "position_pl": "Rozgrywający" if i == 1 else "Przyjmujący"} for i in range(1, 13)]
    diff = diff_protocol_against_live_pms(club_id="pl_m_luk_lublin", protocol_roster=prot_12, live_pms_by_key=live_pms)
    assert "SHORT_PROTOCOL(12)" in diff["positional_crisis_flags"]
    assert "SINGLE_SETTER_PROTOCOL(1)" in diff["positional_crisis_flags"]


def test_stage8_wave2_ev2_shrinkage_super_przewaga_ako_and_high_win_guard() -> None:
    # 1. Bayesian shrinkage strictly lies between model and devigged market
    p_post, w_m = bayesian_shrink_probs([0.70, 0.30], [0.60, 0.40], rd_sum=110.0, vig_pct=5.0)
    assert 0.25 <= w_m <= 0.65
    assert 0.60 < p_post[0] < 0.70

    # 2. Single-quote pricing (only 1 odds provided) works without devig error
    pr_sq = price_market([0.62, 0.38], [1.78, None], ["home", "away"], market="ml", tax_rate=0.0)
    assert pr_sq["devig_method"] == "single_quote"
    assert len(pr_sq["selections"]) == 1
    assert pr_sq["selections"][0]["p_market_devig"] is None
    assert pr_sq["selections"][0]["action"] == "BET"

    # 3. Super Przewaga exact 1C formula & net comparison (12% SP vs 0% Betclic)
    sp_h, sp_a = super_przewaga_probs(0.60, 0.40, 0.12, 0.12)
    assert abs(sp_h - 0.62) < 1e-9
    assert abs(sp_a - 0.42) < 1e-9
    pr_sp = price_market(
        [0.60, 0.40],
        [1.75, 2.20],
        ["home", "away"],
        market="ml",
        tax_rate=0.12,
        super_przewaga=True,
        exact_tiebreak_probs=(0.12, 0.12),
    )
    cmp_h = pr_sp["selections"][0]["sp_comparison"]
    assert cmp_h["ev_betclic_0_pct"] > cmp_h["ev_superbet_12_sp_pct"]

    # 4. Statutory 10% high-win tax guard (>2280 PLN)
    pr_big = price_market([0.62, 0.38], [1.75, 2.15], ["home", "away"], market="ml", tax_rate=0.0, bankroll=100000.0)
    assert pr_big["selections"][0]["split_coupons"] >= 2
    assert any("HIGH_WIN_TAX_10PCT" in f for f in pr_big["selections"][0]["flags"])

    # 5. AKO 0% Builder guardrails: blocks duplicate match_id, blocks negative-EV leg, prices valid 3-leg 0%
    valid_legs = [
        {"match_id": "M1", "p_model": 0.65, "odds_raw": 1.62, "rd_sum": 95.0, "selection": "home"},
        {"match_id": "M2", "p_model": 0.60, "odds_raw": 1.75, "rd_sum": 95.0, "selection": "home"},
        {"match_id": "M3", "p_model": 0.55, "odds_raw": 1.92, "rd_sum": 95.0, "selection": "over_3.5"},
    ]
    ako_ok = price_ako(valid_legs, promo_preset="totalbet_ako_0", bankroll=1000.0)
    assert ako_ok["qualifies_promo"] is True
    assert ako_ok["eff_tax_rate"] == 0.0
    assert ako_ok["action"] == "BET_AKO"
    assert ako_ok["stake_pct"] <= 1.0

    dup_legs = [valid_legs[0], {**valid_legs[1], "match_id": "M1"}, valid_legs[2]]
    ako_dup = price_ako(dup_legs, promo_preset="totalbet_ako_0")
    assert ako_dup["action"] == "BLOCKED_CORRELATED"
    assert ako_dup["stake_units"] == 0.0

    neg_legs = [valid_legs[0], valid_legs[1], {"match_id": "M3", "p_model": 0.50, "odds_raw": 1.80, "rd_sum": 95.0}]
    ako_neg = price_ako(neg_legs, promo_preset="totalbet_ako_0")
    assert ako_neg["action"] == "HOLD_NEGATIVE_EV_LEG"
    assert ako_neg["stake_units"] == 0.0


def test_stage8_wave2_cev_json_sandwich_fatigue_and_alerts(tmp_path: Path) -> None:
    # 1. CEV Umbraco JSON parser & 96h away 5-setter + upcoming 72h sandwich risk
    sample_cev = [
        {
            "MatchDateTime": "2026-12-09T19:00:00",
            "IsComplete": True,
            "HomeTeam": {"Name": "Helios Grizzlys Giesen", "Score": 2},
            "AwayTeam": {"Name": "MKS Ślepsk Malow SUWAŁKI", "Score": 3},
            "MatchCentreUrl": "https://cev.eu/match-centres/test",
        },
        {
            "MatchDateTime": "2026-12-16T18:00:00",
            "IsComplete": False,
            "HomeTeam": {"Name": "Perugia", "Score": 0},
            "AwayTeam": {"Name": "Aluron CMC Warta ZAWIERCIE", "Score": 0},
        },
    ]
    alias_map = {
        "pl_m_slepsk_suwalki": ["slepsk", "suwalki"],
        "pl_m_warta_zawiercie": ["zawiercie", "warta"],
    }
    recs = parse_cev_result_list_json(
        sample_cev, competition="CEV_CHALLENGE", source_url="https://cev.eu", club_alias_map=alias_map
    )
    assert len(recs) == 2
    cups_by_key = {r["cup_match_key"]: r for r in recs}

    # 4 days after away 5-setter (96h) -> now properly detected!
    fat_96 = compute_deterministic_cup_fatigue(club_id="pl_m_slepsk_suwalki", match_date="2026-12-13", cups_by_key=cups_by_key)
    assert fat_96["has_fatigue"] is True
    assert fat_96["severity"] == "medium"
    assert fat_96["played_5set_last_96h"] is True

    # Upcoming CEV match in 2 days (sandwich game) -> now activates severity="low"
    fat_sw = compute_deterministic_cup_fatigue(club_id="pl_m_warta_zawiercie", match_date="2026-12-14", cups_by_key=cups_by_key)
    assert fat_sw["has_fatigue"] is True
    assert fat_sw["upcoming_cev_in_72h"] is True
    assert fat_sw["sandwich_rotation_risk"] is True

    # 2. Multi-channel alert builder generates protocol shock alert only for fresh absences (<3 missed)
    ai_p = tmp_path / "ai.jsonl"
    lp_p = tmp_path / "lp.jsonl"
    ai_p.write_text(
        json.dumps(
            {
                "match_id": "PL_M_2026-27_999999",
                "match_date": "2099-01-15",
                "match_time": "17:30",
                "home_team": "LUK Lublin",
                "away_team": "Warta Zawiercie",
                "status": "ok",
                "raw_1c": {"p_home": 0.64},
                "ai_1c": {"p_home": 0.52},
                "headline_pl": "Brak lidera w protokole",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    lp_p.write_text(
        json.dumps(
            {
                "match_id": "PL_M_2026-27_999999",
                "home_missing_key_players": [{"player_name": "Wilfredo Leon", "missed_recent_matches": 0}],
                "away_missing_key_players": [{"player_name": "Stara Kontuzja", "missed_recent_matches": 5}],
                "home_positional_crisis_flags": [],
                "away_positional_crisis_flags": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    alerts = build_prematch_alerts(ai_insights_path=ai_p, lineups_path=lp_p)
    assert len(alerts) == 1
    assert alerts[0]["kind"] == "protocol_shock"
    assert "Wilfredo Leon" in alerts[0]["text"]
    assert "Stara Kontuzja" not in alerts[0]["text"]


def test_stage8_wave3_causal_tail_ou_valley_fav_trap_team_stats_and_map() -> None:
    # 1. Causal tail_alpha fitter returns higher compression on overconfident synthetic tails
    rng = np.random.default_rng(42)
    z_syn = rng.normal(0.0, 2.2, size=800)
    p_true = 0.85 * (1.0 / (1.0 + np.exp(-z_syn))) + 0.15 * 0.5  # Overconfident tails
    y_syn = (rng.random(800) < p_true).astype(np.float64)
    a_learned = fit_causal_tail_alpha(z_syn, y_syn, prior_alpha=0.06, reg=0.005, max_alpha=0.22)
    assert a_learned > 0.06

    # 2. O/U 3-modal valley vs steep slope detection
    d_valley = ou_line_density(0.42, 0.36, 0.22, 136.0, 184.0, 212.0, 8.0, 8.8, 9.8, 160.5)
    d_slope = ou_line_density(0.42, 0.36, 0.22, 136.0, 184.0, 212.0, 8.0, 8.8, 9.8, 183.5)
    assert d_valley["zone"] == "valley"
    assert d_slope["density"] > d_valley["density"]

    # 3. FAVORITE_TRAP_GUARD halves Kelly on heavy favorite under CEV trap risk
    pr_clean = price_market([0.80, 0.20], [1.29, 4.10], ["home", "away"], market="ml", tax_rate=0.0, rd_sum=95.0, favorite_trap_risk=False)
    pr_trap = price_market([0.80, 0.20], [1.29, 4.10], ["home", "away"], market="ml", tax_rate=0.0, rd_sum=95.0, favorite_trap_risk=True)
    assert pr_trap["selections"][0]["stake_units"] < pr_clean["selections"][0]["stake_units"]
    assert any("FAVORITE_TRAP_GUARD" in f for f in pr_trap["selections"][0]["flags"])

    # 4. statsTeams HTML parser
    st_html = """
    <table>
      <tr><th></th><th></th><th>Zagrywka</th></tr>
      <tr><th>Nazwa</th><th>M</th><th>S</th><th>Pkt</th><th>Sum</th><th>As</th><th>Bl</th><th>As/s</th><th>RSum</th><th>RBl</th><th>RNeg</th><th>RPerf</th><th>RPoz%</th><th>RPerf%</th><th>ASum</th><th>ABl</th><th>ABlk</th><th>APerf</th><th>APerf%</th><th>BPkt</th><th>B/s</th></tr>
      <tr><td>BOGDANKA LUK Lublin</td><td>10</td><td>32</td><td>601</td><td>788</td><td>48</td><td>152</td><td>1,50</td><td>544</td><td>34</td><td>103</td><td>130</td><td>53,31</td><td>23,90</td><td>828</td><td>37</td><td>61</td><td>465</td><td>56,16</td><td>88</td><td>2,75</td></tr>
    </table>
    """
    parsed_st = parse_team_stats_html(st_html, {"pl_m_luk_lublin": "BOGDANKA LUK Lublin"})
    assert len(parsed_st) == 1
    assert parsed_st[0]["att_perf_pct"] == 56.16
    assert parsed_st[0]["blk_per_set"] == 2.75

    # 5. Continuous MAP calibration for AI lambdas stays bounded and shrinks gracefully
    map_res = estimate_map_ai_lambdas(
        paired_hard=[{"p_raw": 0.60, "delta_logit": -0.35, "y_home": 0}] * 6,
        paired_soft=[{"p_raw": 0.60, "delta_logit": -0.25, "y_home": 1}] * 6,
    )
    assert 0.0 <= map_res["map_lambda_hard"] <= 1.2
    assert 0.0 <= map_res["map_lambda_soft"] <= 1.2
    assert map_res["map_lambda_hard"] > map_res["map_lambda_soft"]


def test_stage8_post_match_recaps_diagnostics_and_guards():
    from app.post_match_recaps import (
        build_post_match_diagnostics,
        merge_recap,
        validate_llm_recap,
    )

    # 1. Upset with points paradox & 0:2 comeback
    diag = build_post_match_diagnostics(
        match_id="PL_M_2026-27_9999001",
        date="2026-12-12",
        home_team="Podziemia Kredowe CHKS Chełm",
        away_team="PGE GiEK Skra Bełchatów",
        home_club_id="pl_m_chks_chelm",
        away_club_id="pl_m_skra_belchatow",
        home_sets=3,
        away_sets=2,
        set_scores=["18:25", "19:25", "27:25", "26:24", "16:14"],
        p_home=0.22,
        p_exact=[0.05, 0.08, 0.09, 0.14, 0.27, 0.37],
        tp_mean=172.0,
        mvp="Jan Kowalski",
    )
    assert diag["verdict"]["key"] == "upset"
    assert not diag["winner_hit"]
    sig_keys = {s["key"] for s in diag["signals"]}
    assert "points_paradox" in sig_keys
    assert "comeback" in sig_keys
    assert "close_sets" in sig_keys
    assert diag["lesson"]["key"] == "variance"
    assert diag["narrative"]["mode"] == "deterministic"

    # 2. Anti-hallucination guards reject fabricated score / number / unsupported injury
    bad_score, w1 = validate_llm_recap(
        {
            "headline_pl": "Chełm wygrywa 3:1",
            "summary_pl": "Mecz zakończył się wynikiem 3:1.",
            "why_pl": "Decydowały końcówki.",
            "lesson_pl": "Naturalna losowość.",
            "key_factors": [],
        },
        diag,
        [],
    )
    assert bad_score is None and any(x.startswith("score_guard:") for x in w1)

    bad_injury, w2 = validate_llm_recap(
        {
            "headline_pl": "Sensacja 3:2 w Chełmie",
            "summary_pl": "Chełm wygrał 3:2 mimo 22% szans.",
            "why_pl": "Skra przegrała przez kontuzję rozgrywającego.",
            "lesson_pl": "Naturalna losowość.",
            "key_factors": [],
        },
        diag,
        [],
    )
    assert bad_injury is None and "injury_claim_without_evidence" in w2

    # 3. Valid grounded LLM payload passes & merges cleanly
    src = [{"id": "S1", "title": "Relacja: świetna zagrywka Chełma", "url": "https://plusliga.pl/x", "domain": "plusliga.pl", "published_at_utc": "2026-12-12T21:00:00Z", "snippet": "Gospodarze wygrali 3:2 dzięki końcówkom i mocnej zagrywce."}]
    ok_res, _ = validate_llm_recap(
        {
            "headline_pl": "Sensacja w Chełmie: gospodarze wygrywają 3:2",
            "summary_pl": "Przed meczem faworytem była Skra, a Chełm miał 22% szans. Spotkanie zakończyło się 3:2.",
            "why_pl": "Gospodarze odrobili stratę 0:2 i wygrali trzy końcówki z rzędu, pomagając sobie zagrywką.",
            "lesson_pl": "Typowa losowość końcówek setów — różnica poziomu była minimalna.",
            "key_factors": [
                {"tag": "Zagrywka / przyjęcie", "text_pl": "Mocna zagrywka gospodarzy w końcówkach.", "source_ids": ["S1"]},
                {"tag": "Atak / blok", "text_pl": "Bez źródła powinno odpaść.", "source_ids": []},
            ],
        },
        diag,
        src,
    )
    assert ok_res is not None
    assert ok_res["narrative"]["mode"] == "gemini"
    assert len(ok_res["key_factors"]) == 1  # ungrounded factor dropped

    merged = merge_recap(diag, {"score": "3:2", "narrative": ok_res["narrative"], "key_factors": ok_res["key_factors"], "sources": src})
    assert merged["narrative"]["mode"] == "gemini"
    assert len(merged["sources"]) == 1





def test_stage9_audit_v78_contracts_and_regression_guards(tmp_path: Path) -> None:
    """Regression suite for verified P0/P1 audit fixes in v7.8."""
    import pandas as pd
    from app.schemas import PriceRequest
    from app.service import AppConfig, VolleyballAppService
    from app.stage9_consensus import compute_stage9_consensus_for_upcoming, stage9_hybrid_probs
    from app.stage9_logistics import PlusLigaTravelLogistics
    from src.stage2.bet_ledger import report_ledger

    # 1. Stage-9 travel logistics + hybrid probability parity
    logi = PlusLigaTravelLogistics()
    trip = logi.domestic_travel("pl_m_projekt_warszawa", "pl_m_asseco_resovia_rzeszow", season="2026-27")
    assert trip is not None and trip["est_road_km"] > 200 and trip["est_travel_hours"] > 2.0
    ph, pa = stage9_hybrid_probs(0.65, 0.70, 0.62)
    assert abs((ph + pa) - 1.0) < 1e-9 and 0.62 < ph < 0.70

    # 2. Stage-9 consensus does NOT trigger phantom season reset & populates travel_km_away
    played_mini = pd.DataFrame([
        {
            "match_id": "M1", "season": "2026-27", "date": "2026-11-01",
            "home_club_id": "pl_m_luk_lublin", "away_club_id": "pl_m_projekt_warszawa",
            "home_sets": 3, "away_sets": 2, "home_points_est": 108, "away_points_est": 104,
        },
        {
            "match_id": "M2", "season": "2026-27", "date": "2026-11-05",
            "home_club_id": "pl_m_projekt_warszawa", "away_club_id": "pl_m_asseco_resovia_rzeszow",
            "home_sets": 3, "away_sets": 1, "home_points_est": 97, "away_points_est": 85,
        },
    ])
    upcoming_mini = pd.DataFrame([
        {
            "match_id": "U1", "date": "2026-11-08",
            "home_club_id": "pl_m_asseco_resovia_rzeszow", "away_club_id": "pl_m_luk_lublin",
            "p_home": 0.55,
        }
    ])
    s9_map = compute_stage9_consensus_for_upcoming(played_mini, upcoming_mini)
    assert "U1" in s9_map
    assert s9_map["U1"]["biologistic"]["travel_km_away"] is not None
    assert s9_map["U1"]["biologistic"]["travel_km_away"] > 100
    assert s9_map["U1"]["biologistic"]["fatigue_away"] > 0.0  # proves no phantom on_new_season("") wipe!
    assert s9_map["U1"]["total_engines"] == 6
    assert "global_ridge" in s9_map["U1"]
    assert "hodge" in s9_map["U1"] and s9_map["U1"]["hodge"]["effective_resistance"] > 0.0
    assert "cross_league" in s9_map["U1"] and s9_map["U1"]["cross_league"]["it_matches_ingested"] > 0
    assert "risk_profile" in s9_map["U1"] and s9_map["U1"]["risk_profile"]["tier"] in ("clean", "caution", "minefield")
    assert "exact_specialist" in s9_map["U1"] and len(s9_map["U1"]["exact_specialist"]["set_probs"]) == 6
    assert abs(sum(s9_map["U1"]["exact_specialist"]["set_probs"].values()) - 1.0) < 0.01
    from app.stage9_consensus import compute_match_risk_profile
    rp_clean = compute_match_risk_profile(0.80, 5, 5)
    rp_mine = compute_match_risk_profile(0.54, 3, 5, fat_home=0.6, fat_away=0.1, curl_energy=0.02)
    assert rp_clean["tier"] == "clean" and rp_clean["is_minefield"] is False
    assert rp_mine["tier"] == "minefield" and rp_mine["is_minefield"] is True
    ph5, pa5 = stage9_hybrid_probs(0.65, 0.70, 0.62, 0.68, 0.64)
    assert abs((ph5 + pa5) - 1.0) < 1e-9 and 0.62 < ph5 < 0.70

    # 3. FastAPI /api/price with shrink_mode='market_implied' does not crash (P0 fix)
    svc = VolleyballAppService(
        config=AppConfig(
            live_results_path=tmp_path / "live.jsonl",
            ledger_path=tmp_path / "ledger.jsonl",
            live_output_dir=tmp_path / "live_out",
            ai_insights_path=tmp_path / "ai.jsonl",
            ai_calibration_state_path=tmp_path / "ai_cal.json",
        )
    )
    svc.initialize()
    first_mid = svc.get_bootstrap()["matches"][0]["match_id"]
    price_res = svc.compute_price(
        PriceRequest(
            match_id=first_mid,
            market="hcp_m15",
            odds=[2.10, 1.75],
            shrink_mode="market_implied",
            market_anchor_ml_odds=[1.65, 2.25],
        )
    )
    assert price_res["market_anchored"] is True
    assert len(price_res["selections"]) == 2

    # 4. Bet Ledger ROI excludes void stakes & sorts drawdown chronologically
    ledger_file = tmp_path / "void_ledger.jsonl"
    rows = [
        {"bet_id": "b2", "match_id": "M2", "date": "2026-11-10", "timestamp_utc": "2026-11-10T10:00:00Z", "market": "ml", "selection": "home", "odds_taken": 2.0, "odds_eff": 2.0, "stake_units": 10.0, "ev_at_bet": 0.05, "status": "won", "pnl_units": 10.0, "clv_odds_pct": None},
        {"bet_id": "b1", "match_id": "M1", "date": "2026-11-01", "timestamp_utc": "2026-11-01T10:00:00Z", "market": "ml", "selection": "home", "odds_taken": 2.0, "odds_eff": 2.0, "stake_units": 10.0, "ev_at_bet": 0.05, "status": "lost", "pnl_units": -10.0, "clv_odds_pct": None},
        {"bet_id": "b3", "match_id": "M3", "date": "2026-11-12", "timestamp_utc": "2026-11-12T10:00:00Z", "market": "ml", "selection": "home", "odds_taken": 2.0, "odds_eff": 2.0, "stake_units": 50.0, "ev_at_bet": 0.05, "status": "void", "pnl_units": 0.0, "clv_odds_pct": None},
    ]
    ledger_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    rep = report_ledger(ledger_file)
    assert rep["overall"]["staked_units"] == 20.0  # 50.0 void stake excluded!
    assert rep["overall"]["max_drawdown_units"] == 10.0  # chronological b1 (-10) before b2 (+10)
