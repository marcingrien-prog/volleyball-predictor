"""
Stage 4 Automated Backend, 1C Coherence, Tax 12%, Shock, Live Ops, CLV & PIN Security Tests.

All tests run strictly against temporary `tmp_path` directories — NEVER touching
production `data_live/`, `outputs/stage3/live/`, `data_clean/`, or `outputs/stage2/`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.main import create_app
from app.persistence import LivePersistenceSync
from app.service import AppConfig


def _make_client(tmp_path: Path, app_pin: str | None = None) -> TestClient:
    cfg = AppConfig(
        stage3_dir=PROJECT_ROOT / "outputs" / "stage3",
        live_output_dir=tmp_path / "live_out",
        live_results_path=tmp_path / "data_live" / "live_results_pl_m_2026_27.jsonl",
        ledger_path=tmp_path / "data_live" / "bets_ledger_pl_m_2026_27.jsonl",
        app_pin=app_pin,
        persistence=LivePersistenceSync(storage_backend="local", enable_backups=True),
    )
    app = create_app(config=cfg)
    return TestClient(app)


def test_pwa_static_assets_and_manifest(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        assert client.get("/").status_code == 200
        m = client.get("/manifest.webmanifest")
        assert m.status_code == 200
        assert "application/manifest+json" in m.headers["content-type"]
        assert m.json()["display"] == "standalone"

        sw = client.get("/sw.js")
        assert sw.status_code == 200
        assert "javascript" in sw.headers["content-type"]

        for asset in ("/static/styles.css", "/static/app.js", "/static/icon.svg", "/static/icon-192.png", "/static/icon-512.png"):
            r = client.get(asset)
            assert r.status_code == 200, f"Missing asset {asset}"


def test_bootstrap_and_match_detail_contracts(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        h = client.get("/api/health").json()
        assert h["status"] == "ok"
        assert h["upcoming_count"] == 110
        assert h["last_audit"]["coherence_passed"] is True
        assert h["last_audit"]["max_ml_err"] == 0.0

        boot = client.get("/api/bootstrap").json()
        assert len(boot["matches"]) == 110
        assert len(boot["ratings"]) == 14
        assert boot["betting_defaults"]["default_tax_rate"] == 0.12

        # Hero match: BOGDANKA LUK Lublin vs Aluron CMC Warta Zawiercie
        det = client.get("/api/match/PL_M_2026-27_1104898").json()
        assert det["is_hit"] is True
        assert abs(det["p_home"] + det["p_away"] - 1.0) < 1e-3
        assert abs(sum(x["prob"] for x in det["exact_scores"]) - 1.0) < 1e-3
        assert len(det["home_profile"]["last5"]) == 5
        assert len(det["away_profile"]["last5"]) == 5
        assert det["h2h"]["total"] >= 10


def test_player_autocomplete_and_shock_coherence(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        res_p = client.get("/api/players", params={"q": "leon"}).json()
        names = [p["player_name"] for p in res_p["players"]]
        assert any("leon" in n for n in names)

        base = client.get("/api/match/PL_M_2026-27_1104898").json()
        shock = client.post(
            "/api/shock",
            json={
                "match_id": "PL_M_2026-27_1104898",
                "home_absent": ["player:Wilfredo Leon"],
                "away_absent": [],
                "ou_line": 180.5,
            },
        ).json()
        assert shock["has_shock"] is True
        assert shock["p_home"] < base["p_home"]
        assert abs(shock["p_home"] + shock["p_away"] - 1.0) < 1e-3
        assert abs(sum(x["prob"] for x in shock["exact_scores"]) - 1.0) < 1e-3

        # Double-counting guard: top1 + opposite must emit warning
        guard = client.post(
            "/api/shock",
            json={
                "match_id": "PL_M_2026-27_1104898",
                "home_absent": ["top1", "opposite"],
                "allow_top1_opposite_stack": False,
            },
        ).json()
        assert any("Double-counting guard" in w for w in guard["warnings"])


def test_dynamic_ou_monotonicity_and_tax12_pricing(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        p175 = client.post("/api/ou", json={"match_id": "PL_M_2026-27_1104898", "line": 175.5}).json()["p_over"]
        p180 = client.post("/api/ou", json={"match_id": "PL_M_2026-27_1104898", "line": 180.5}).json()["p_over"]
        p185 = client.post("/api/ou", json={"match_id": "PL_M_2026-27_1104898", "line": 185.5}).json()["p_over"]
        assert p175 > p180 > p185

        # Default Polish tax 12%
        pr12 = client.post(
            "/api/price",
            json={
                "match_id": "PL_M_2026-27_1104898",
                "market": "ml",
                "odds": [2.00, 1.85],
            },
        ).json()
        assert pr12["tax_rate"] == 0.12
        assert abs(pr12["selections"][0]["odds_eff"] - 1.76) < 1e-4

        # Zero-tax international book + EV > 25% anomaly warning
        pr0 = client.post(
            "/api/price",
            json={
                "match_id": "PL_M_2026-27_1104898",
                "market": "ml",
                "odds": [2.80, 1.50],
                "tax_rate": 0.0,
            },
        ).json()
        assert pr0["tax_rate"] == 0.0
        assert any("EV>25%" in f for f in pr0["selections"][0]["flags"])


def test_live_result_bo5_validation_bet_clv_and_auto_settle(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        # 1. Log a bet on Barkom vs Olsztyn (away ML)
        bet_resp = client.post(
            "/api/bets",
            json={
                "match_id": "PL_M_2026-27_1104880",
                "market": "ml",
                "selection": "away",
                "odds_taken": 2.15,
                "stake_units": 2.0,
                "tax_rate": 0.12,
                "bookmaker": "STS",
            },
        )
        assert bet_resp.status_code == 200
        bet_id = bet_resp.json()["entry"]["bet_id"]

        # 2. Attach closing odds -> compute CLV
        clv_resp = client.post(
            f"/api/bets/{bet_id}/closing",
            json={"closing_odds": [2.30, 1.68], "selection_index": 1, "devig_method": "power"},
        )
        assert clv_resp.status_code == 200
        assert clv_resp.json()["entry"]["clv_odds_pct"] is not None

        # 3. Reject physically invalid set score 25:24 (HTTP 422)
        bad = client.post(
            "/api/results",
            json={
                "match_id": "PL_M_2026-27_1104880",
                "status": "played",
                "home_sets": 1,
                "away_sets": 3,
                "set_scores": ["25:24", "20:25", "18:25", "22:25"],
            },
        )
        assert bad.status_code == 422

        # 4. Accept valid 1:3 result -> triggers live re-run + auto-settle!
        good = client.post(
            "/api/results",
            json={
                "match_id": "PL_M_2026-27_1104880",
                "status": "played",
                "home_sets": 1,
                "away_sets": 3,
                "set_scores": ["25:21", "20:25", "18:25", "22:25"],
                "auto_update": True,
                "auto_settle": True,
            },
        )
        assert good.status_code == 200
        body = good.json()
        assert body["audit"]["coherence_passed"] is True
        assert body["audit"]["max_ml_err"] == 0.0
        assert body["audit"]["pl_m_2026_27_played_total"] == 73
        assert body["audit"]["pl_m_2026_27_upcoming_total"] == 109
        assert body["settlement"]["settled_now"] == 1

        # Verify bet won and PnL computed with 12% tax
        boot = client.get("/api/bootstrap").json()
        assert boot["ledger_report"]["overall"]["n_settled"] == 1
        assert boot["ledger_report"]["overall"]["pnl_units"] > 0.0
        # Verify live accuracy counter incremented from 72 -> 73 after live result
        assert boot["model_accuracy"]["pl_m_2026_27_live"]["n"] == 73
        assert len(boot["model_accuracy"]["pl_m_2026_27_live"]["recent_checked"]) == 12


def test_model_accuracy_winner_and_exact_scores(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        acc = client.get("/api/accuracy").json()
        live = acc["pl_m_2026_27_live"]
        assert live["n"] == 72
        assert 70.0 <= live["winner_acc_pct"] <= 75.0
        assert 30.0 <= live["exact_top1_pct"] <= 45.0
        assert live["exact_top2_pct"] > live["exact_top1_pct"]
        assert len(live["confidence_buckets"]) == 3
        assert len(live["recent_checked"]) == 12

        pl_oos = acc["pl_m_oos"]
        assert pl_oos["n"] == 1922
        assert acc["all_oos"]["n"] == 12709
        assert acc["holdout"]["n"] == 4306


def test_plusliga_auto_sync_parser_and_guards(tmp_path: Path) -> None:
    from deploy.sync_plusliga_live import discover_live_updates, parse_tour_html

    sample_html = """
    <section data-game-id="1104880">
      <div class="game-date"><span>sobota, 12 gru, 15:00</span></div>
      <div class="game-team left">Jastrzębie Barkom</div>
      <div class="game-team right">Energa Indykpol AZS Olsztyn</div>
      <span data-synced-games-content="setsTeamA">0</span>
      <span data-synced-games-content="setsTeamB">3</span>
    </section>
    <div data-game-id="1104880">
      <span data-synced-games-content="set1pointsTeamA">21</span><span data-synced-games-content="set1pointsTeamB">25</span>
      <span data-synced-games-content="set2pointsTeamA">24</span><span data-synced-games-content="set2pointsTeamB">26</span>
      <span data-synced-games-content="set3pointsTeamA">17</span><span data-synced-games-content="set3pointsTeamB">25</span>
    </div>
    <section data-game-id="1104881">
      <div class="game-date"><span>sobota, 12 gru, 18:00</span></div>
      <div class="game-team left">ChKS Chełm</div>
      <div class="game-team right">PGE GiEK SKRA Bełchatów</div>
      <span data-synced-games-content="setsTeamA">1</span>
      <span data-synced-games-content="setsTeamB">0</span>
    </section>
    <section data-game-id="1104879">
      <div class="game-date"><span>poniedziałek, 14 gru, 18:00</span></div>
      <div class="game-team left">Ślepsk Malow Suwałki</div>
      <div class="game-team right">Asseco Resovia Rzeszów</div>
      <span data-synced-games-content="setsTeamA">···</span>
      <span data-synced-games-content="setsTeamB">···</span>
    </section>
    <section data-game-id="1104882">
      <div class="game-date"><span>niedziela, 13 gru, 20:30</span></div>
      <div class="game-team left">Norwid Częstochowa</div>
      <div class="game-team right">BOGDANKA LUK Lublin</div>
      <span data-synced-games-content="setsTeamA">0</span>
      <span data-synced-games-content="setsTeamB">3</span>
    </section>
    <div data-game-id="1104882">
      <span data-synced-games-content="set1pointsTeamA">0</span><span data-synced-games-content="set1pointsTeamB">25</span>
      <span data-synced-games-content="set2pointsTeamA">0</span><span data-synced-games-content="set2pointsTeamB">25</span>
      <span data-synced-games-content="set3pointsTeamA">0</span><span data-synced-games-content="set3pointsTeamB">25</span>
    </div>
    """
    parsed = parse_tour_html(sample_html)
    assert len(parsed) == 4

    recs = discover_live_updates(parsed, live_path=tmp_path / "empty.jsonl", fetch_details=False)
    by_id = {r["match_id"]: r for r in recs}

    # 1. Finished valid Bo5 match captured with exact set points
    assert by_id["PL_M_2026-27_1104880"]["status"] == "played"
    assert by_id["PL_M_2026-27_1104880"]["set_scores"] == ["21:25", "24:26", "17:25"]
    # 2. In-progress 1:0 match safely IGNORED
    assert "PL_M_2026-27_1104881" not in by_id
    # 3. Rescheduled date detected (13.12 -> 14.12)
    assert by_id["PL_M_2026-27_1104879"]["status"] == "rescheduled"
    assert by_id["PL_M_2026-27_1104879"]["rescheduled_date"] == "2026-12-14"
    # 4. Technical walkover 0:25 x3 converted to walkover (never poisons Glicko-2!)
    assert by_id["PL_M_2026-27_1104882"]["status"] == "walkover"


def test_pin_protection_on_write_endpoints(tmp_path: Path) -> None:
    with _make_client(tmp_path, app_pin="4321") as client:
        assert client.get("/api/health").json()["pin_required"] is True
        assert client.get("/api/bootstrap").status_code == 200

        # Blocked without PIN
        r_no_pin = client.post("/api/update-forecasts", json={"dry_run": True})
        assert r_no_pin.status_code == 401

        # Blocked with wrong PIN
        r_bad = client.post("/api/auth/verify", headers={"X-App-Pin": "0000"})
        assert r_bad.status_code == 401

        # Allowed with valid PIN
        r_ok = client.post("/api/auth/verify", headers={"X-App-Pin": "4321"})
        assert r_ok.status_code == 200
        r_upd = client.post(
            "/api/update-forecasts",
            json={"dry_run": True},
            headers={"X-App-Pin": "4321"},
        )
        assert r_upd.status_code == 200
        assert r_upd.json()["audit"]["coherence_passed"] is True
