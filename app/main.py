"""
FastAPI Application & PWA Server for PlusLiga 2026-27 (Stage 4 — OLED Night Stadium).

Run locally:
    .venv\\Scripts\\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
"""

from __future__ import annotations

import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import (
    AiRefreshRequest,
    AkoPriceRequest,
    ClosingOddsRequest,
    LiveResultRequest,
    LogBetRequest,
    OuRequest,
    PriceRequest,
    ShockRequest,
    UpdateForecastsRequest,
)
from app.service import AppConfig, VolleyballAppService

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(config: Optional[AppConfig] = None) -> FastAPI:
    service = VolleyballAppService(config=config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service.initialize()
        yield

    app = FastAPI(
        title="PlusLiga 2026-27 Analytics — Stage 3 Engine",
        version="4.0.0",
        lifespan=lifespan,
    )
    app.state.service = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def require_pin(x_app_pin: Optional[str] = Header(default=None, alias="X-App-Pin")) -> None:
        expected = service.config.app_pin
        if not expected:
            return
        if not x_app_pin or not secrets.compare_digest(x_app_pin.strip(), expected):
            raise HTTPException(
                status_code=401,
                detail="Wymagany poprawny kod PIN aplikacji (nagłówek X-App-Pin).",
            )

    # ── API Routes ────────────────────────────────────────────────────────────

    @app.get("/api/health")
    def api_health():
        return service.get_health()

    @app.post("/api/auth/verify")
    def api_auth_verify(_: None = Depends(require_pin)):
        return {"ok": True, "pin_required": bool(service.config.app_pin)}

    @app.get("/api/bootstrap")
    def api_bootstrap(league: str = Query(default="PL_M")):
        if league.upper() == "IT_M":
            from app.it_service import build_it_m_bootstrap
            return build_it_m_bootstrap()
        return service.get_bootstrap()

    @app.get("/api/match/{match_id}")
    def api_match_detail(match_id: str, league: str = Query(default="")):
        if league.upper() == "IT_M" or match_id.startswith("IT_M_"):
            from app.it_service import build_it_m_bootstrap
            boot = build_it_m_bootstrap()
            det = (boot.get("match_details") or {}).get(match_id)
            if not det:
                raise HTTPException(status_code=404, detail=f"Match {match_id} not found in IT_M")
            return det
        try:
            return service.get_match_detail(match_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/players")
    def api_players(
        q: str = Query(default=""),
        limit: int = Query(default=12, ge=1, le=30),
        league: str = Query(default="PL_M"),
    ):
        if league.upper() == "IT_M":
            from app.it_service import build_it_m_bootstrap
            from src.stage2.coldstart_shock import _normalize_player_query

            players = build_it_m_bootstrap().get("players") or []
            qn = _normalize_player_query(q)
            if not qn:
                return {"players": players[:limit]}
            q_tokens = qn.split()
            scored = []
            for p in players:
                name = str(p.get("player_name") or "").lower()
                tk = str(p.get("token_key") or "").lower()
                words = name.split()
                if name == qn or (len(q_tokens) == 1 and qn in words):
                    scored.append((0, p))
                elif name.startswith(qn):
                    scored.append((1, p))
                elif qn in name or qn in tk:
                    scored.append((2, p))
                elif all(tok in name or tok in tk for tok in q_tokens):
                    scored.append((3, p))
            scored.sort(key=lambda x: (x[0], -abs(float(x[1].get("shock_logit") or 0.0)), -int(x[1].get("matches") or 0)))
            return {"players": [p for _, p in scored[:limit]]}
        return {"players": service.search_players(q, limit=limit)}

    @app.get("/api/audit")
    def api_audit():
        return service.get_audit_and_qa()

    @app.get("/api/recaps")
    def api_recaps(league: str = Query(default="PL_M")):
        if league.upper() == "IT_M":
            from app.it_service import build_it_m_bootstrap

            return {"recaps": build_it_m_bootstrap().get("post_match_recaps") or {}}
        return {"recaps": service.get_post_match_recaps()}

    @app.get("/api/accuracy")
    def api_accuracy(league: str = Query(default="PL_M")):
        if league.upper() == "IT_M":
            from app.it_service import build_it_m_bootstrap

            return build_it_m_bootstrap().get("model_accuracy") or {}
        return service.get_model_accuracy()

    @app.get("/api/ai/status")
    def api_ai_status():
        return service.get_ai_status()

    @app.post("/api/match/{match_id}/ai-refresh")
    def api_ai_refresh(
        match_id: str,
        req: AiRefreshRequest = AiRefreshRequest(),
        league: str = Query(default=""),
        _: None = Depends(require_pin),
    ):
        if league.upper() == "IT_M" or match_id.startswith("IT_M_"):
            try:
                from app.ai_analyzer import MatchAiAnalyzer
                from app.ai_insights_store import DEFAULT_IT_AI_INSIGHTS_PATH, append_ai_insight
                from app.it_service import build_it_m_bootstrap
                from app.post_match_recaps import build_team_recap_memory
                from src.stage2.it_live_update import run_it_m_live_update
                from src.stage2.set_model import CoherentBo5SetModel
                from src.stage2.total_points_model import ThreeModalTotalPointsModel

                it_boot = build_it_m_bootstrap()
                det = (it_boot.get("match_details") or {}).get(match_id)
                if not det:
                    raise KeyError(f"Nie znaleziono meczu SuperLegi {match_id!r}.")
                it_res = run_it_m_live_update(write_outputs=False)
                sub = it_res["upcoming"].loc[it_res["upcoming"]["match_id"] == match_id]
                if len(sub) != 1:
                    raise KeyError(f"Brak aktywnego meczu IT_M {match_id!r}.")
                irow = sub.iloc[0]
                it_art = it_boot.get("artifacts") or {}
                it_set = CoherentBo5SetModel.from_dict(it_art["set_model"])
                it_tp = ThreeModalTotalPointsModel.from_dict(it_art["total_points_model"])
                it_mem = build_team_recap_memory(
                    it_boot.get("post_match_recaps") or {},
                    home_club_id=str(irow["home_club_id"]),
                    away_club_id=str(irow["away_club_id"]),
                    home_team=str(irow["home_team"]),
                    away_team=str(irow["away_team"]),
                )
                rec = MatchAiAnalyzer(league_id="IT_M").analyze_match(
                    row=irow,
                    match_detail=det,
                    set_model=it_set,
                    tp_model=it_tp,
                    mode=req.mode,
                    recap_memory=it_mem,
                    use_decision_gate=True,
                )
                append_ai_insight(rec, DEFAULT_IT_AI_INSIGHTS_PATH)
                refreshed = build_it_m_bootstrap(force_refresh=True)
                return (refreshed.get("match_details") or {}).get(match_id) or det
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            return service.refresh_ai_insight(match_id, req=req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/shock")
    def api_shock(req: ShockRequest):
        try:
            return service.compute_shock(req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/ou")
    def api_ou(req: OuRequest):
        try:
            return service.compute_ou(req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/price")
    def api_price(req: PriceRequest):
        try:
            return service.compute_price(req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/ako")
    def api_ako(req: AkoPriceRequest):
        try:
            return service.compute_ako(req)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/results")
    def api_add_result(req: LiveResultRequest, _: None = Depends(require_pin)):
        try:
            return service.add_live_result(req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/update-forecasts")
    def api_update_forecasts(req: UpdateForecastsRequest, _: None = Depends(require_pin)):
        try:
            return service.run_forecast_update(dry_run=req.dry_run)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/bets")
    def api_log_bet(req: LogBetRequest, _: None = Depends(require_pin)):
        try:
            return service.log_bet(req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/bets/{bet_id}/closing")
    def api_set_closing(bet_id: str, req: ClosingOddsRequest, _: None = Depends(require_pin)):
        try:
            return service.set_closing_odds(bet_id, req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/bets/settle")
    def api_settle_bets(_: None = Depends(require_pin)):
        try:
            return service.settle_bets()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # ── PWA Root Assets & Static UI ───────────────────────────────────────────

    @app.get("/manifest.webmanifest")
    def pwa_manifest():
        return FileResponse(
            STATIC_DIR / "manifest.webmanifest",
            media_type="application/manifest+json",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/sw.js")
    def pwa_sw():
        return FileResponse(
            STATIC_DIR / "sw.js",
            media_type="application/javascript",
            headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"},
        )

    @app.get("/")
    def index_html():
        return FileResponse(
            STATIC_DIR / "index.html",
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request, exc: Exception):
        return JSONResponse(status_code=500, content={"detail": f"Błąd wewnętrzny serwera: {exc}"})

    return app


app = create_app()
