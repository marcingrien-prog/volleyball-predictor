"""Pydantic v2 request and AI insight schemas for the Stage 4/5 FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

AiMode = Literal["off", "full", "context_only"]


class ShockRequest(BaseModel):
    match_id: str = Field(..., min_length=3)
    home_absent: List[str] = Field(default_factory=list)
    away_absent: List[str] = Field(default_factory=list)
    allow_top1_opposite_stack: bool = False
    ou_line: float = Field(default=180.5, ge=100.5, le=260.5)
    ai_mode: AiMode = "off"


class OuRequest(BaseModel):
    match_id: str = Field(..., min_length=3)
    line: float = Field(..., ge=100.5, le=260.5)
    home_absent: List[str] = Field(default_factory=list)
    away_absent: List[str] = Field(default_factory=list)
    allow_top1_opposite_stack: bool = False
    ai_mode: AiMode = "off"


MarketType = Literal["ml", "hcp_m15", "hcp_m25", "sets_ou_35", "sets_ou_45", "sets_3way", "exact", "ou"]


class PriceRequest(BaseModel):
    match_id: str = Field(..., min_length=3)
    market: MarketType
    odds: List[Optional[float]] = Field(..., min_length=1, max_length=6)
    side: Literal["home", "away"] = "home"
    line: Optional[float] = Field(default=None, ge=100.5, le=260.5)
    devig: Optional[Literal["power", "shin", "multiplicative"]] = None
    tax_rate: float = Field(default=0.12, ge=0.0, lt=0.5)
    kelly_frac: float = Field(default=0.25, gt=0.0, le=1.0)
    bankroll: float = Field(default=100.0, gt=0.0)
    shrink_mode: Literal["raw", "bayesian", "market_implied"] = "raw"
    market_anchor_ml_odds: Optional[List[float]] = None
    super_przewaga: bool = False
    home_absent: List[str] = Field(default_factory=list)
    away_absent: List[str] = Field(default_factory=list)
    allow_top1_opposite_stack: bool = False
    ai_mode: AiMode = "off"

    @field_validator("odds")
    @classmethod
    def _validate_odds(cls, vals: List[Optional[float]]) -> List[Optional[float]]:
        valid = 0
        for v in vals:
            if v is None:
                continue
            if v <= 1.0:
                raise ValueError(f"Wszystkie podane kursy dziesiętne muszą być > 1.0 (otrzymano {v}).")
            valid += 1
        if valid == 0:
            raise ValueError("Podaj co najmniej jeden poprawny kurs dziesiętny (> 1.0).")
        return vals


class AkoLegRequest(BaseModel):
    match_id: str = Field(..., min_length=3)
    market: MarketType
    selection: str = Field(..., min_length=1)
    odds_raw: float = Field(..., gt=1.0)
    p_model: float = Field(..., gt=0.0, lt=1.0)
    rd_sum: float = Field(default=102.0, gt=0.0)
    label: str = ""


class AkoPriceRequest(BaseModel):
    legs: List[AkoLegRequest] = Field(..., min_length=2, max_length=10)
    promo_preset: Literal["totalbet_ako_0", "betclic_ako_0", "fortuna_ako", "standard_12"] = "totalbet_ako_0"
    bankroll: float = Field(default=100.0, gt=0.0)
    kelly_frac: float = Field(default=0.25, gt=0.0, le=1.0)


class LiveResultRequest(BaseModel):
    match_id: str = Field(..., min_length=3)
    status: Literal["played", "walkover", "rescheduled"] = "played"
    home_sets: Optional[int] = Field(default=None, ge=0, le=3)
    away_sets: Optional[int] = Field(default=None, ge=0, le=3)
    set_scores: Optional[List[str]] = None
    date: Optional[str] = None
    rescheduled_date: Optional[str] = None
    home_club_id: Optional[str] = None
    away_club_id: Optional[str] = None
    source: str = "app_ui"
    auto_update: bool = True
    auto_settle: bool = True


class UpdateForecastsRequest(BaseModel):
    dry_run: bool = False


class LogBetRequest(BaseModel):
    match_id: str = Field(..., min_length=3)
    market: MarketType
    selection: str = Field(..., min_length=1)
    odds_taken: float = Field(..., gt=1.0)
    stake_units: float = Field(..., gt=0.0)
    p_model: Optional[float] = Field(default=None, gt=0.0, lt=1.0)
    line: Optional[float] = Field(default=None, ge=100.5, le=260.5)
    bankroll_at_bet: float = Field(default=100.0, gt=0.0)
    tax_rate: float = Field(default=0.12, ge=0.0, lt=0.5)
    bookmaker: str = Field(default="PL_Book", min_length=1, max_length=64)
    shock_tags: Optional[str] = None
    edge_vs_devig: Optional[float] = None
    home_absent: List[str] = Field(default_factory=list)
    away_absent: List[str] = Field(default_factory=list)
    allow_top1_opposite_stack: bool = False
    ai_mode: AiMode = "off"


class ClosingOddsRequest(BaseModel):
    closing_odds: List[float] = Field(..., min_length=2, max_length=6)
    selection_index: int = Field(default=0, ge=0, le=5)
    devig_method: Literal["power", "shin", "multiplicative"] = "power"

    @field_validator("closing_odds")
    @classmethod
    def _validate_closing_odds(cls, vals: List[float]) -> List[float]:
        for v in vals:
            if v <= 1.0:
                raise ValueError(f"Wszystkie kursy zamknięcia muszą być > 1.0 (otrzymano {v}).")
        return vals


class AiRefreshRequest(BaseModel):
    force: bool = False
    mode: Literal["auto", "rss_only", "hybrid"] = "auto"


class AiExtractedFactor(BaseModel):
    """Structured evidence factor extracted by LLM (LLM NEVER sets raw probabilities)."""

    category: Literal[
        "injury_absence",
        "returning_player",
        "rotation_tanking",
        "european_cup_fatigue",
        "venue_hca_change",
        "midseason_transfer",
        "coach_change",
        "org_crisis",
        "other_non_model",
        # Explicitly recognized noise/double-counting categories (deterministically zeroed)
        "recent_form",
        "standings",
        "h2h",
        "home_advantage",
        "morale_rumor",
    ]
    side: Literal["home", "away"]
    player_name: Optional[str] = None
    role_preset: Optional[
        Literal[
            "top1",
            "top1_dominant",
            "top1_balanced",
            "top2",
            "setter",
            "opposite",
            "oh",
            "mb",
            "starter",
            "libero",
        ]
    ] = None
    severity: Literal["low", "medium", "high"] = "medium"
    confirmation_status: Literal["confirmed", "doubtful", "rumor"] = "rumor"
    contradicting_sources: bool = False
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    published_at_utc: Optional[str] = None
    season_mentioned: Optional[str] = None
    missed_recent_matches: int = Field(default=0, ge=0, le=50)
    source_ids: List[str] = Field(default_factory=list)
    evidence_urls: List[str] = Field(default_factory=list)
    evidence_quote: str = Field(default="", max_length=400)
    label_pl: str = Field(default="", max_length=120)
    direction_hint: Literal["negative_for_side", "positive_for_side", "neutral"] = "neutral"


class AiSourceItem(BaseModel):
    id: str
    title: str = Field(..., max_length=180)
    url: str = Field(..., max_length=500)
    domain: str = Field(..., max_length=120)
    published_at_utc: Optional[str] = None
    source_tier: Literal["tier1", "tier2", "banned"] = "tier2"
    retrieved_via: str = "rss"
    snippet: str = Field(default="", max_length=2400)


class AiLlmExtractionPayload(BaseModel):
    """Strict structured JSON contract returned by Gemini Stage 2."""

    factors: List[AiExtractedFactor] = Field(default_factory=list)
    headline_pl: str = Field(default="", max_length=180)
    match_flow_pl: str = Field(default="", max_length=600)
    reasoning_pl: str = Field(default="", max_length=650)
    watch_before_whistle_pl: str = Field(default="", max_length=240)
    overall_confidence: Literal["low", "medium", "high"] = "medium"


class AiMatchInsightRecord(BaseModel):
    """Validated, 1C-coherent AI match analysis record persisted to JSONL and exported to bundle.json."""

    schema_version: int = 1
    match_id: str
    match_date: str
    match_time: str = ""
    home_team: str
    away_team: str
    generated_at_utc: str
    kickoff_utc: str
    pre_match_locked_at_utc: Optional[str] = None
    eligible_for_ab: bool = False
    status: Literal["ok", "no_news", "fallback", "error"] = "ok"
    grounding_mode: str = "rss_only"
    model_name: str = "deterministic_fallback"
    confidence: Literal["low", "medium", "high"] = "medium"
    ai_lambda_applied: float = 1.0
    ai_lambda_hard: float = 1.0
    ai_lambda_soft: float = 1.0
    reasoning_passes: int = 1
    raw_delta_logit: float = 0.0
    effective_delta_logit: float = 0.0
    shadow_delta_logit: Optional[float] = None
    calibration_mode_used: str = "active"
    delta_hca_logit: float = 0.0
    delta_rd: float = 0.0
    home_absent_tags: List[str] = Field(default_factory=list)
    away_absent_tags: List[str] = Field(default_factory=list)
    context_delta_logit: float = 0.0
    headline_pl: str = ""
    match_flow_pl: str = ""
    reasoning_pl: str = ""
    watch_before_whistle_pl: str = ""
    factors_accepted: List[Dict[str, Any]] = Field(default_factory=list)
    factors_rejected: List[Dict[str, Any]] = Field(default_factory=list)
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    raw_1c: Dict[str, Any] = Field(default_factory=dict)
    ai_1c: Dict[str, Any] = Field(default_factory=dict)
    shadow_ai_1c: Optional[Dict[str, Any]] = None

