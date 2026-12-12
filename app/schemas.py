"""Pydantic v2 request schemas for the Stage 4 FastAPI backend."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class ShockRequest(BaseModel):
    match_id: str = Field(..., min_length=3)
    home_absent: List[str] = Field(default_factory=list)
    away_absent: List[str] = Field(default_factory=list)
    allow_top1_opposite_stack: bool = False
    ou_line: float = Field(default=180.5, ge=100.5, le=260.5)


class OuRequest(BaseModel):
    match_id: str = Field(..., min_length=3)
    line: float = Field(..., ge=100.5, le=260.5)
    home_absent: List[str] = Field(default_factory=list)
    away_absent: List[str] = Field(default_factory=list)
    allow_top1_opposite_stack: bool = False


class PriceRequest(BaseModel):
    match_id: str = Field(..., min_length=3)
    market: Literal["ml", "hcp_m15", "exact", "ou"]
    odds: List[float] = Field(..., min_length=2, max_length=6)
    side: Literal["home", "away"] = "home"
    line: Optional[float] = Field(default=None, ge=100.5, le=260.5)
    devig: Optional[Literal["power", "shin", "multiplicative"]] = None
    tax_rate: float = Field(default=0.12, ge=0.0, lt=0.5)
    kelly_frac: float = Field(default=0.25, gt=0.0, le=1.0)
    bankroll: float = Field(default=100.0, gt=0.0)
    home_absent: List[str] = Field(default_factory=list)
    away_absent: List[str] = Field(default_factory=list)
    allow_top1_opposite_stack: bool = False

    @field_validator("odds")
    @classmethod
    def _validate_odds(cls, vals: List[float]) -> List[float]:
        for v in vals:
            if v <= 1.0:
                raise ValueError(f"Wszystkie kursy dziesiętne muszą być > 1.0 (otrzymano {v}).")
        return vals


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
    market: Literal["ml", "hcp_m15", "exact", "ou"]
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
