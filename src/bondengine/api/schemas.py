"""Pydantic v2 API request and response schemas with strict input limits."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator


class CurvePointSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenor: float
    rate: float


class CurvePayloadSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = "CUSTOM-CURVE"
    as_of_date: str
    interpolation: str = "linear_zero"
    points: list[CurvePointSchema] = Field(..., min_length=1, max_length=500)


class TermSheetPayloadSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    identifier: str = Field(..., min_length=1, max_length=128)
    currency: str = Field(default="INR", min_length=3, max_length=3)
    face_value: float = 100.0
    coupon_rate: float = 0.08
    frequency: int | str = 2
    day_count: str = "ACT/365F"
    issue_date: str
    maturity_date: str
    first_coupon_date: str | None = None
    last_regular_date: str | None = None
    business_day_convention: str = "Modified Following"
    holiday_calendar: dict[str, Any] | None = None
    end_of_month: bool = True
    redemption_percent: float = 100.0
    step_up_schedule: list[dict[str, Any]] | None = Field(default=None, max_length=500)
    amortization_schedule: list[dict[str, Any]] | None = Field(default=None, max_length=1000)


class PriceRequestSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    term_sheet: TermSheetPayloadSchema
    settlement_date: str
    yield_value: float | None = None
    curve: CurvePayloadSchema | None = None
    spread: float = 0.0
    compounding: str = "periodic"
    rounding: str = "ROUND_HALF_UP"
    price_decimals: int = Field(default=4, ge=0, le=10)
    include_risk: bool = True
    discount_on_payment_date: bool = False
    yield_time_basis: Literal["period_count", "day_count"] = "period_count"
    allow_curve_date_mismatch: bool = False
    time_basis: Literal["period_count", "act365f"] = "period_count"


class YieldRequestSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    term_sheet: TermSheetPayloadSchema
    settlement_date: str
    price: float
    is_clean: bool = True
    compounding: str = "periodic"
    rounding: str = "ROUND_HALF_UP"
    price_decimals: int = Field(default=4, ge=0, le=10)
    discount_on_payment_date: bool = False
    yield_time_basis: Literal["period_count", "day_count"] = "period_count"


class ScheduleRequestSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    term_sheet: TermSheetPayloadSchema


class RiskRequestSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    term_sheet: TermSheetPayloadSchema
    settlement_date: str
    yield_value: float
    compounding: str = "periodic"
    bump_bp: float = Field(default=1.0, gt=0.0, le=100.0)
    shock_bp: float = Field(default=50.0, ge=-1000.0, le=1000.0)
    discount_on_payment_date: bool = False
    yield_time_basis: Literal["period_count", "day_count"] = "period_count"


class PriceYieldElasticityRequestSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    term_sheet: TermSheetPayloadSchema
    settlement_date: str
    yield_value: float
    compounding: str = "periodic"
    discount_on_payment_date: bool = False
    yield_time_basis: Literal["period_count", "day_count"] = "period_count"


class DemandElasticityRequestSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prices: list[float] = Field(..., min_length=3, max_length=50_000)
    quantities: list[float] = Field(..., min_length=3, max_length=50_000)
    seed: StrictInt = Field(default=42, ge=0, le=2**32 - 1)
    n_bootstrap: StrictInt = Field(default=1000, ge=10, le=5000)
    ci_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    reference_price: float | None = Field(default=None, gt=0.0)
    bond: PriceYieldElasticityRequestSchema | None = None

    @model_validator(mode="after")
    def _check_bootstrap_matrix_cap(self) -> DemandElasticityRequestSchema:
        if len(self.prices) != len(self.quantities):
            raise ValueError("prices and quantities must have equal length.")
        if len(self.prices) * self.n_bootstrap > 50_000_000:
            raise ValueError("n * n_bootstrap must be <= 50,000,000.")
        return self


class ZSpreadRequestSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    term_sheet: TermSheetPayloadSchema
    settlement_date: str
    price: float
    is_clean: bool = True
    curve: CurvePayloadSchema
    discount_on_payment_date: bool = False
    allow_curve_date_mismatch: bool = False
    time_basis: Literal["period_count", "act365f"] = "period_count"


class BatchJsonRowSchema(BaseModel):
    model_config = ConfigDict(extra="allow")
    term_sheet: dict[str, Any]
    settlement_date: str | date
    yield_value: float | None = None
    target_price: float | None = None
    is_clean_price: bool = True
    compounding: str = "periodic"
    discount_on_payment_date: bool = False
    yield_time_basis: Literal["period_count", "day_count"] = "period_count"


class BatchJsonRequestSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[BatchJsonRowSchema] = Field(..., min_length=1, max_length=25_000)
    curve: CurvePayloadSchema | None = None
    allow_curve_date_mismatch: bool = False
    time_basis: Literal["period_count", "act365f"] = "period_count"
