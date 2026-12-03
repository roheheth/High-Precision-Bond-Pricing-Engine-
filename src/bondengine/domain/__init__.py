"""Domain layer: typed errors, calendars, day-count conventions, term sheets, schedules."""

from bondengine.domain.calendar import (
    BusinessDayConvention,
    HolidayCalendar,
    parse_business_day_convention,
)
from bondengine.domain.daycount import (
    DayCountConvention,
    ICMAReferenceSubperiod,
    icma_year_fraction_subperiods,
    parse_day_count,
    year_fraction,
)
from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.schedule import BondSchedule, CouponPeriod, generate_schedule
from bondengine.domain.termsheet import (
    AmortizationStep,
    BondTermSheet,
    Frequency,
    StepUpCoupon,
    parse_frequency,
    parse_term_sheet,
)

__all__ = [
    "AmortizationStep",
    "BondEngineError",
    "BondSchedule",
    "BondTermSheet",
    "BusinessDayConvention",
    "CouponPeriod",
    "DayCountConvention",
    "ErrorCode",
    "Frequency",
    "HolidayCalendar",
    "ICMAReferenceSubperiod",
    "StepUpCoupon",
    "generate_schedule",
    "icma_year_fraction_subperiods",
    "parse_business_day_convention",
    "parse_day_count",
    "parse_frequency",
    "parse_term_sheet",
    "year_fraction",
]
