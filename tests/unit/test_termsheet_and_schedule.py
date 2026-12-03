"""Unit tests for BondTermSheet validation and backward schedule generation."""

from datetime import date, datetime

import pytest
from pydantic import ValidationError

from bondengine.domain.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.domain.daycount import DayCountConvention
from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.schedule import generate_schedule
from bondengine.domain.termsheet import (
    AmortizationStep,
    BondTermSheet,
    Frequency,
    StepUpCoupon,
    parse_term_sheet,
)


def _base_sheet(**overrides) -> BondTermSheet:
    kwargs = dict(
        identifier="IN002026001",
        currency="INR",
        face_value=100.0,
        coupon_rate=0.0825,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2028, 1, 15),
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        end_of_month=True,
    )
    kwargs.update(overrides)
    return BondTermSheet(**kwargs)


@pytest.mark.unit
def test_termsheet_is_immutable() -> None:
    ts = _base_sheet()
    with pytest.raises(ValidationError):
        ts.coupon_rate = 0.09  # type: ignore[misc]


@pytest.mark.unit
def test_termsheet_rejects_absurd_and_invalid_inputs() -> None:
    # NaN / Inf rejected
    for bad in (float("nan"), float("inf"), float("-inf"), True, "100"):
        with pytest.raises(BondEngineError):
            _base_sheet(face_value=bad)

    # Reversed dates rejected with INVALID_DATE_ORDER
    with pytest.raises(BondEngineError) as exc:
        _base_sheet(issue_date=date(2028, 1, 15), maturity_date=date(2026, 1, 15))
    assert exc.value.code == ErrorCode.INVALID_DATE_ORDER

    # datetime rejected (must be calendar date)
    with pytest.raises(BondEngineError):
        _base_sheet(issue_date=datetime(2026, 1, 15, 9, 0))

    # Bad amortization sum rejected
    with pytest.raises(BondEngineError) as exc2:
        _base_sheet(
            amortization_schedule=(
                AmortizationStep(payment_date=date(2027, 1, 15), principal_amount=40.0),
                AmortizationStep(payment_date=date(2028, 1, 15), principal_amount=50.0),
            )
        )
    assert exc2.value.code == ErrorCode.INVALID_AMORTIZATION

    # Unsorted step-up schedule rejected
    with pytest.raises(BondEngineError) as exc3:
        _base_sheet(
            step_up_schedule=(
                StepUpCoupon(effective_date=date(2027, 1, 15), coupon_rate=0.09),
                StepUpCoupon(effective_date=date(2026, 7, 15), coupon_rate=0.085),
            )
        )
    assert exc3.value.code == ErrorCode.INVALID_STEP_UP

    # parse_term_sheet wraps missing required fields cleanly
    with pytest.raises(BondEngineError) as exc4:
        parse_term_sheet({"identifier": "X"})
    assert exc4.value.code == ErrorCode.INVALID_TERM_SHEET


@pytest.mark.unit
def test_schedule_regular_and_adjusted_vs_unadjusted() -> None:
    # Maturity 2027-01-31 (Sunday) -> payment adjusted to 2027-01-29 (Friday) under Mod Following
    cal = HolidayCalendar(name="WKD")
    ts = _base_sheet(
        issue_date=date(2026, 1, 31),
        maturity_date=date(2027, 1, 31),
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        holiday_calendar=cal,
        end_of_month=True,
    )
    sched = generate_schedule(ts)
    assert sched.unadjusted_dates == (date(2026, 1, 31), date(2026, 7, 31), date(2027, 1, 31))
    # 2026-07-31 is Friday -> unadjusted; 2027-01-31 is Sunday -> Mod Foll moves to Friday 2027-01-29
    assert sched.payment_dates == (date(2026, 7, 31), date(2027, 1, 29))
    assert not sched.has_stubs
    assert sum(p.principal_payment for p in sched.periods) == pytest.approx(100.0, abs=1e-12)


@pytest.mark.unit
def test_schedule_eom_monthly_no_day_drift_and_leap_day() -> None:
    ts = _base_sheet(
        issue_date=date(2024, 1, 31),
        maturity_date=date(2024, 5, 31),
        frequency=Frequency.MONTHLY,
        end_of_month=True,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    sched = generate_schedule(ts)
    assert sched.unadjusted_dates == (
        date(2024, 1, 31),
        date(2024, 2, 29),
        date(2024, 3, 31),
        date(2024, 4, 30),
        date(2024, 5, 31),
    )

    # Non-EOM bond issued on Feb 29 2024 maturing Feb 28 2026
    ts_leap = _base_sheet(
        issue_date=date(2024, 2, 29),
        maturity_date=date(2026, 2, 28),
        frequency=Frequency.ANNUAL,
        end_of_month=False,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    sched_leap = generate_schedule(ts_leap)
    assert sched_leap.unadjusted_dates == (date(2024, 2, 29), date(2025, 2, 28), date(2026, 2, 28))


@pytest.mark.unit
def test_schedule_short_long_first_last_stubs_and_one_day_stub() -> None:
    # Short first stub (1 day!)
    ts_1d = _base_sheet(
        issue_date=date(2026, 6, 29),
        first_coupon_date=date(2026, 6, 30),
        maturity_date=date(2027, 6, 30),
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    s_1d = generate_schedule(ts_1d)
    assert s_1d.has_stubs
    assert s_1d.periods[0].stub_type == "SHORT_FIRST"
    assert (s_1d.periods[0].accrual_end - s_1d.periods[0].accrual_start).days == 1
    assert s_1d.periods[1].stub_type == "NONE"

    # Long first stub: 8 months [2025-11-01, 2026-06-30]
    ts_lf = _base_sheet(
        issue_date=date(2025, 11, 1),
        first_coupon_date=date(2026, 6, 30),
        maturity_date=date(2027, 6, 30),
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    s_lf = generate_schedule(ts_lf)
    assert s_lf.periods[0].stub_type == "LONG_FIRST"
    assert len(s_lf.periods[0].icma_subperiods) == 2

    # Short last stub via last_regular_date
    ts_sl = _base_sheet(
        issue_date=date(2026, 1, 15),
        last_regular_date=date(2027, 7, 15),
        maturity_date=date(2027, 9, 15),
    )
    s_sl = generate_schedule(ts_sl)
    assert s_sl.periods[-1].stub_type == "SHORT_LAST"
    assert s_sl.unadjusted_dates[-1] == date(2027, 9, 15)


@pytest.mark.unit
def test_schedule_step_up_and_amortizing_with_final_stub() -> None:
    ts = _base_sheet(
        face_value=1000.0,
        coupon_rate=0.07,
        issue_date=date(2026, 1, 15),
        last_regular_date=date(2027, 7, 15),
        maturity_date=date(2027, 10, 15),
        step_up_schedule=(
            StepUpCoupon(effective_date=date(2027, 1, 15), coupon_rate=0.09),
        ),
        amortization_schedule=(
            AmortizationStep(payment_date=date(2026, 7, 15), principal_amount=250.0),
            AmortizationStep(payment_date=date(2027, 1, 15), principal_amount=250.0),
            AmortizationStep(payment_date=date(2027, 7, 15), principal_amount=250.0),
            AmortizationStep(payment_date=date(2027, 10, 15), principal_amount=250.0),
        ),
    )
    sched = generate_schedule(ts)
    assert [p.coupon_rate for p in sched.periods] == [0.07, 0.07, 0.09, 0.09]
    assert [p.notional_start for p in sched.periods] == [1000.0, 750.0, 500.0, 250.0]
    assert sum(p.principal_payment for p in sched.periods) == pytest.approx(1000.0, abs=1e-12)
    assert sched.periods[-1].is_stub
    assert sched.periods[-1].stub_type == "SHORT_LAST"
