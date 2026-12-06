"""Task 3 tests: payment-date adjustment discounting (scalar == batch == Decimal oracle)."""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from bondengine.api.app import app
from bondengine.batch.engine import BatchBondRequest, run_batch
from bondengine.domain.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.domain.daycount import DayCountConvention
from bondengine.domain.termsheet import AmortizationStep, BondTermSheet, Frequency
from bondengine.oracle.decimal_pricer import decimal_price_from_curve, decimal_price_from_yield
from bondengine.pricing.curve import ZeroCurve
from bondengine.pricing.pricer import Compounding, price_from_curve, price_from_yield
from bondengine.pricing.yield_solver import yield_from_price, z_spread
from bondengine.risk.bump import verify_risk_with_bump


@pytest.mark.unit
def test_payment_date_flag_off_identical_and_on_differs_on_holiday() -> None:
    # Coupon dates fall on 2027-01-15 and 2028-01-15; put holiday cluster on 2027-01-15..18
    holidays = ["2027-01-15", "2027-01-18", "2028-01-14"]
    cal = HolidayCalendar.from_dates(holidays, name="TEST-HOL")

    ts_unadj = BondTermSheet(
        identifier="UNADJ",
        face_value=100.0,
        coupon_rate=0.08,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2028, 1, 15),
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        holiday_calendar=cal,
    )
    ts_foll = BondTermSheet(
        identifier="FOLL",
        face_value=100.0,
        coupon_rate=0.08,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2028, 1, 15),
        business_day_convention=BusinessDayConvention.FOLLOWING,
        holiday_calendar=cal,
    )
    settle = date(2026, 12, 3)

    # Flag OFF -> identical prices (preserves legacy behavior)
    p_unadj_off = price_from_yield(ts_unadj, settle, 0.085, discount_on_payment_date=False)
    p_foll_off = price_from_yield(ts_foll, settle, 0.085, discount_on_payment_date=False)
    assert p_unadj_off.dirty_price == p_foll_off.dirty_price
    assert p_unadj_off.clean_price == p_foll_off.clean_price

    # Flag ON -> price differs when coupon falls on holiday and shifts payment date
    p_unadj_on = price_from_yield(ts_unadj, settle, 0.085, discount_on_payment_date=True)
    p_foll_on = price_from_yield(ts_foll, settle, 0.085, discount_on_payment_date=True)
    assert p_unadj_on.dirty_price != p_foll_on.dirty_price
    # Following pushes 2027-01-15 (Fri) + 2027-01-18 (Mon holiday) -> 2027-01-19 -> lower PV
    assert p_foll_on.dirty_price < p_unadj_on.dirty_price
    # Accrued interest remains unadjusted
    assert p_foll_on.accrued_interest == pytest.approx(p_unadj_on.accrued_interest, abs=1e-15)


@pytest.mark.unit
def test_payment_date_scalar_batch_oracle_parity_stubs_and_amortizing() -> None:
    cal = HolidayCalendar.from_dates(["2027-01-15", "2027-07-15", "2028-01-17"], name="HOL")
    settle = date(2026, 12, 3)
    curve = ZeroCurve.from_points([(0.5, 0.065), (2.0, 0.072), (5.0, 0.076)], as_of_date=settle)

    bonds = [
        BondTermSheet(
            identifier="REG-FLL",
            face_value=100.0,
            coupon_rate=0.0825,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            issue_date=date(2026, 1, 15),
            maturity_date=date(2029, 1, 15),
            business_day_convention=BusinessDayConvention.FOLLOWING,
            holiday_calendar=cal,
        ),
        BondTermSheet(
            identifier="ZERO-FLL",
            face_value=1000.0,
            coupon_rate=0.0,
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_360,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2028, 1, 15),
            business_day_convention=BusinessDayConvention.FOLLOWING,
            holiday_calendar=cal,
        ),
        BondTermSheet(
            identifier="AMORT-STUB-FLL",
            face_value=1000.0,
            coupon_rate=0.075,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ISDA,
            issue_date=date(2025, 11, 1),
            first_coupon_date=date(2026, 6, 30),
            last_regular_date=date(2028, 6, 30),
            maturity_date=date(2028, 9, 15),
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            holiday_calendar=cal,
            amortization_schedule=(
                AmortizationStep(payment_date=date(2027, 6, 30), principal_amount=400.0),
                AmortizationStep(payment_date=date(2028, 9, 15), principal_amount=600.0),
            ),
        ),
    ]

    reqs = [
        BatchBondRequest(
            row_index=i,
            term_sheet=ts,
            settlement_date=settle,
            yield_value=0.085,
            compounding=Compounding.PERIODIC,
            discount_on_payment_date=True,
        )
        for i, ts in enumerate(bonds)
    ]
    batch_res = run_batch(reqs)
    assert batch_res.failed == 0

    for ts, row in zip(bonds, batch_res.results):
        s_res = price_from_yield(ts, settle, 0.085, discount_on_payment_date=True)
        o_res = decimal_price_from_yield(ts, settle, 0.085, discount_on_payment_date=True)
        assert row.dirty_price == pytest.approx(s_res.dirty_price, abs=1e-12)
        assert row.clean_price == pytest.approx(s_res.clean_price, abs=1e-12)
        assert abs(s_res.dirty_price - float(o_res.dirty_price)) < 1e-9

        solved = yield_from_price(ts, settle, s_res.clean_price, is_clean=True, discount_on_payment_date=True)
        assert abs(solved.yield_value - 0.085) < 1e-10

        cmp = verify_risk_with_bump(ts, settle, 0.085, discount_on_payment_date=True)
        assert cmp.passed

        c_res = price_from_curve(ts, settle, curve, discount_on_payment_date=True)
        co_res = decimal_price_from_curve(ts, settle, curve, discount_on_payment_date=True)
        assert abs(c_res.dirty_price - float(co_res.dirty_price)) < 1e-9
        zs = z_spread(ts, settle, c_res.clean_price, curve, is_clean=True, discount_on_payment_date=True)
        assert abs(zs.z_spread) < 1e-10

    # Batch cache key isolation test: same bond with different calendars + discount_on_payment_date=True
    b_same_off = run_batch(
        [
            BatchBondRequest(row_index=0, term_sheet=bonds[0], settlement_date=settle, yield_value=0.085, discount_on_payment_date=True),
            BatchBondRequest(
                row_index=1,
                term_sheet=bonds[0].model_copy(update={"holiday_calendar": HolidayCalendar()}),
                settlement_date=settle,
                yield_value=0.085,
                discount_on_payment_date=True,
            ),
        ]
    )
    assert b_same_off.results[0].dirty_price != b_same_off.results[1].dirty_price


@pytest.mark.api
def test_api_discount_on_payment_date() -> None:
    client = TestClient(app)
    ts_payload = {
        "identifier": "API-HOL",
        "currency": "INR",
        "face_value": 100.0,
        "coupon_rate": 0.08,
        "frequency": 2,
        "day_count": "ACT/365F",
        "issue_date": "2026-01-15",
        "maturity_date": "2028-01-15",
        "business_day_convention": "Following",
        "holiday_calendar": {"name": "H", "holidays": ["2027-01-15", "2027-01-18"]},
    }
    r_off = client.post(
        "/price",
        json={"term_sheet": ts_payload, "settlement_date": "2026-12-03", "yield_value": 0.085, "discount_on_payment_date": False},
    )
    r_on = client.post(
        "/price",
        json={"term_sheet": ts_payload, "settlement_date": "2026-12-03", "yield_value": 0.085, "discount_on_payment_date": True},
    )
    assert r_off.status_code == 200 and r_on.status_code == 200
    assert r_off.json()["dirty_price"] != r_on.json()["dirty_price"]
