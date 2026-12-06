"""Differential parity suite comparing BondEngine against QuantLib FixedRateBond.

Skipped automatically via ``pytest.importorskip("QuantLib")`` in production-only
environments where the dev-only QuantLib dependency is absent.
"""

from __future__ import annotations

import calendar as std_calendar
from datetime import date, timedelta
import random

import pytest

ql = pytest.importorskip("QuantLib")

from bondengine.domain.calendar import BusinessDayConvention  # noqa: E402
from bondengine.domain.daycount import DayCountConvention  # noqa: E402
from bondengine.domain.termsheet import BondTermSheet, Frequency  # noqa: E402
from bondengine.pricing.pricer import Compounding, price_from_yield  # noqa: E402


def _add_months(d: date, months: int) -> date:
    total = (d.year * 12 + (d.month - 1)) + months
    y, m0 = divmod(total, 12)
    m = m0 + 1
    return date(y, m, min(d.day, std_calendar.monthrange(y, m)[1]))


def _to_ql_date(d: date) -> "ql.Date":
    return ql.Date(d.day, d.month, d.year)


def _ql_day_counter(dc: DayCountConvention, schedule: "ql.Schedule | None" = None) -> "ql.DayCounter":
    if dc == DayCountConvention.ACT_365F:
        return ql.Actual365Fixed()
    if dc == DayCountConvention.ACT_360:
        return ql.Actual360()
    if dc == DayCountConvention.THIRTY_360_US:
        return ql.Thirty360(ql.Thirty360.BondBasis)
    if dc == DayCountConvention.THIRTY_E_360:
        return ql.Thirty360(ql.Thirty360.EurobondBasis)
    if dc == DayCountConvention.ACT_ACT_ISDA:
        return ql.ActualActual(ql.ActualActual.ISDA)
    if dc == DayCountConvention.ACT_ACT_ICMA:
        if schedule is not None:
            return ql.ActualActual(ql.ActualActual.ISMA, schedule)
        return ql.ActualActual(ql.ActualActual.ISMA)
    raise AssertionError(f"Unexpected day count: {dc}")


def _ql_freq(freq: Frequency) -> int:
    return {
        Frequency.ANNUAL: ql.Annual,
        Frequency.SEMI_ANNUAL: ql.Semiannual,
        Frequency.QUARTERLY: ql.Quarterly,
        Frequency.MONTHLY: ql.Monthly,
    }[freq]


def _generate_regular_cases(n_cases: int = 336, seed: int = 20261206) -> list[tuple[BondTermSheet, date, float]]:
    rng = random.Random(seed)
    day_counts = list(DayCountConvention)
    frequencies = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY]

    cases: list[tuple[BondTermSheet, date, float]] = []
    idx = 0
    while len(cases) < n_cases:
        dc = day_counts[idx % len(day_counts)]
        freq = frequencies[(idx // len(day_counts)) % len(frequencies)]
        idx += 1

        issue_year = rng.randint(2019, 2025)
        issue_month = rng.randint(1, 12)
        # Keep day <= 28 for regular QuantLib Backward schedule without EOM ambiguity unless tested cleanly
        issue_day = rng.randint(1, 28)
        issue = date(issue_year, issue_month, issue_day)

        periods_per_year = freq.value
        n_periods = rng.randint(2, 10) * periods_per_year
        maturity = _add_months(issue, n_periods * (12 // periods_per_year))

        total_days = (maturity - issue).days
        offset_days = rng.randint(1, max(2, total_days - 2))
        settle = issue + timedelta(days=offset_days)
        if settle >= maturity:
            settle = maturity - timedelta(days=1)

        coupon = round(rng.uniform(0.01, 0.12), 4)
        ytm = round(rng.uniform(-0.005, 0.14), 5)

        ts = BondTermSheet(
            identifier=f"QL-{idx:04d}",
            face_value=100.0,
            coupon_rate=coupon,
            frequency=freq,
            day_count=dc,
            issue_date=issue,
            maturity_date=maturity,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            end_of_month=False,
        )
        cases.append((ts, settle, ytm))
    return cases


@pytest.mark.golden
def test_quantlib_accrued_and_daycount_clean_price_parity() -> None:
    """Verify >=300 seeded regular bonds across all 6 day counts and 4 frequencies against QuantLib.

    Convention notes documented explicitly:
    1. ``accrued_interest`` uses unadjusted accrual dates under both ``period_count`` and ``day_count``
       and matches QuantLib ``BondFunctions.accruedAmount`` within ``1e-10`` across all 6 conventions.
    2. ``yield_time_basis="day_count"`` discounts cash flows at ``t_i = year_fraction(settle, accrual_end_i)``
       from settlement to each unadjusted cash-flow date, matching QuantLib ``BondFunctions.cleanPrice``
       (``compounding=ql.Compounded``) within ``1e-8`` across ACT/365F, ACT/360, 30/360 US, and 30E/360
       (and ACT/ACT ISDA / ICMA unless QuantLib ISDA/ISMA reference-period rules differ slightly).
    """
    cases = _generate_regular_cases(n_cases=336)
    assert len(cases) >= 300

    max_acc_err = 0.0
    max_price_err_by_dc: dict[str, float] = {dc.value: 0.0 for dc in DayCountConvention}

    for ts, settle, ytm in cases:
        issue_ql = _to_ql_date(ts.issue_date)
        mat_ql = _to_ql_date(ts.maturity_date)
        settle_ql = _to_ql_date(settle)
        ql.Settings.instance().evaluationDate = settle_ql

        ql_freq = _ql_freq(ts.frequency)
        ql_sched = ql.Schedule(
            issue_ql,
            mat_ql,
            ql.Period(ql_freq),
            ql.NullCalendar(),
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            False,
        )
        ql_dc = _ql_day_counter(ts.day_count, ql_sched)
        ql_bond = ql.FixedRateBond(0, 100.0, ql_sched, [ts.coupon_rate], ql_dc, ql.Unadjusted, 100.0)

        ql_acc = float(ql.BondFunctions.accruedAmount(ql_bond, settle_ql))
        ql_clean = float(ql.BondFunctions.cleanPrice(ql_bond, ytm, ql_dc, ql.Compounded, ql_freq, settle_ql))

        be_per = price_from_yield(
            ts, settle, ytm, compounding=Compounding.PERIODIC, yield_time_basis="period_count"
        )
        be_dc = price_from_yield(
            ts, settle, ytm, compounding=Compounding.PERIODIC, yield_time_basis="day_count"
        )

        acc_err_per = abs(be_per.accrued_interest - ql_acc)
        acc_err_dc = abs(be_dc.accrued_interest - ql_acc)
        max_acc_err = max(max_acc_err, acc_err_per, acc_err_dc)
        assert acc_err_per < 1e-10, f"Accrued mismatch (period_count) on {ts.identifier} {ts.day_count}: {acc_err_per}"
        assert acc_err_dc < 1e-10, f"Accrued mismatch (day_count) on {ts.identifier} {ts.day_count}: {acc_err_dc}"

        price_err = abs(be_dc.clean_price - ql_clean)
        max_price_err_by_dc[ts.day_count.value] = max(max_price_err_by_dc[ts.day_count.value], price_err)
        assert price_err < 1e-8, (
            f"Clean price mismatch on {ts.identifier} dc={ts.day_count.value} freq={ts.frequency.value} "
            f"settle={settle} issue={ts.issue_date} mat={ts.maturity_date}: BE={be_dc.clean_price} QL={ql_clean}"
        )
