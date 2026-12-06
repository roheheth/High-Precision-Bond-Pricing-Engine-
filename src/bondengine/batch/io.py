"""CSV / NDJSON batch I/O and seeded deterministic sample data generators."""

from __future__ import annotations

import calendar as std_calendar
import csv
import json
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from bondengine.batch.engine import BatchBondRequest, BatchResult
from bondengine.domain.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.domain.daycount import DayCountConvention
from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.schedule import generate_schedule
from bondengine.domain.termsheet import (
    AmortizationStep,
    BondTermSheet,
    Frequency,
    StepUpCoupon,
)
from bondengine.pricing.curve import CurveInterpolation, ZeroCurve
from bondengine.pricing.pricer import Compounding

DEFAULT_SAMPLE_SEED = 20261203
MAX_IO_BYTES = 100 * 1024 * 1024  # 100 MB safety cap


def _parse_optional_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError as exc:
            raise BondEngineError(ErrorCode.INVALID_INPUT, f"Invalid float value: {val!r}") from exc
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise BondEngineError(ErrorCode.INVALID_INPUT, f"Invalid numeric type: {type(val).__name__}")
    return float(val)


def _parse_bool_strict(val: Any, default: bool = True) -> bool:
    if val is None or (isinstance(val, str) and not val.strip()):
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise BondEngineError(ErrorCode.INVALID_INPUT, f"Invalid boolean value: {val!r}")


def row_dict_to_request(row_idx: int, raw: dict[str, Any]) -> BatchBondRequest:
    """Convert a CSV or NDJSON record into a BatchBondRequest without swallowing errors."""
    if not isinstance(raw, dict):
        return BatchBondRequest(
            row_index=row_idx,
            term_sheet={"identifier": f"ROW-{row_idx}"},
            settlement_date="",
            pre_error=BondEngineError(
                ErrorCode.INVALID_INPUT,
                f"Row {row_idx}: expected a JSON object, got {type(raw).__name__}.",
                fix_hint="Supply each NDJSON row as a JSON object {...}.",
                details={"row_index": row_idx, "actual_type": type(raw).__name__},
            ).to_dict(),
        )

    # Check if row already uses nested term_sheet dict (NDJSON API style)
    if "term_sheet" in raw and isinstance(raw["term_sheet"], dict):
        return BatchBondRequest(
            row_index=row_idx,
            term_sheet=raw["term_sheet"],
            settlement_date=raw.get("settlement_date", ""),
            yield_value=_parse_optional_float(raw.get("yield_value", raw.get("yield"))),
            target_price=_parse_optional_float(raw.get("target_price", raw.get("price"))),
            is_clean_price=_parse_bool_strict(raw.get("is_clean_price", True), default=True),
            compounding=str(raw.get("compounding", "periodic") or "periodic"),
            discount_on_payment_date=_parse_bool_strict(raw.get("discount_on_payment_date", False), default=False),
            yield_time_basis=str(raw.get("yield_time_basis", "period_count") or "period_count"),
        )

    # Flat CSV / NDJSON record
    try:
        face_val = _parse_optional_float(raw.get("face_value", 100.0))
        coupon_val = _parse_optional_float(raw.get("coupon_rate"))
        redemption_val = _parse_optional_float(raw.get("redemption_percent", 100.0))

        step_up_raw = raw.get("step_up_schedule") or raw.get("step_up_json")
        step_up = None
        if isinstance(step_up_raw, str) and step_up_raw.strip():
            parsed_steps = json.loads(step_up_raw)
            step_up = tuple(StepUpCoupon(**s) for s in parsed_steps)
        elif isinstance(step_up_raw, list):
            step_up = tuple(StepUpCoupon(**s) for s in step_up_raw)

        amort_raw = raw.get("amortization_schedule") or raw.get("amortization_json")
        amort = None
        if isinstance(amort_raw, str) and amort_raw.strip():
            parsed_amort = json.loads(amort_raw)
            amort = tuple(AmortizationStep(**a) for a in parsed_amort)
        elif isinstance(amort_raw, list):
            amort = tuple(AmortizationStep(**a) for a in amort_raw)

        hol_raw = raw.get("holiday_calendar") or raw.get("holidays_json")
        if isinstance(hol_raw, str) and hol_raw.strip():
            hol_data = json.loads(hol_raw)
            hol_cal: Any = (
                hol_data
                if isinstance(hol_data, dict)
                else {"name": "CSV", "holidays": hol_data}
            )
        elif isinstance(hol_raw, dict):
            hol_cal = hol_raw
        else:
            hol_cal = HolidayCalendar()

        freq_raw = raw.get("frequency")
        if isinstance(freq_raw, str) and freq_raw.strip().isdigit():
            freq_val: Any = int(freq_raw.strip())
        else:
            freq_val = freq_raw

        ts_dict: dict[str, Any] = {
            "identifier": raw.get("identifier", f"ROW-{row_idx}"),
            "currency": raw.get("currency", "INR") or "INR",
            "face_value": face_val,
            "coupon_rate": coupon_val,
            "frequency": freq_val,
            "day_count": raw.get("day_count"),
            "issue_date": raw.get("issue_date"),
            "maturity_date": raw.get("maturity_date"),
            "first_coupon_date": raw.get("first_coupon_date") or None,
            "last_regular_date": raw.get("last_regular_date") or None,
            "business_day_convention": raw.get("business_day_convention", "Modified Following") or "Modified Following",
            "holiday_calendar": hol_cal,
            "end_of_month": _parse_bool_strict(raw.get("end_of_month", True), default=True),
            "redemption_percent": redemption_val if redemption_val is not None else 100.0,
            "step_up_schedule": step_up,
            "amortization_schedule": amort,
        }

        return BatchBondRequest(
            row_index=row_idx,
            term_sheet=ts_dict,
            settlement_date=raw.get("settlement_date", ""),
            yield_value=_parse_optional_float(raw.get("yield_value", raw.get("yield"))),
            target_price=_parse_optional_float(raw.get("target_price", raw.get("price"))),
            is_clean_price=_parse_bool_strict(raw.get("is_clean_price", True), default=True),
            compounding=str(raw.get("compounding", "periodic") or "periodic"),
            discount_on_payment_date=_parse_bool_strict(raw.get("discount_on_payment_date", False), default=False),
            yield_time_basis=str(raw.get("yield_time_basis", "period_count") or "period_count"),
        )
    except BondEngineError as exc:
        return BatchBondRequest(
            row_index=row_idx,
            term_sheet={"identifier": str(raw.get("identifier", f"ROW-{row_idx}"))},
            settlement_date=str(raw.get("settlement_date", "")),
            pre_error=exc.to_dict(),
        )
    except Exception as exc:
        # Preserve malformed row for per-row isolation in run_batch
        return BatchBondRequest(
            row_index=row_idx,
            term_sheet={"identifier": str(raw.get("identifier", f"ROW-{row_idx}"))},
            settlement_date=str(raw.get("settlement_date", "")),
            pre_error=BondEngineError(ErrorCode.INVALID_INPUT, str(exc)).to_dict(),
        )


_row_dict_to_request = row_dict_to_request


def parse_batch_csv_text(text: str) -> list[BatchBondRequest]:
    """Parse CSV batch text into ordered ``BatchBondRequest`` objects with isolated errors."""
    requests: list[BatchBondRequest] = []
    reader = csv.DictReader(text.splitlines())
    if reader.fieldnames is None:
        raise BondEngineError(ErrorCode.INVALID_INPUT, "CSV batch input has no header row.")
    for idx, row in enumerate(reader):
        try:
            requests.append(row_dict_to_request(idx, row))
        except BondEngineError as exc:
            requests.append(
                BatchBondRequest(
                    row_index=idx,
                    term_sheet={"identifier": str(row.get("identifier", f"ROW-{idx}"))},
                    settlement_date=str(row.get("settlement_date", "")),
                    pre_error=exc.to_dict(),
                )
            )
    return requests


def parse_batch_ndjson_text(text: str) -> list[BatchBondRequest]:
    """Parse NDJSON text into ordered ``BatchBondRequest`` objects with isolated parse errors."""
    requests: list[BatchBondRequest] = []
    for idx, line in enumerate(text.splitlines()):
        stripped = line.strip()
        if not stripped:
            requests.append(
                BatchBondRequest(
                    row_index=idx,
                    term_sheet={"identifier": f"ROW-{idx}"},
                    settlement_date="",
                    pre_error=BondEngineError(
                        ErrorCode.INVALID_INPUT,
                        f"Malformed NDJSON line {idx + 1} (row {idx}): empty line in NDJSON input.",
                        fix_hint="Remove empty lines or provide a valid JSON object per line.",
                        details={"row_index": idx, "line": idx + 1},
                    ).to_dict(),
                )
            )
            continue
        try:
            obj = json.loads(stripped)
            requests.append(row_dict_to_request(idx, obj))
        except json.JSONDecodeError as exc:
            requests.append(
                BatchBondRequest(
                    row_index=idx,
                    term_sheet={"identifier": f"ROW-{idx}"},
                    settlement_date="",
                    pre_error=BondEngineError(
                        ErrorCode.INVALID_INPUT,
                        f"Malformed NDJSON line {idx + 1} (row {idx}): invalid JSON ({exc.msg}: line {idx + 1} column {exc.colno}).",
                        fix_hint="Fix JSON syntax on this NDJSON line.",
                        details={"row_index": idx, "line": idx + 1, "column": exc.colno},
                    ).to_dict(),
                )
            )
        except BondEngineError as exc:
            requests.append(
                BatchBondRequest(
                    row_index=idx,
                    term_sheet={"identifier": f"ROW-{idx}"},
                    settlement_date="",
                    pre_error=exc.to_dict(),
                )
            )
        except Exception as exc:
            requests.append(
                BatchBondRequest(
                    row_index=idx,
                    term_sheet={"identifier": f"ROW-{idx}"},
                    settlement_date="",
                    pre_error=BondEngineError(
                        ErrorCode.INVALID_INPUT,
                        f"Row {idx}: malformed NDJSON row ({exc}).",
                        details={"row_index": idx, "line": idx + 1},
                    ).to_dict(),
                )
            )
    return requests


def load_batch_csv(path: str | Path) -> list[BatchBondRequest]:
    """Load batch bond requests from a CSV file."""
    p = Path(path)
    if p.stat().st_size > MAX_IO_BYTES:
        raise BondEngineError(
            ErrorCode.BATCH_SIZE_LIMIT_EXCEEDED,
            f"CSV file size exceeds limit ({MAX_IO_BYTES} bytes).",
        )
    return parse_batch_csv_text(p.read_text(encoding="utf-8"))


def load_batch_ndjson(path: str | Path) -> list[BatchBondRequest]:
    """Load batch bond requests from an NDJSON (JSON Lines) file."""
    p = Path(path)
    if p.stat().st_size > MAX_IO_BYTES:
        raise BondEngineError(
            ErrorCode.BATCH_SIZE_LIMIT_EXCEEDED,
            f"NDJSON file size exceeds limit ({MAX_IO_BYTES} bytes).",
        )
    return parse_batch_ndjson_text(p.read_text(encoding="utf-8"))


def write_batch_csv(result: BatchResult, path: str | Path) -> None:
    """Write batch output rows deterministically to CSV."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "row_index",
        "identifier",
        "status",
        "clean_price",
        "accrued_interest",
        "dirty_price",
        "clean_price_rounded",
        "yield_value",
        "macaulay_duration",
        "modified_duration",
        "convexity",
        "dv01_per_100_face",
        "solver_method",
        "solver_iterations",
        "curve_hash",
        "error_code",
        "error_message",
    ]
    with p.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in result.results:
            err = r.error or {}
            writer.writerow(
                {
                    "row_index": r.row_index,
                    "identifier": r.identifier,
                    "status": r.status,
                    "clean_price": "" if r.clean_price is None else f"{r.clean_price:.12g}",
                    "accrued_interest": "" if r.accrued_interest is None else f"{r.accrued_interest:.12g}",
                    "dirty_price": "" if r.dirty_price is None else f"{r.dirty_price:.12g}",
                    "clean_price_rounded": "" if r.clean_price_rounded is None else f"{r.clean_price_rounded:.4f}",
                    "yield_value": "" if r.yield_value is None else f"{r.yield_value:.12g}",
                    "macaulay_duration": "" if r.macaulay_duration is None else f"{r.macaulay_duration:.12g}",
                    "modified_duration": "" if r.modified_duration is None else f"{r.modified_duration:.12g}",
                    "convexity": "" if r.convexity is None else f"{r.convexity:.12g}",
                    "dv01_per_100_face": "" if r.dv01_per_100_face is None else f"{r.dv01_per_100_face:.12g}",
                    "solver_method": r.solver_method or "",
                    "solver_iterations": "" if r.solver_iterations is None else r.solver_iterations,
                    "curve_hash": r.curve_hash or "",
                    "error_code": err.get("code", ""),
                    "error_message": err.get("message", ""),
                }
            )


def write_batch_ndjson(result: BatchResult, path: str | Path) -> None:
    """Write batch output rows deterministically to NDJSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as handle:
        for r in result.results:
            handle.write(json.dumps(asdict(r), sort_keys=True) + "\n")


def _add_months_date(d: date, months: int) -> date:
    total = (d.year * 12 + (d.month - 1)) + months
    y, m0 = divmod(total, 12)
    m = m0 + 1
    day = min(d.day, std_calendar.monthrange(y, m)[1])
    return date(y, m, day)


def generate_sample_bonds(
    n_bonds: int = 1000,
    seed: int = DEFAULT_SAMPLE_SEED,
    settlement_date: date = date(2026, 12, 3),
) -> list[BatchBondRequest]:
    """Deterministically generate ``n_bonds`` diverse realistic fixed-income bonds.

    Archetypes covered:
    - Indian corporate fixed-rate (ACT/365F semiannual & annual)
    - Indian G-Sec style (30/360 US & ACT/ACT ICMA semiannual)
    - Zero-coupon discount bonds
    - Step-up coupon bonds
    - Amortizing bonds (including final stubs)
    - Odd short/long first and last stubs
    """
    rng = np.random.default_rng(seed)
    requests: list[BatchBondRequest] = []

    archetypes = (
        "IN_CORP_SEMI",
        "IN_CORP_ANNUAL",
        "GSEC_ICMA",
        "ZERO_COUPON",
        "STEP_UP",
        "AMORTIZING",
        "ODD_STUB",
    )
    probs = (0.30, 0.15, 0.20, 0.10, 0.08, 0.09, 0.08)
    chosen_types = rng.choice(archetypes, size=n_bonds, p=probs)

    for i in range(n_bonds):
        arch = str(chosen_types[i])
        issue_offset = int(rng.integers(30, 1400))
        issue = settlement_date - timedelta(days=issue_offset)
        tenor_months = int(rng.choice([12, 24, 36, 60, 84, 120, 180]))
        maturity = _add_months_date(issue, tenor_months)
        if maturity <= settlement_date:
            maturity = _add_months_date(settlement_date, int(rng.choice([12, 24, 36, 60])))

        face = float(rng.choice([100.0, 1000.0]))
        coupon = round(float(rng.uniform(0.055, 0.105)), 4)
        ytm = round(float(np.clip(coupon + rng.normal(0.0, 0.015), 0.02, 0.16)), 5)

        first_cpn: date | None = None
        last_reg: date | None = None
        step_ups: tuple[StepUpCoupon, ...] | None = None
        amort: tuple[AmortizationStep, ...] | None = None

        if arch == "IN_CORP_SEMI":
            dc = DayCountConvention.ACT_365F
            freq = Frequency.SEMI_ANNUAL
            bdc = BusinessDayConvention.MODIFIED_FOLLOWING
        elif arch == "IN_CORP_ANNUAL":
            dc = DayCountConvention.ACT_365F
            freq = Frequency.ANNUAL
            bdc = BusinessDayConvention.MODIFIED_FOLLOWING
        elif arch == "GSEC_ICMA":
            dc = DayCountConvention.ACT_ACT_ICMA if i % 2 == 0 else DayCountConvention.THIRTY_360_US
            freq = Frequency.SEMI_ANNUAL
            bdc = BusinessDayConvention.FOLLOWING
        elif arch == "ZERO_COUPON":
            dc = DayCountConvention.ACT_365F
            freq = Frequency.SEMI_ANNUAL
            bdc = BusinessDayConvention.MODIFIED_FOLLOWING
            coupon = 0.0
        elif arch == "STEP_UP":
            dc = DayCountConvention.ACT_365F
            freq = Frequency.SEMI_ANNUAL
            bdc = BusinessDayConvention.MODIFIED_FOLLOWING
            mid_date = _add_months_date(issue, max(6, (tenor_months // 2 // 6) * 6))
            if issue < mid_date < maturity:
                step_ups = (StepUpCoupon(effective_date=mid_date, coupon_rate=round(coupon + 0.0125, 4)),)
        elif arch == "AMORTIZING":
            dc = DayCountConvention.ACT_365F
            freq = Frequency.ANNUAL
            bdc = BusinessDayConvention.MODIFIED_FOLLOWING
            probe = BondTermSheet(
                identifier="PROBE",
                face_value=face,
                coupon_rate=coupon,
                frequency=freq,
                day_count=dc,
                issue_date=issue,
                maturity_date=maturity,
            )
            sched = generate_schedule(probe)
            k = len(sched.periods)
            if k >= 2:
                chunk = round(face / k, 4)
                steps = [
                    AmortizationStep(
                        payment_date=p.accrual_end,
                        principal_amount=(face - chunk * (k - 1)) if idx == k - 1 else chunk,
                    )
                    for idx, p in enumerate(sched.periods)
                ]
                amort = tuple(steps)
        else:  # ODD_STUB
            dc = DayCountConvention.ACT_ACT_ICMA
            freq = Frequency.SEMI_ANNUAL
            bdc = BusinessDayConvention.MODIFIED_FOLLOWING
            fc = _add_months_date(issue, 3)
            if issue < fc < maturity:
                first_cpn = fc
            lr = _add_months_date(maturity, -2)
            if (first_cpn is None or lr >= first_cpn) and issue <= lr < maturity:
                last_reg = lr

        ts = BondTermSheet(
            identifier=f"BE-{arch[:4]}-{i + 1:06d}",
            currency="INR",
            face_value=face,
            coupon_rate=coupon,
            frequency=freq,
            day_count=dc,
            issue_date=issue,
            maturity_date=maturity,
            first_coupon_date=first_cpn,
            last_regular_date=last_reg,
            business_day_convention=bdc,
            end_of_month=True,
            step_up_schedule=step_ups,
            amortization_schedule=amort,
        )
        requests.append(
            BatchBondRequest(
                row_index=i,
                term_sheet=ts,
                settlement_date=settlement_date,
                yield_value=ytm,
                compounding=Compounding.PERIODIC,
            )
        )
    return requests


def generate_sample_curve(
    as_of_date: date = date(2026, 12, 3),
    seed: int = DEFAULT_SAMPLE_SEED,
) -> ZeroCurve:
    """Generate a deterministic realistic INR zero-rate curve snapshot."""
    rng = np.random.default_rng(seed)
    tenors = (0.0833, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)
    base_rates = np.array([0.0620, 0.0635, 0.0650, 0.0668, 0.0685, 0.0700, 0.0718, 0.0730, 0.0742, 0.0752, 0.0758, 0.0762])
    jitter = rng.normal(0.0, 0.0002, size=len(tenors))
    rates = tuple(round(float(r), 6) for r in (base_rates + jitter))
    return ZeroCurve(
        name="INR-0312",
        as_of_date=as_of_date,
        tenors=tenors,
        zero_rates=rates,
        interpolation=CurveInterpolation.LINEAR_ZERO,
    )


def generate_demand_history(
    n_obs: int = 120,
    seed: int = DEFAULT_SAMPLE_SEED,
    true_epsilon: float = -1.65,
) -> list[tuple[float, float]]:
    """Generate synthetic seeded RFQ (price, quantity) observations for demand elasticity."""
    rng = np.random.default_rng(seed)
    prices = rng.uniform(92.0, 108.0, size=n_obs)
    noise = rng.normal(0.0, 0.012, size=n_obs)
    log_q = 14.0 + true_epsilon * np.log(prices) + noise
    quantities = np.exp(log_q)
    return [(round(float(p), 4), round(float(q), 2)) for p, q in zip(prices, quantities)]


def write_sample_datasets(data_dir: str | Path = "data", seed: int = DEFAULT_SAMPLE_SEED) -> dict[str, Path]:
    """Write ``sample_bonds.csv``, ``curve_2026-12-03.csv``, and ``demand_history.csv`` into ``data_dir``."""
    out = Path(data_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. sample_bonds.csv (1,000 bonds)
    bonds_path = out / "sample_bonds.csv"
    bonds = generate_sample_bonds(n_bonds=1000, seed=seed, settlement_date=date(2026, 12, 3))
    fieldnames = [
        "identifier",
        "currency",
        "face_value",
        "coupon_rate",
        "frequency",
        "day_count",
        "issue_date",
        "maturity_date",
        "first_coupon_date",
        "last_regular_date",
        "business_day_convention",
        "end_of_month",
        "redemption_percent",
        "settlement_date",
        "yield_value",
        "compounding",
        "step_up_json",
        "amortization_json",
    ]
    with bonds_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for req in bonds:
            assert isinstance(req.term_sheet, BondTermSheet)
            ts = req.term_sheet
            step_json = (
                json.dumps(
                    [{"effective_date": s.effective_date.isoformat(), "coupon_rate": s.coupon_rate} for s in ts.step_up_schedule]
                )
                if ts.step_up_schedule
                else ""
            )
            amort_json = (
                json.dumps(
                    [{"payment_date": a.payment_date.isoformat(), "principal_amount": a.principal_amount} for a in ts.amortization_schedule]
                )
                if ts.amortization_schedule
                else ""
            )
            writer.writerow(
                {
                    "identifier": ts.identifier,
                    "currency": ts.currency,
                    "face_value": ts.face_value,
                    "coupon_rate": ts.coupon_rate,
                    "frequency": ts.frequency.value,
                    "day_count": ts.day_count.value,
                    "issue_date": ts.issue_date.isoformat(),
                    "maturity_date": ts.maturity_date.isoformat(),
                    "first_coupon_date": ts.first_coupon_date.isoformat() if ts.first_coupon_date else "",
                    "last_regular_date": ts.last_regular_date.isoformat() if ts.last_regular_date else "",
                    "business_day_convention": ts.business_day_convention.value,
                    "end_of_month": str(ts.end_of_month).lower(),
                    "redemption_percent": ts.redemption_percent,
                    "settlement_date": req.settlement_date.isoformat() if isinstance(req.settlement_date, date) else req.settlement_date,
                    "yield_value": req.yield_value,
                    "compounding": req.compounding.value if hasattr(req.compounding, "value") else req.compounding,
                    "step_up_json": step_json,
                    "amortization_json": amort_json,
                }
            )

    # 2. curve_2026-12-03.csv
    curve_path = out / "curve_2026-12-03.csv"
    curve = generate_sample_curve(as_of_date=date(2026, 12, 3), seed=seed)
    with curve_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["as_of_date", "tenor", "rate"])
        writer.writeheader()
        for t, r in zip(curve.tenors, curve.zero_rates):
            writer.writerow({"as_of_date": curve.as_of_date.isoformat(), "tenor": t, "rate": r})

    # 3. demand_history.csv
    demand_path = out / "demand_history.csv"
    demand = generate_demand_history(n_obs=120, seed=seed)
    with demand_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["price", "quantity"])
        writer.writeheader()
        for p, q in demand:
            writer.writerow({"price": p, "quantity": q})

    return {
        "sample_bonds": bonds_path,
        "curve": curve_path,
        "demand_history": demand_path,
    }
