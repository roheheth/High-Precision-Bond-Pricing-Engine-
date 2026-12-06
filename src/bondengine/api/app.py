"""FastAPI application serving BondEngine REST API and static trading-desk UI."""

from __future__ import annotations

import csv
from functools import lru_cache
import json
import platform
import threading
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from bondengine import __version__
from bondengine.api.schemas import (
    BatchJsonRequestSchema,
    CurvePayloadSchema,
    DemandElasticityRequestSchema,
    PriceRequestSchema,
    PriceYieldElasticityRequestSchema,
    RiskRequestSchema,
    ScheduleRequestSchema,
    TermSheetPayloadSchema,
    YieldRequestSchema,
    ZSpreadRequestSchema,
)
from bondengine.api.verifier import run_invariant_suite
from bondengine.batch.engine import BatchBondRequest, run_batch
from bondengine.batch.io import (
    _row_dict_to_request,
    generate_sample_curve,
    load_batch_csv,
)
from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.schedule import generate_schedule
from bondengine.domain.termsheet import BondTermSheet, _strict_date, parse_term_sheet
from bondengine.elasticity.demand_fit import fit_demand_elasticity
from bondengine.elasticity.price_yield import compute_price_yield_elasticity
from bondengine.pricing.curve import CurveInterpolation, ZeroCurve
from bondengine.pricing.pricer import (
    Compounding,
    PriceResult,
    RoundingMode,
    parse_compounding,
    price_from_curve,
    price_from_yield,
)
from bondengine.pricing.yield_solver import yield_from_price, z_spread
from bondengine.risk.analytics import compute_risk_metrics, estimate_price_change
from bondengine.risk.bump import verify_risk_with_bump

_MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB upload limit
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_STATIC_DIR = _PACKAGE_ROOT / "ui" / "static"
_DATA_DIR = Path("data")
_HEAVY_ENDPOINT_SEM = threading.Semaphore(2)
_400_TRANSPORT_CODES = frozenset(
    {ErrorCode.INVALID_INPUT, ErrorCode.BATCH_SIZE_LIMIT_EXCEEDED}
)
_CSP_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; "
    "img-src 'self' data:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
)

app = FastAPI(
    title="BondEngine",
    version=__version__,
    description="Deterministic high-throughput bond pricing, risk, and elasticity engine.",
)


@app.middleware("http")
async def _security_headers_middleware(request: Request, call_next: Any) -> Any:
    response = await call_next(request)
    response.headers.setdefault("Content-Security-Policy", _CSP_POLICY)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    return response


def _busy_response() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "code": "SERVICE_BUSY",
                "message": "Server is currently saturated with concurrent compute requests.",
                "fix_hint": "Retry after 1 second.",
            }
        },
        headers={"Retry-After": "1"},
    )


@lru_cache(maxsize=16)
def _cached_invariant_suite(seed: int) -> dict[str, Any]:
    return run_invariant_suite(seed=seed)

if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


def _parse_rounding(value: str) -> RoundingMode:
    norm = value.strip().upper()
    if norm in ("ROUND_HALF_UP", "HALF_UP"):
        return RoundingMode.HALF_UP
    if norm in ("ROUND_HALF_EVEN", "HALF_EVEN"):
        return RoundingMode.HALF_EVEN
    raise BondEngineError(
        ErrorCode.INVALID_INPUT,
        f"Unsupported rounding mode: {value!r}.",
        fix_hint="Use 'ROUND_HALF_UP' or 'ROUND_HALF_EVEN'.",
    )


def _to_term_sheet(payload: TermSheetPayloadSchema) -> BondTermSheet:
    return parse_term_sheet(payload.model_dump(exclude_none=True))


def _to_curve(payload: CurvePayloadSchema) -> ZeroCurve:
    return ZeroCurve.from_points(
        points=[(pt.tenor, pt.rate) for pt in payload.points],
        as_of_date=payload.as_of_date,
        name=payload.name,
        interpolation=payload.interpolation,
    )


def _serialize_audit_trail(result: PriceResult) -> list[dict[str, Any]]:
    return [
        {
            "period_index": row.period_index,
            "accrual_start": row.accrual_start.isoformat(),
            "accrual_end": row.accrual_end.isoformat(),
            "payment_date": row.payment_date.isoformat(),
            "day_count_fraction": row.day_count_fraction,
            "coupon_rate": row.coupon_rate,
            "notional_start": row.notional_start,
            "coupon_amount": row.coupon_amount,
            "principal_amount": row.principal_amount,
            "total_amount": row.total_amount,
            "is_stub": row.is_stub,
            "time_in_periods": row.time_in_periods,
            "time_in_years": row.time_in_years,
            "time_basis": row.time_basis,
            "discount_factor": row.discount_factor,
            "present_value": row.present_value,
        }
        for row in result.audit_trail
    ]


@app.exception_handler(BondEngineError)
async def _bondengine_error_handler(_: Request, exc: BondEngineError) -> JSONResponse:
    status_code = 400 if exc.code in _400_TRANSPORT_CODES else 422
    return JSONResponse(status_code=status_code, content={"error": exc.to_dict()})


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    stripped = [{k: v for k, v in err_item.items() if k != "input"} for err_item in exc.errors()]
    safe_errors = json.loads(json.dumps(stripped, default=str))
    err = BondEngineError(
        ErrorCode.INVALID_INPUT,
        f"Request validation error: {safe_errors[0].get('msg', 'invalid payload') if safe_errors else 'invalid payload'}",
        fix_hint="Check request JSON schema, field names, and bounds.",
        details={"validation_errors": safe_errors},
    )
    return JSONResponse(status_code=422, content={"error": err.to_dict()})


@app.get("/", include_in_schema=False)
async def serve_index() -> Any:
    index_path = _STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"status": "ok", "message": "Static UI not found."})
    return FileResponse(str(index_path))


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


@app.post("/price")
def post_price(req: PriceRequestSchema) -> dict[str, Any]:
    ts = _to_term_sheet(req.term_sheet)
    settle = _strict_date(req.settlement_date, "settlement_date")
    rounding = _parse_rounding(req.rounding)

    if req.curve is not None:
        curve = _to_curve(req.curve)
        res = price_from_curve(
            ts,
            settle,
            curve,
            spread=req.spread,
            rounding=rounding,
            price_decimals=req.price_decimals,
            discount_on_payment_date=req.discount_on_payment_date,
            allow_curve_date_mismatch=req.allow_curve_date_mismatch,
            time_basis=req.time_basis,
        )
        risk_payload = None
        if req.include_risk and not (settle == ts.maturity_date):
            try:
                solved = yield_from_price(
                    ts,
                    settle,
                    res.clean_price,
                    is_clean=True,
                    compounding=req.compounding,
                    discount_on_payment_date=req.discount_on_payment_date,
                    yield_time_basis=req.yield_time_basis,
                )
                risk = compute_risk_metrics(
                    ts,
                    settle,
                    solved.yield_value,
                    compounding=req.compounding,
                    discount_on_payment_date=req.discount_on_payment_date,
                    yield_time_basis=req.yield_time_basis,
                )
                risk_payload = {
                    "implied_yield": solved.yield_value,
                    "macaulay_duration": risk.macaulay_duration,
                    "modified_duration": risk.modified_duration,
                    "convexity": risk.convexity,
                    "dv01_per_100_face": risk.dv01_per_100_face,
                }
            except BondEngineError:
                risk_payload = None
        return {
            "term_sheet_id": res.term_sheet_id,
            "settlement_date": res.settlement_date.isoformat(),
            "clean_price": res.clean_price,
            "accrued_interest": res.accrued_interest,
            "dirty_price": res.dirty_price,
            "clean_price_rounded": res.clean_price_rounded,
            "accrued_interest_rounded": res.accrued_interest_rounded,
            "dirty_price_rounded": res.dirty_price_rounded,
            "compounding": res.compounding,
            "curve_hash": res.curve_hash,
            "time_basis": res.time_basis,
            "risk": risk_payload,
            "audit_trail": _serialize_audit_trail(res),
        }

    if req.yield_value is None:
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            "Either yield_value or curve must be supplied to /price.",
            fix_hint="Provide yield_value (decimal, e.g. 0.0861) or a curve object.",
        )

    comp = parse_compounding(req.compounding)
    res = price_from_yield(
        ts,
        settle,
        req.yield_value,
        compounding=comp,
        rounding=rounding,
        price_decimals=req.price_decimals,
        discount_on_payment_date=req.discount_on_payment_date,
        yield_time_basis=req.yield_time_basis,
    )
    risk_payload = None
    if req.include_risk and settle < ts.maturity_date:
        risk = compute_risk_metrics(
            ts,
            settle,
            req.yield_value,
            compounding=comp,
            discount_on_payment_date=req.discount_on_payment_date,
            yield_time_basis=req.yield_time_basis,
        )
        risk_payload = {
            "macaulay_duration": risk.macaulay_duration,
            "modified_duration": risk.modified_duration,
            "convexity": risk.convexity,
            "dv01_per_100_face": risk.dv01_per_100_face,
        }

    # Generate small price-vs-yield curve for Screen 1 chart
    py_curve = []
    if settle < ts.maturity_date:
        y_center = req.yield_value
        for offset in (-0.03, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.03):
            y_pt = y_center + offset
            if (comp == Compounding.PERIODIC and y_pt <= -ts.frequency.value) or (
                comp == Compounding.ANNUAL and y_pt <= -1.0
            ):
                continue
            p_pt = price_from_yield(
                ts,
                settle,
                y_pt,
                compounding=comp,
                discount_on_payment_date=req.discount_on_payment_date,
                yield_time_basis=req.yield_time_basis,
            )
            py_curve.append({"yield_value": y_pt, "clean_price": p_pt.clean_price, "dirty_price": p_pt.dirty_price})

    return {
        "term_sheet_id": res.term_sheet_id,
        "settlement_date": res.settlement_date.isoformat(),
        "yield_value": req.yield_value,
        "clean_price": res.clean_price,
        "accrued_interest": res.accrued_interest,
        "dirty_price": res.dirty_price,
        "clean_price_rounded": res.clean_price_rounded,
        "accrued_interest_rounded": res.accrued_interest_rounded,
        "dirty_price_rounded": res.dirty_price_rounded,
        "compounding": res.compounding,
        "curve_hash": res.curve_hash,
        "risk": risk_payload,
        "price_yield_curve": py_curve,
        "audit_trail": _serialize_audit_trail(res),
    }


@app.post("/yield")
def post_yield(req: YieldRequestSchema) -> dict[str, Any]:
    ts = _to_term_sheet(req.term_sheet)
    settle = _strict_date(req.settlement_date, "settlement_date")
    comp = parse_compounding(req.compounding)
    rounding = _parse_rounding(req.rounding)

    solved = yield_from_price(
        ts,
        settle,
        req.price,
        is_clean=req.is_clean,
        compounding=comp,
        discount_on_payment_date=req.discount_on_payment_date,
        yield_time_basis=req.yield_time_basis,
    )
    priced = price_from_yield(
        ts,
        settle,
        solved.yield_value,
        compounding=comp,
        rounding=rounding,
        price_decimals=req.price_decimals,
        discount_on_payment_date=req.discount_on_payment_date,
        yield_time_basis=req.yield_time_basis,
    )
    risk = compute_risk_metrics(
        ts,
        settle,
        solved.yield_value,
        compounding=comp,
        discount_on_payment_date=req.discount_on_payment_date,
        yield_time_basis=req.yield_time_basis,
    )

    py_curve = []
    for offset in (-0.03, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.03):
        y_pt = solved.yield_value + offset
        if (comp == Compounding.PERIODIC and y_pt <= -ts.frequency.value) or (
            comp == Compounding.ANNUAL and y_pt <= -1.0
        ):
            continue
        p_pt = price_from_yield(
            ts,
            settle,
            y_pt,
            compounding=comp,
            discount_on_payment_date=req.discount_on_payment_date,
            yield_time_basis=req.yield_time_basis,
        )
        py_curve.append({"yield_value": y_pt, "clean_price": p_pt.clean_price, "dirty_price": p_pt.dirty_price})

    return {
        "term_sheet_id": priced.term_sheet_id,
        "settlement_date": priced.settlement_date.isoformat(),
        "yield_value": solved.yield_value,
        "iterations": solved.iterations,
        "method": solved.method,
        "residual": solved.residual,
        "clean_price": priced.clean_price,
        "accrued_interest": priced.accrued_interest,
        "dirty_price": priced.dirty_price,
        "clean_price_rounded": priced.clean_price_rounded,
        "accrued_interest_rounded": priced.accrued_interest_rounded,
        "dirty_price_rounded": priced.dirty_price_rounded,
        "compounding": priced.compounding,
        "risk": {
            "macaulay_duration": risk.macaulay_duration,
            "modified_duration": risk.modified_duration,
            "convexity": risk.convexity,
            "dv01_per_100_face": risk.dv01_per_100_face,
        },
        "price_yield_curve": py_curve,
        "audit_trail": _serialize_audit_trail(priced),
    }


@app.post("/schedule")
def post_schedule(req: ScheduleRequestSchema) -> dict[str, Any]:
    ts = _to_term_sheet(req.term_sheet)
    sched = generate_schedule(ts)
    return {
        "term_sheet_id": sched.term_sheet_id,
        "has_stubs": sched.has_stubs,
        "unadjusted_dates": [d.isoformat() for d in sched.unadjusted_dates],
        "payment_dates": [d.isoformat() for d in sched.payment_dates],
        "periods": [
            {
                "index": p.index,
                "accrual_start": p.accrual_start.isoformat(),
                "accrual_end": p.accrual_end.isoformat(),
                "payment_date": p.payment_date.isoformat(),
                "coupon_rate": p.coupon_rate,
                "notional_start": p.notional_start,
                "principal_payment": p.principal_payment,
                "day_count_fraction": p.day_count_fraction,
                "is_stub": p.is_stub,
                "stub_type": p.stub_type,
                "ref_start": p.ref_start.isoformat(),
                "ref_end": p.ref_end.isoformat(),
            }
            for p in sched.periods
        ],
    }


@app.post("/risk")
def post_risk(req: RiskRequestSchema) -> dict[str, Any]:
    ts = _to_term_sheet(req.term_sheet)
    settle = _strict_date(req.settlement_date, "settlement_date")
    comp = parse_compounding(req.compounding)

    cmp = verify_risk_with_bump(
        ts,
        settle,
        req.yield_value,
        compounding=comp,
        bump_bp=req.bump_bp,
        discount_on_payment_date=req.discount_on_payment_date,
        yield_time_basis=req.yield_time_basis,
    )
    shock_est = estimate_price_change(cmp.analytic, req.shock_bp)
    exact_shocked = price_from_yield(
        ts,
        settle,
        req.yield_value + shock_est.dy,
        compounding=comp,
        discount_on_payment_date=req.discount_on_payment_date,
        yield_time_basis=req.yield_time_basis,
    )
    py_elast = compute_price_yield_elasticity(
        ts,
        settle,
        req.yield_value,
        compounding=comp,
        discount_on_payment_date=req.discount_on_payment_date,
        yield_time_basis=req.yield_time_basis,
    )

    return {
        "term_sheet_id": cmp.analytic.term_sheet_id,
        "settlement_date": cmp.analytic.settlement_date.isoformat(),
        "yield_value": cmp.analytic.yield_value,
        "compounding": cmp.analytic.compounding,
        "clean_price": cmp.analytic.clean_price,
        "accrued_interest": cmp.analytic.accrued_interest,
        "dirty_price": cmp.analytic.dirty_price,
        "analytic": {
            "macaulay_duration": cmp.analytic.macaulay_duration,
            "modified_duration": cmp.analytic.modified_duration,
            "convexity": cmp.analytic.convexity,
            "dv01_per_100_face": cmp.analytic.dv01_per_100_face,
            "dv01_actual": cmp.analytic.dv01_actual,
        },
        "bump": {
            "bump_bp": cmp.bump_bp,
            "modified_duration": cmp.bump_modified_duration,
            "convexity": cmp.bump_convexity,
            "dv01_per_100_face": cmp.bump_dv01_per_100_face,
            "mod_dur_abs_diff": cmp.mod_dur_abs_diff,
            "convexity_abs_diff": cmp.convexity_abs_diff,
            "dv01_abs_diff": cmp.dv01_abs_diff,
            "passed": cmp.passed,
        },
        "shock_estimate": {
            "shock_bp": shock_est.shock_bp,
            "exact_dirty_price": exact_shocked.dirty_price,
            "exact_change": exact_shocked.dirty_price - cmp.analytic.dirty_price,
            "duration_only_change": shock_est.duration_only_change,
            "duration_convexity_change": shock_est.duration_convexity_change,
        },
        "shock_curve": [asdict(pt) for pt in py_elast.shock_curve],
    }


@app.post("/elasticity/price-yield")
def post_elasticity_price_yield(req: PriceYieldElasticityRequestSchema) -> dict[str, Any]:
    ts = _to_term_sheet(req.term_sheet)
    settle = _strict_date(req.settlement_date, "settlement_date")
    res = compute_price_yield_elasticity(
        ts,
        settle,
        req.yield_value,
        compounding=req.compounding,
        discount_on_payment_date=req.discount_on_payment_date,
        yield_time_basis=req.yield_time_basis,
    )
    return {
        "term_sheet_id": res.risk.term_sheet_id,
        "settlement_date": res.risk.settlement_date.isoformat(),
        "yield_value": res.risk.yield_value,
        "elasticity": res.elasticity,
        "modified_duration": res.risk.modified_duration,
        "convexity": res.risk.convexity,
        "dv01_per_100_face": res.risk.dv01_per_100_face,
        "shock_curve": [asdict(pt) for pt in res.shock_curve],
    }


@app.post("/elasticity/demand")
def post_elasticity_demand(req: DemandElasticityRequestSchema) -> Any:
    if not _HEAVY_ENDPOINT_SEM.acquire(blocking=False):
        return _busy_response()
    try:
        fit = fit_demand_elasticity(
            req.prices,
            req.quantities,
            seed=req.seed,
            n_bootstrap=req.n_bootstrap,
            ci_level=req.ci_level,
        )
    finally:
        _HEAVY_ENDPOINT_SEM.release()
    return {
        "n_observations": fit.n_observations,
        "intercept_a": fit.intercept_a,
        "epsilon": fit.epsilon,
        "r_squared": fit.r_squared,
        "ci_level": fit.ci_level,
        "ci_low": fit.ci_low,
        "ci_high": fit.ci_high,
        "seed": fit.seed,
        "n_bootstrap": fit.n_bootstrap,
        "regime": fit.regime,
        "suggested_price_band": list(fit.suggested_price_band),
        "recommendation_rationale": fit.recommendation_rationale,
        "assumptions": list(fit.assumptions),
        "points": [{"price": p, "quantity": q} for p, q in zip(req.prices, req.quantities)],
    }


@app.post("/zspread")
def post_zspread(req: ZSpreadRequestSchema) -> dict[str, Any]:
    ts = _to_term_sheet(req.term_sheet)
    settle = _strict_date(req.settlement_date, "settlement_date")
    curve = _to_curve(req.curve)
    res = z_spread(
        ts,
        settle,
        req.price,
        curve,
        is_clean=req.is_clean,
        discount_on_payment_date=req.discount_on_payment_date,
        allow_curve_date_mismatch=req.allow_curve_date_mismatch,
        time_basis=req.time_basis,
    )
    return {
        "z_spread": res.z_spread,
        "z_spread_bps": res.z_spread * 10000.0,
        "iterations": res.iterations,
        "method": res.method,
        "residual": res.residual,
        "curve_hash": res.curve_hash,
    }


@app.post("/batch")
async def post_batch(
    request: Request,
    file: UploadFile | None = File(default=None),
    curve_json: str | None = Form(default=None),
    allow_curve_date_mismatch: bool = Form(default=False),
    time_basis: str = Form(default="period_count"),
) -> Any:
    content_type = request.headers.get("content-type", "")
    curve: ZeroCurve | None = None
    allow_mismatch = allow_curve_date_mismatch
    resolved_time_basis = time_basis
    upload_text: str | None = None
    upload_filename = ""
    json_items: list[Any] | None = None

    if file is not None:
        raw_bytes = await file.read(_MAX_UPLOAD_BYTES + 1)
        if len(raw_bytes) > _MAX_UPLOAD_BYTES:
            raise BondEngineError(
                ErrorCode.BATCH_SIZE_LIMIT_EXCEEDED,
                f"Uploaded batch file exceeds {_MAX_UPLOAD_BYTES} bytes.",
            )
        try:
            upload_text = raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise BondEngineError(
                ErrorCode.INVALID_INPUT,
                f"Uploaded batch file is not valid UTF-8 text: {exc}",
                fix_hint="Encode batch CSV/NDJSON files as UTF-8.",
            ) from exc
        upload_filename = (file.filename or "").lower()
        if curve_json and curve_json.strip():
            curve = ZeroCurve.from_json(curve_json)
    elif "application/json" in content_type:
        body = await request.body()
        if len(body) > _MAX_UPLOAD_BYTES:
            raise BondEngineError(ErrorCode.BATCH_SIZE_LIMIT_EXCEEDED, "JSON batch body exceeds size limit.")
        try:
            payload = BatchJsonRequestSchema.model_validate_json(body)
        except ValidationError as exc:
            raise BondEngineError(
                ErrorCode.INVALID_INPUT,
                f"Invalid JSON batch payload: {exc.errors()[0].get('msg', 'validation failed')}",
                fix_hint="Send {\"items\": [...]} with valid JSON and at least 1 row.",
                details={"validation_errors": exc.errors(include_input=False)},
            ) from exc
        if payload.curve is not None:
            curve = _to_curve(payload.curve)
        allow_mismatch = payload.allow_curve_date_mismatch
        resolved_time_basis = payload.time_basis
        json_items = payload.items
    else:
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            "Send either application/json or multipart/form-data with a CSV/NDJSON file.",
        )

    def _run_batch_sync() -> Any:
        batch_requests: list[BatchBondRequest] = []
        if upload_text is not None:
            if upload_filename.endswith(".ndjson") or upload_filename.endswith(".jsonl"):
                for idx, line in enumerate(upload_text.splitlines()):
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        batch_requests.append(_row_dict_to_request(idx, json.loads(s)))
                    except BondEngineError as exc:
                        batch_requests.append(
                            BatchBondRequest(
                                row_index=idx,
                                term_sheet={"identifier": f"ROW-{idx}"},
                                settlement_date="",
                                pre_error=exc.to_dict(),
                            )
                        )
                    except Exception as exc:
                        batch_requests.append(
                            BatchBondRequest(
                                row_index=idx,
                                term_sheet={"identifier": f"ROW-{idx}"},
                                settlement_date="",
                                pre_error=BondEngineError(ErrorCode.INVALID_INPUT, str(exc)).to_dict(),
                            )
                        )
            else:
                reader = csv.DictReader(upload_text.splitlines())
                if reader.fieldnames is None:
                    raise BondEngineError(ErrorCode.INVALID_INPUT, "Uploaded CSV file has no header row.")
                for idx, row in enumerate(reader):
                    try:
                        batch_requests.append(_row_dict_to_request(idx, row))
                    except BondEngineError as exc:
                        batch_requests.append(
                            BatchBondRequest(
                                row_index=idx,
                                term_sheet={"identifier": str(row.get("identifier", f"ROW-{idx}"))},
                                settlement_date=str(row.get("settlement_date", "")),
                                pre_error=exc.to_dict(),
                            )
                        )
        elif json_items is not None:
            for idx, item in enumerate(json_items):
                batch_requests.append(
                    BatchBondRequest(
                        row_index=idx,
                        term_sheet=item.term_sheet,
                        settlement_date=item.settlement_date,
                        yield_value=item.yield_value,
                        target_price=item.target_price,
                        is_clean_price=item.is_clean_price,
                        compounding=item.compounding,
                        discount_on_payment_date=item.discount_on_payment_date,
                        yield_time_basis=item.yield_time_basis,
                    )
                )
        return run_batch(
            batch_requests,
            curve=curve,
            allow_curve_date_mismatch=allow_mismatch,
            time_basis=resolved_time_basis,
        )

    if not _HEAVY_ENDPOINT_SEM.acquire(blocking=False):
        return _busy_response()
    try:
        res = await run_in_threadpool(_run_batch_sync)
    finally:
        _HEAVY_ENDPOINT_SEM.release()

    return {
        "total_rows": res.total_rows,
        "succeeded": res.succeeded,
        "failed": res.failed,
        "elapsed_seconds": res.elapsed_seconds,
        "bonds_per_second": res.bonds_per_second,
        "output_hash": res.output_hash,
        "raw_hash": res.raw_hash,
        "results": [asdict(r) for r in res.results],
    }


@app.get("/verify")
def get_verify(seed: int = Query(default=101, ge=0, le=2**32 - 1)) -> Any:
    if not _HEAVY_ENDPOINT_SEM.acquire(blocking=False):
        return _busy_response()
    try:
        return dict(_cached_invariant_suite(seed))
    finally:
        _HEAVY_ENDPOINT_SEM.release()


@app.get("/samples/curve")
def get_sample_curve(interpolation: str = "linear_zero") -> dict[str, Any]:
    curve_path = _DATA_DIR / "curve_2026-12-03.csv"
    if curve_path.exists():
        curve = ZeroCurve.from_csv(curve_path, name="INR-0312", interpolation=interpolation)
    else:
        curve = generate_sample_curve().with_interpolation(interpolation)

    grid_tenors = [round(t, 4) for t in sorted(set(list(curve.tenors) + [0.75, 1.5, 4.0, 12.0, 25.0]))]
    return {
        "name": curve.name,
        "as_of_date": curve.as_of_date.isoformat(),
        "interpolation": curve.interpolation.value,
        "content_hash": curve.content_hash,
        "short_hash": curve.short_hash,
        "points": [{"tenor": t, "rate": r, "discount_factor": curve.discount_factor(t)} for t, r in zip(curve.tenors, curve.zero_rates)],
        "evaluated_grid": [
            {"tenor": t, "rate": curve.zero_rate(t), "discount_factor": curve.discount_factor(t)}
            for t in grid_tenors
        ],
    }


@app.get("/samples/demand")
def get_sample_demand(seed: int = Query(default=42, ge=0, le=2**32 - 1)) -> dict[str, Any]:
    demand_path = _DATA_DIR / "demand_history.csv"
    prices: list[float] = []
    quantities: list[float] = []
    if demand_path.exists():
        with demand_path.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                prices.append(float(row["price"]))
                quantities.append(float(row["quantity"]))
    else:
        from bondengine.batch.io import generate_demand_history

        pts = generate_demand_history()
        prices = [p for p, _ in pts]
        quantities = [q for _, q in pts]

    fit = fit_demand_elasticity(prices, quantities, seed=seed)
    return {
        "n_observations": fit.n_observations,
        "intercept_a": fit.intercept_a,
        "epsilon": fit.epsilon,
        "r_squared": fit.r_squared,
        "ci_level": fit.ci_level,
        "ci_low": fit.ci_low,
        "ci_high": fit.ci_high,
        "seed": fit.seed,
        "n_bootstrap": fit.n_bootstrap,
        "regime": fit.regime,
        "suggested_price_band": list(fit.suggested_price_band),
        "recommendation_rationale": fit.recommendation_rationale,
        "assumptions": list(fit.assumptions),
        "points": [{"price": p, "quantity": q} for p, q in zip(prices, quantities)],
    }


@app.get("/samples/bonds")
def get_sample_bonds(limit: int = Query(default=25, ge=1, le=1000)) -> dict[str, Any]:
    """Return curated preset bonds plus top rows from data/sample_bonds.csv."""
    presets: list[dict[str, Any]] = [
        {
            "label": "INR Corp 8.25% 2031 (ACT/365F Semi)",
            "settlement_date": "2026-12-03",
            "yield_value": 0.0861,
            "term_sheet": {
                "identifier": "INE001A07001",
                "currency": "INR",
                "face_value": 100.0,
                "coupon_rate": 0.0825,
                "frequency": 2,
                "day_count": "ACT/365F",
                "issue_date": "2024-01-15",
                "maturity_date": "2031-01-15",
                "business_day_convention": "Modified Following",
                "end_of_month": True,
            },
        },
        {
            "label": "GOI G-Sec 7.18% 2033 (30/360 US Semi)",
            "settlement_date": "2026-12-03",
            "yield_value": 0.0705,
            "term_sheet": {
                "identifier": "IN0020230085",
                "currency": "INR",
                "face_value": 100.0,
                "coupon_rate": 0.0718,
                "frequency": 2,
                "day_count": "30/360 US",
                "issue_date": "2023-08-14",
                "maturity_date": "2033-08-14",
                "business_day_convention": "Following",
                "end_of_month": True,
            },
        },
        {
            "label": "Zero-Coupon Discount 2030 (ACT/365F)",
            "settlement_date": "2026-12-03",
            "yield_value": 0.0740,
            "term_sheet": {
                "identifier": "ZERO-2030",
                "currency": "INR",
                "face_value": 100.0,
                "coupon_rate": 0.0,
                "frequency": 2,
                "day_count": "ACT/365F",
                "issue_date": "2025-01-15",
                "maturity_date": "2030-01-15",
                "business_day_convention": "Modified Following",
                "end_of_month": True,
            },
        },
        {
            "label": "ICMA Stubbed Bond (Long First + Short Last)",
            "settlement_date": "2026-12-03",
            "yield_value": 0.0810,
            "term_sheet": {
                "identifier": "STUB-ICMA-01",
                "currency": "INR",
                "face_value": 100.0,
                "coupon_rate": 0.0800,
                "frequency": 2,
                "day_count": "ACT/ACT ICMA",
                "issue_date": "2025-11-01",
                "first_coupon_date": "2026-06-30",
                "last_regular_date": "2029-12-31",
                "maturity_date": "2030-03-15",
                "business_day_convention": "Modified Following",
                "end_of_month": True,
            },
        },
    ]

    sample_path = _DATA_DIR / "sample_bonds.csv"
    rows: list[dict[str, Any]] = []
    if sample_path.exists():
        reqs = load_batch_csv(sample_path)[: max(1, min(limit, 100))]
        for r in reqs:
            ts_dict = r.term_sheet if isinstance(r.term_sheet, dict) else {}
            rows.append(
                {
                    "label": f"{ts_dict.get('identifier')} ({ts_dict.get('day_count')})",
                    "settlement_date": str(r.settlement_date),
                    "yield_value": r.yield_value,
                    "term_sheet": ts_dict,
                }
            )
    return {"presets": presets, "sample_rows": rows}
