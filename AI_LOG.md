# AI Audit Log — BondEngine

This log records genuine AI mistakes encountered, diagnosed, and fixed during development, verified against code and regression tests.

## 1. Catastrophic Cancellation Near y = 0 in Discount Factor Math
- **Phase / Date:** Phase 7 (Hardening) — 2026-12-03
- **Symptom:** For a 100-year bond (`face_value=1,000,000`) at tiny yield `y = 1e-14`, `price_from_yield` differed from the 50-digit `Decimal` oracle by `7.45e-8`, violating the `1e-9` parity requirement.
- **Root Cause Diagnosis:** `discount_factor_from_yield` in `src/bondengine/pricing/pricer.py` (and `_vectorized_yield_dfs` in `src/bondengine/batch/engine.py`) computed `math.log(1.0 + y / frequency)`. Adding `1.0 + 5e-15` in IEEE-754 `float64` rounds away ~10% of the small yield term before taking `log`, and the 200-period exponent amplifies that error.
- **Fix & Regression Test:** Replaced `math.log(1.0 + x)` with `math.log1p(x)` (and `np.log1p` in the vectorized batch path). Added `test_defect_log1p_precision_near_zero_yield_huge_face` in `tests/unit/test_hardening_regressions.py` (failed before fix, passed after).

## 2. `Decimal.quantize` Crash on Huge Prices & `-0.0` Leakage
- **Phase / Date:** Phase 7 (Hardening) — 2026-12-03
- **Symptom:** `round_price(9.98e226, 4)` raised `decimal.InvalidOperation` on extreme negative-yield 100-year bonds, and `round_price(-1e-12, 4)` returned `-0.0`.
- **Root Cause Diagnosis:** `Decimal(str(value)).quantize(Decimal("0.0001"))` used Python's default 28-digit `Decimal` precision context, which overflows whenever the integer part exceeds 24 digits, and did not normalize negative zero.
- **Fix & Regression Test:** Added an early guard for `abs(value) >= 1e16` (where `float64` already has no fractional precision), ran `quantize` inside `localcontext(prec=50)`, and normalized `-0.0` to `0.0` in `src/bondengine/pricing/pricer.py`. Verified via `test_defect_round_price_no_negative_zero` and `test_defect_yield_solver_extreme_negative_yield_bracket_overflow`.

## 3. FastAPI `model_dump()` Overwriting Default `HolidayCalendar` with `None`
- **Phase / Date:** Phase 5 (API) — 2026-12-03
- **Symptom:** `POST /price`, `/yield`, `/schedule`, and `/risk` all returned HTTP `400 INVALID_TERM_SHEET` (`holiday_calendar must be a HolidayCalendar or dict, got NoneType`) when `holiday_calendar` was omitted in JSON.
- **Root Cause Diagnosis:** `TermSheetPayloadSchema` declared `holiday_calendar: dict | None = None`, and `_to_term_sheet()` called `payload.model_dump()` without `exclude_none=True`, passing `"holiday_calendar": None` into `parse_term_sheet()` instead of letting `BondTermSheet`'s default factory run.
- **Fix & Regression Test:** Updated `_to_term_sheet` in `src/bondengine/api/app.py` to `payload.model_dump(exclude_none=True)`. Verified with `tests/api/test_api_and_cli.py`.

## 4. Unhandled `500` Error on Malformed JSON in `/batch` (`bytes` in Pydantic Errors)
- **Phase / Date:** Phase 7 (Hardening) — 2026-12-03
- **Symptom:** Sending invalid JSON bytes (`{not valid json`) to `POST /batch` crashed with `TypeError: Object of type bytes is not JSON serializable` instead of returning a typed `400`/`422` error.
- **Root Cause Diagnosis:** `post_batch()` read raw `await request.body()` manually to support both JSON and multipart CSV uploads, bypassing FastAPI's `RequestValidationError` handler. Calling `BatchJsonRequestSchema.model_validate_json(body)` raised `pydantic.ValidationError` containing raw `bytes` (`input_value=b'...'`), which crashed `JSONResponse`.
- **Fix & Regression Test:** Wrapped `model_validate_json(body)` in `try/except ValidationError` using `exc.errors(include_input=False)` and converted it (plus `UnicodeDecodeError` on binary uploads) into typed `BondEngineError(ErrorCode.INVALID_INPUT, ...)`. Verified via `test_defect_batch_malformed_json_and_non_utf8_upload_return_typed_errors`.

## 5. `ValueError` in `RequestValidationError.errors()` Crashing FastAPI Error Handler
- **Phase / Date:** Post-Review Hardening (Task 7c) — 2026-12-06
- **Symptom:** Sending a `50,000 x 5,000` bootstrap request to `POST /elasticity/demand` triggered `TypeError: Object of type ValueError is not JSON serializable` instead of returning HTTP `422`.
- **Root Cause Diagnosis:** Adding `@model_validator(mode="after")` on `DemandElasticityRequestSchema` to enforce `n * n_bootstrap <= 50_000_000` caused Pydantic v2 to attach a live `ValueError` object inside `exc.errors()[0]["ctx"]["error"]`. In addition, `RequestValidationError.errors()` does not accept Pydantic's `include_input=False` keyword argument. Passing `exc.errors()` directly to `JSONResponse` crashed JSON serialization.
- **Fix & Regression Test:** Stripped `"input"` entries and normalized error payloads via `json.loads(json.dumps(stripped, default=str))` in `_validation_error_handler` (`src/bondengine/api/app.py`). Verified by `test_7c_bootstrap_matrix_cap_422_and_chunked_rss_under_300mb` in `tests/unit/test_security_and_robustness.py`.

## 6. Amortizing Bond Notional Reduction Ignored `redemption_percent != 100`
- **Phase / Date:** Post-Review Hardening (Task 9a) — 2026-12-06
- **Symptom:** On an amortizing bond redeeming at `105%` or `95%`, paying `principal_amount` summed to `face_value * (redemption_percent / 100.0)` reduced `remaining_notional` by raw `principal_amount` instead of par-equivalent `principal_amount / (redemption_percent / 100.0)`, mis-scaling subsequent coupons (or exhausting remaining notional early on `>100%` redemptions).
- **Root Cause Diagnosis:** `BondTermSheet._validate_cross_fields` correctly required amortization cash flows to sum to `face_value * (redemption_percent / 100.0)`, while `schedule.py` and `_extract_bond_cf_arrays` both computed `remaining_notional = max(0.0, remaining_notional - principal_pay)`.
- **Fix & Regression Test:** Scaled notional reduction by `principal_pay / (redemption_percent / 100.0)` in both `src/bondengine/domain/schedule.py` and `src/bondengine/batch/engine.py` (`_extract_bond_cf_arrays`, covering both past and future periods). Verified against the `Decimal` oracle and Hypothesis parity suite in `tests/unit/test_task9_fixes.py` and `tests/property/test_batch_parity_property.py`.

## 7. Full Audit Hardening Pass (Issues 1–7)
- **Phase / Date:** Final Correctness & Verification Audit — 2026-12-06
- **Fixes Applied & Verified:**
  1. **Cash paid vs. principal retired (`Issue 1`):** Added `principal_retired` alongside `principal_payment`/`principal_amount` in `schedule.py` and `cashflows.py` so premium/discount redemptions (`redemption_percent != 100`) accrue coupons strictly on remaining par principal.
  2. **Relative solver tolerance (`Issue 2`):** Replaced fixed `1e-12` price tolerance (and premature `tol * max(1, target_dirty)` on small faces) with `compute_price_tolerance` (`1e-15 + 0.1 * rel_tol * max(|target_dirty|, |notional|)`) in `yield_solver.py` and `_vectorized_newton_yields`, tested across face `{1e-3 .. 1e15}`.
  3. **NDJSON malformed row isolation (`Issue 3`):** Added `parse_batch_ndjson_text` and `parse_batch_csv_text` in `batch/io.py` so empty lines, JSON scalars (`42`), JSON arrays, and `JSONDecodeError` (with line/column) surface as distinct row parse errors rather than downstream `"Field required"` or silent skips.
  4. **Truly independent 50-digit Decimal oracle (`Issue 4`):** Rewrote `src/bondengine/oracle/decimal_pricer.py` with independent date stepping, calendars, and all 6 day counts (removing all imports from `schedule`, `daycount`, `calendar`, and `cashflows`) and cross-checked a 96-case systematic grid plus 60 randomized bonds (`0` disagreements).
  5. **Expanded `/verify` scope (`Issue 5`):** Extended `verifier.py` to test all 6 day counts on coupon dates (`inv3`), `principal_retired` & redemption cash conservation (`inv8`), all 4 BDCs + holiday calendars (`inv9`), and premium/discount amortization + all stub types.
  6. **Unified schedule/cashflow extraction (`Issue 6`):** Eliminated ~250 lines of duplicated schedule logic in `batch/engine.py` by delegating `_extract_bond_cf_arrays` directly to public `generate_schedule` + `build_cash_flows`, and promoted cross-module `_`-prefixed imports to public symbols.
  7. **Statistically honest demand elasticity (`Issue 7`):** Classified `regime` strictly from bootstrap CIs (`inconclusive` when straddling `-1.0` or `0.0`), warned on `n < 30`, exposed `estimator`/`limitations`, labeled synthetic sample datasets (`is_synthetic`), and replaced sample-quartile bands with a `1 + epsilon` formula anchored to engine `reference_price` (`bond` or illustrative sample median).
