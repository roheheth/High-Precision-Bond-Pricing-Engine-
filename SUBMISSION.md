**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Rohith Elindram  
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCT0100  
**GitHub Repository Link:** https://github.com/roheheth/High-Precision-Bond-Pricing-Engine-  
**Target Commit Hash:** <fill after final commit>

## 1. Problem Definition
BondEngine is a deterministic, high-throughput fixed-income pricing, risk, and elasticity engine. Given an immutable bond term sheet, a settlement date, and either a yield or a zero curve, it computes unadjusted accrual schedules, calendar-adjusted payment dates, accrued interest, clean/dirty price, YTM, Z-spread, analytical risk measures, a cash-flow PV audit trail, and price-yield/demand elasticity.

## 2. Solution Approach with Use Cases
- **Trader / Desk:** Enter or load sample bonds, toggle Price vs. Yield solving, inspect cash flows, and shock yields `-300` to `+300 bp`.
- **Risk / Ops:** Upload CSV/NDJSON portfolios (`100k+` bonds) for vectorized revaluation against a curve snapshot with per-row error isolation and SHA-256 output hashing.
- **Pricing Analyst:** Compute price-yield elasticity (`-ModDur * y`) and fit log-log RFQ demand curves (`log Q = a + epsilon * log P`) with seeded bootstrap confidence intervals and revenue-maximizing price bands.
- **Evaluator:** Run `make run` or `docker build && docker run` to execute all 67 tests, sample batch, benchmark, 13-invariant check, and web UI.

**Key Trade-Off:** Hot-path math uses `float64` NumPy while a 50-digit `Decimal` oracle proves parity (`< 1e-9`), giving ~50x higher speed than `Decimal` everywhere without sacrificing precision.

**Conventions:** Default yield discounting uses `yield_time_basis="period_count"` (Street/ISMA), accumulating coupon periods; setting `yield_time_basis="day_count"` uses `year_fraction(settle, accrual_end)` under the bond's day count (`ACT/ACT ICMA` stays period-count by definition), matching QuantLib `cleanPrice` (`< 1e-8`). Optional `discount_on_payment_date=True` discounts on business-day-adjusted payment dates (keeping accrual unadjusted), and curve pricing validates `settlement_date == curve.as_of_date` (`period_count` default, `act365f` alternative).

## 3. User Interface Design
A zero-CDN vanilla HTML/CSS/JS UI served by FastAPI using locally vendored `Chart.js v4.4.7`, dark/light tokens, right-aligned tabular monospace numerics, focus rings, and icon+text pass/fail badges across 7 screens: **Pricer**, **Cash-Flow Audit**, **Risk & Sensitivity** (shock slider + bump table), **Batch** (drag-and-drop CSV + virtualized table), **Elasticity**, **Curve** (rates/DFs + Z-spread), and **Verification Dashboard** (`GET /verify`).

## 4. System Architecture & Technical Approach
- **Domain (`domain/`):** Pure `daycount.py` (`ACT/365F`, `ACT/360`, `30/360 US` ISDA §4.16(f), `30E/360`, `ACT/ACT ISDA`, `ACT/ACT ICMA` stub reference periods), `calendar.py` (`Following`, `Modified Following`, `Preceding`, `Unadjusted`), strict Pydantic v2 `BondTermSheet`, and backward `schedule.py` (step-ups, amortization, EOM, stubs).
- **Pricing & Risk (`pricing/`, `risk/`, `oracle/`):** `pricer.py` supports periodic/annual/continuous compounding with `log1p` stability; `yield_solver.py` pairs Newton-Raphson with Brent fallback (`tol=1e-12`); `analytics.py` computes analytical Macaulay/Modified duration, convexity, and DV01 verified by central-difference `bump.py`.
- **Vectorized Batch (`batch/`):** Packs future flows into flat 1D CSR NumPy arrays (`cf_amounts`, `cf_t_periods`, `cf_t_years`, `row_starts`) and evaluates prices, risk, curves (`np.interp`), and batched Newton steps via `np.add.reduceat` with zero Python per-cash-flow loops.

## 5. Invariants, Concurrency & Edge Conditions
67 automated tests (unit, ISDA/ICMA golden vectors, Hypothesis properties, API/CLI, hardening regressions) and `GET /verify` prove all 13 PRD invariants: yield round-trip (`< 1e-10`), strict yield monotonicity, par on coupon dates (`100.0`), `dirty = clean + accrued` (`0` on coupon dates), zero-coupon/zero-yield identities, analytic-vs-bump risk parity, principal sum = face, scalar-vs-vector agreement (`< 1e-12`), `float64`-vs-`Decimal` parity (`< 1e-9`), canonical output hash identical across runs, thread counts and NumPy SIMD levels (raw float bits may differ at ~1e-16), batch order/error isolation, and flat-curve parity. Adversarial tests cover 1-day stubs, leap-day issues, 100-year bonds, negative yields (`-1.85`), near-zero yields (`1e-14`), settlement on maturity, and malformed inputs.

## 6. Empirical Benchmarks & Performance Metrics
Measured by `bench/run_bench.py` (`Windows 10 AMD64`, Intel 8-core, `7.84 GB` RAM, `Python 3.11.3`, `NumPy 2.2.6`, seeded synthetic portfolio):
- **Single Price (500 bonds):** `p50=0.1332 ms`, `p95=0.3982 ms`, `p99=0.6044 ms`.
- **Single Yield Solve (500 bonds):** `p50=0.1207 ms`, `p95=0.3852 ms`, `p99=0.5512 ms` (mean `4.63` iters, max `7`, `0` Brent fallbacks).
- **Vector vs. Scalar (1k):** `2.38x` speedup (`0.0706 s` vs `0.1683 s`).
- **Batch Scaling:** `1k` in `0.0540 s` (`18,533/s`); `10k` in `0.7193 s` (`13,903/s`); `100k` in `7.5704 s` (`13,209/s`).
- **Containerized Verification:** `python:3.12.8-slim` Docker image builds from pinned `requirements.lock` and passes `67/67` tests in `14.88 s` and `13/13` `/verify` checks.

## 7. Trade-Off Analysis & Scalability Limits
Scalar paths preserve readable cash-flow audit objects, while batch mode extracts zero-dataclass float buffers. At **10x scale (1M bonds)**, ~75% of wall time shifts to Python per-bond date stepping, `Decimal` rounding objects, GIL-bound CSR packing, and CSV I/O. **Remediation:** cache schedules by term-sheet hash (active), stream `50k`-row chunks across `multiprocessing` workers with deterministic merge, vectorize fixed-point rounding in NumPy, and move schedule extraction to Numba/Rust with Parquet/Arrow I/O.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity / Gemini coding assistant across design, implementation, and adversarial review.
- **Real Defects Diagnosed & Fixed:**
  1. `math.log(1 + y/f)` caused `7.45e-8` cancellation drift vs. the `Decimal` oracle on `100y` bonds at `y=1e-14`; fixed using `math.log1p` / `np.log1p` with a regression test.
  2. `round_price` threw `decimal.InvalidOperation` on extreme prices (`9.98e226`) and leaked `-0.0`; fixed with `1e16` guard, `localcontext(prec=50)`, and zero normalization.
  3. `TermSheetPayloadSchema.model_dump()` passed `holiday_calendar: None` (`exclude_none=True` fix), and `/batch` manual JSON parsing leaked raw `bytes` in Pydantic errors causing `500`s (`include_input=False` fix).
