**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Rohith Elindram  
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCT0100  
**GitHub Repository Link:** https://github.com/roheheth/High-Precision-Bond-Pricing-Engine-  
**Target Commit Hash:** e4d3996382c01af871aa03d7f27cd5a88093d6c0 (parent commit with final code, tests, and benchmarks; zero code changes after it)

## 1. Problem Definition
BondEngine is a deterministic, high-throughput fixed-income pricing, risk, and elasticity engine. Given an immutable bond term sheet, settlement date, and yield or zero curve, it computes unadjusted accrual schedules, adjusted payment dates, accrued interest, clean/dirty price, YTM, Z-spread, analytical risk metrics, a PV audit trail, and price-yield/demand elasticity.

## 2. Solution Approach & Conventions
- **Trader / Desk:** Price vs. yield solving, cash-flow audit export, and `-300..+300 bp` shock curves.
- **Risk / Ops:** Portfolio CSV/NDJSON batch valuation (`100k+` bonds) with row isolation and SHA-256 hashing.
- **Analyst:** Price-yield elasticity (`-ModDur * y`) and log-log RFQ demand OLS (`log Q = a + epsilon * log P`) with chunked bootstrap CIs.
- **Evaluator:** One-command verification via `make run` or `docker build -t bondengine . && docker run --rm -p 8000:8000 bondengine`.

**Key Trade-Off:** Hot-path math uses `float64` NumPy while a 50-digit `Decimal` oracle proves parity (`< 1e-9`) without paying `Decimal` overhead on vectorized batches.

**Conventions:** Default yield discounting uses `yield_time_basis="period_count"` (Street/ISMA); `yield_time_basis="day_count"` discounts on `year_fraction(settle, accrual_end)` (`ACT/ACT ICMA` stays period-count by definition), matching QuantLib `cleanPrice` (`< 1e-8`). Optional `discount_on_payment_date=True` discounts on business-day-adjusted payment dates (keeping accrual unadjusted). Curve pricing requires `settlement_date == curve.as_of_date` unless `allow_curve_date_mismatch=True`, defaulting to `time_basis="period_count"` with `"act365f"` as the date-based alternative.

## 3. User Interface Design
Zero-CDN vanilla HTML/CSS/JS SPA served by FastAPI with vendored `Chart.js v4.4.7`, dark/light themes, tabular monospace numerics, and accessible pass/fail badges across 7 screens: **Pricer**, **Cash-Flow Audit**, **Risk & Sensitivity**, **Batch**, **Elasticity**, **Curve & Z-Spread**, and **Tests** (`GET /verify`).

## 4. System Architecture
- **Domain (`domain/`):** Pure `daycount.py` (`ACT/365F`, `ACT/360`, `30/360 US` ISDA §4.16(f), `30E/360`, `ACT/ACT ISDA`, `ACT/ACT ICMA`), `calendar.py` (`Following`, `Modified Following`, `Preceding`, `Unadjusted`), Pydantic v2 `BondTermSheet`, and backward `schedule.py` (stubs, EOM, step-ups, amortization scaled by `redemption_percent`).
- **Pricing & Risk (`pricing/`, `risk/`, `oracle/`):** `pricer.py` (`log1p` compounding stability), `yield_solver.py` (Newton-Raphson + Brent fallback, relative price tolerance), `analytics.py` + `bump.py` central-difference verification, and 50-digit `Decimal` oracle.
- **Vectorized Batch (`batch/`):** Flat 1D CSR NumPy arrays evaluated via `np.add.reduceat` and `np.interp` with zero Python per-cash-flow loops.

## 5. Invariants, Concurrency & Security
94 tests (unit, ISDA/ICMA & QuantLib vectors, Hypothesis properties, API/CLI, security/hardening regressions) and `GET /verify` prove all 13 PRD invariants: yield round-trip (`< 1e-10`), strict monotonicity, par on coupon dates (`30/360 US`, `30E/360`, `ACT/ACT ICMA -> clean = 100`), `dirty = clean + accrued` (`0` on coupon dates), zero-coupon/zero-yield identities, analytic-vs-bump risk parity, principal sum = face, scalar-vs-vector parity (`< 1e-12`), `float64`-vs-`Decimal` parity (`< 1e-9`), canonical `output_hash` identical across runs, thread counts and NumPy SIMD levels (raw float bits may differ at `~1e-16`), row isolation, and flat-curve parity. Security hardening enforces threadpooled compute with a concurrency semaphore (`503`), chunked bootstrap bounds, CSP/`nosniff`, HTML escaping, and HTTP `422` validation mapping.

## 6. Empirical Benchmarks (Linux Docker Python 3.12.8)
Measured by `bench/run_bench.py` (`Linux 6.6.87 WSL2 x86_64`, 8 cores, `3.74 GB` container RAM, `Python 3.12.8`, `NumPy 2.2.6`):
- **Single Price (500 bonds):** `p50=0.2229 ms`, `p95=0.6916 ms`, `p99=0.8385 ms`.
- **Single Yield Solve (500 bonds):** `p50=0.1812 ms`, `p95=0.5730 ms`, `p99=0.6985 ms` (mean `4.36` iters, `0` Brent fallbacks).
- **Vector vs. Scalar (1k):** `3.59x` speedup (`0.0784 s` vs `0.2816 s`).
- **Batch Scaling:** `1k` in `0.0846 s` (`11,813.9/s`, hash `53c5c254398e`); `10k` in `0.9361 s` (`10,682.6/s`); `100k` in `10.7716 s` (`9,283.7/s`).
- **Container & Supply Chain:** Multi-stage `python:3.12.8-slim` runtime image uses hash-pinned `requirements.lock` (`pip-audit` clean) and passes `94/94` tests (`91%` coverage) + `13/13` invariants.

## 7. Scalability Limits (10x / 1M Bonds)
At 1M bonds, Python per-bond date stepping, `Decimal` rounding objects, GIL-bound CSR packing, and CSV I/O dominate wall time. **Remediation:** term-sheet schedule caching (active), `50k`-row `multiprocessing` chunks, vectorized fixed-point rounding, Numba/Rust schedule extraction, and Parquet I/O.

## 8. AI Assistance Audit Log (Summary)
- **Tools Used:** Antigravity / Gemini coding assistant across design, implementation, and adversarial hardening.
- **Key Defects Caught & Fixed (details in `AI_LOG.md`):**
  1. `math.log(1 + y/f)` `7.45e-8` cancellation drift on `100y` bonds at `y=1e-14` -> `log1p`/`np.log1p` fix.
  2. `Decimal.quantize` overflow (`9.98e226`) & `-0.0` leakage -> `1e16` guard + `prec=50` + normalization.
  3. Non-JSON-serializable `bytes` / `ValueError` in FastAPI `ValidationError` handlers -> `include_input=False` & `default=str` sanitization.
  4. Amortizing non-par (`redemption_percent != 100`) notional reduction -> scaled by `principal / (redemption_percent / 100)`.
