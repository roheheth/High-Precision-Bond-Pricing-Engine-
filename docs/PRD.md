# Product Requirements Document (PRD) — BondEngine (Yubi Challenge Problem 1)

## 1. Product summary

**BondEngine** is a deterministic, high-throughput fixed-income pricing library with a REST API, CLI and web UI. Given a bond term sheet, a settlement date and either a yield or a market curve, it produces clean price, accrued interest, dirty price, yield, risk measures and a full explainable cash-flow audit trail. It also quantifies price sensitivity and demand elasticity.

## 2. Users and use cases

| User | Use case |
| :--- | :--- |
| Trader / desk | Enter a term sheet and yield, get clean/dirty price and accrued instantly; solve yield from a quoted price |
| Risk / ops | Revalue 100,000+ bonds in one batch against a curve snapshot, reproducibly |
| Product / pricing analyst | See how price and demand react to yield or price moves (elasticity) |
| Evaluator | Run one command, see correct results on sample data, read invariant tests |

## 3. Scope

**In scope:** fixed-coupon, zero-coupon, step-up coupon and amortizing bonds; six day-count conventions; schedule generation with stubs, end-of-month and business-day adjustment; price-from-yield, yield-from-price, curve pricing and Z-spread; duration, convexity, DV01; elasticity module; batch engine; API; UI; tests; benchmarks.

**Stretch:** callable/putable bonds with yield-to-worst, key-rate durations, floating-rate notes.

**Out of scope:** live market feeds, authentication, persistence beyond files, trading/execution.

## 4. Functional requirements

**FR-1 Term sheet model.** Immutable, validated object: identifier, currency, face value, coupon rate (or step-up schedule), frequency (annual, semi, quarterly, monthly), day-count convention, issue date, maturity date, optional first coupon date and last regular date (stubs), business-day convention (Following, Modified Following, Preceding, Unadjusted), holiday calendar, end-of-month flag, redemption percent, optional amortization schedule. Reject invalid input with typed errors (no silent coercion).

**FR-2 Schedule generator.** Build coupon dates backward from maturity, handle short/long first and last stubs, 29/30/31 month-end cases, leap years, and adjust payment dates by calendar. Output unadjusted accrual dates and adjusted payment dates separately.

**FR-3 Day-count library.** ACT/365F, ACT/360, 30/360 US (Bond Basis), 30E/360, ACT/ACT ISDA, ACT/ACT ICMA. Each is a pure function with published test vectors. ACT/ACT ICMA needs the reference period.

**FR-4 Pricing.**
- Price from yield for a settlement date: accrued interest, clean price, dirty price. Support compounding conventions (periodic at coupon frequency, annual, continuous).
- Handle settlement on or near a coupon date, first/last period fractional exponents, and zero-coupon.
- Yield from price: Newton-Raphson with a bracketed Brent/bisection fallback, tolerance 1e-12, max iterations bounded, explicit failure code if no root.
- Curve pricing: discount each cash flow with a zero curve; Z-spread solver.

**FR-5 Risk.** Macaulay duration, modified duration, convexity, DV01 (per 1 bp, per 100 face). Each computed analytically AND verified against a bump-and-reprice calculation. Price change estimate by duration plus convexity.

**FR-6 Market data.** Zero curve loaded from CSV/JSON (tenor, rate). Interpolation: linear on zero rates and log-linear on discount factors (selectable). Each curve snapshot carries an as-of date and a content hash that is echoed in every output so results are reproducible.

**FR-7 Price sensitivity and elasticity.**
- (a) Price-yield elasticity: `epsilon = (dP/dy)(y/P) = -ModifiedDuration x y`. Report alongside duration/convexity curve.
- (b) Demand elasticity: from historical (price, quantity) order/RFQ data fit `log Q = a + epsilon log P` by OLS, with bootstrap confidence interval for epsilon and R-squared. Provide a suggested price band that maximizes expected revenue when `|epsilon|` is greater than or less than 1. State assumptions clearly (synthetic data in the sample set; seeded).

**FR-8 Batch engine.** Accept CSV or NDJSON of bonds, return results in the SAME order. Vectorized with NumPy; no Python per-cash-flow loops in the hot path. Report bonds per second.

**FR-9 Determinism.** No dependency on wall clock, locale, hash ordering or thread timing. Canonical output hash is identical across runs, thread counts and NumPy SIMD levels; raw float bits may differ at ~1e-16. Explicit as-of/settlement date always required. Seeded RNG only.

**FR-10 Explainability.** Every price response includes the audit trail: each cash-flow date, amount, year fraction, discount factor and PV.

**FR-11 Errors.** Typed error codes (`INVALID_DATE_ORDER`, `UNSUPPORTED_DAYCOUNT`, `NO_YIELD_SOLUTION`, `SETTLEMENT_AFTER_MATURITY` and so on) with human-readable messages. Batch mode returns per-row errors, never aborts the whole batch.

## 5. Non-functional requirements

- **Performance targets (measure, then report real numbers):** single bond price core under 1 ms p99; batch of 100,000 bonds under 10 seconds on a laptop; report p50/p95/p99 and bonds/sec with machine specs.
- **Numerical policy:** internal float64 with fixed evaluation order. A slow Decimal-based reference implementation acts as an oracle; production results must match it within 1e-9 on price. Quoted prices rounded to 4 decimals (rounding mode configurable, default `ROUND_HALF_UP` as in market convention).
- **Reproducibility:** pinned requirements with hashes, pinned base image, `make run` completes in under 3 minutes including build.
- **Security hygiene:** input size limits, no eval, schema validation.

## 6. Architecture

```text
yubi-challenge-bond-engine/
  README.md
  SUBMISSION.md
  AI_LOG.md
  Dockerfile
  Makefile
  requirements.lock    (pinned, with hashes)
  src/bondengine/
    domain/      termsheet.py calendar.py daycount.py schedule.py errors.py
    pricing/     cashflows.py yield_solver.py curve.py pricer.py
    risk/        analytics.py bump.py
    elasticity/  price_yield.py demand_fit.py
    batch/       engine.py io.py
    oracle/      decimal_pricer.py
    api/         app.py schemas.py
    cli/         main.py
    ui/static/   index.html app.js styles.css (+ vendored pinned chart lib)
  data/          sample_bonds.csv curve_2026-12-03.csv demand_history.csv
  tests/         unit/ property/ golden/ invariants/ api/
  bench/         run_bench.py results.md
```

**Stack:** Python 3.12, NumPy, FastAPI + Uvicorn, Pydantic v2, pytest, Hypothesis, Docker. Static HTML/JS UI served by FastAPI so one container runs everything. Chart library vendored locally (no CDN at runtime).

**Key design decisions and rationale:**
- `float64` + `Decimal` oracle instead of `Decimal` everywhere: roughly 50x faster, and parity is proven by tests.
- Vectorized batch path plus a clear scalar path sharing the same math: scalar for explainability, vector for throughput, tests assert they agree.
- Day-count and schedule logic pure and side-effect free: easy to test and cache.
- Single FastAPI service with static UI: one command, no node build step to break.

## 7. Invariants to prove with tests

1. Round trip: `yield(price(y)) = y` within 1e-10 across random bonds.
2. Price strictly decreases as yield rises (positive coupons).
3. Par: when yield equals coupon on a coupon date (periodic compounding at coupon frequency), clean price = 100.
4. Dirty = clean + accrued; accrued is in `[0, coupon amount)` and equals 0 on a coupon date.
5. Zero-coupon price = face x discount factor.
6. Zero yield: price = sum of undiscounted cash flows.
7. Analytic duration/convexity match bump-and-reprice within tolerance.
8. Sum of principal cash flows = face (amortizing too).
9. Scalar and vector paths agree to 1e-12; float engine matches Decimal oracle within 1e-9.
10. Determinism: same input twice, plus across thread counts, gives identical bytes.
11. Batch preserves order and isolates bad rows.
12. Curve pricing with a flat curve equals yield pricing at the equivalent rate.
13. Day-count golden vectors (ISDA/ICMA published examples), Feb 29, month-end, 30/360 edge dates.

**Adversarial edge cases:** settlement on coupon date and day before/after; settlement on maturity; negative yields; yield near 0 and 100 percent; 100-year maturity; one-day stub; leap-day issue; holidays on payment date; amortizing with final stub; absurd inputs (NaN, huge face value, reversed dates).

## 8. Sample data (generated, not hardcoded)

A seeded generator creates 1,000 diverse bonds (Indian corporate style ACT/365 semiannual and annual, G-Sec style, zero coupon, step-up, amortizing, odd stubs), one curve snapshot, and a synthetic demand history. A larger generator produces 100,000 bonds for benchmarks. Tests must also run on freshly generated data with a different seed.

## 9. Benchmarks to report in SUBMISSION.md

Latency p50/p95/p99 for single price and yield solve; bonds/sec for batch at 1k, 10k, 100k; speedup of vector vs scalar; solver iteration counts; environment (CPU, RAM, OS, Python and NumPy versions); 10x scale bottleneck analysis (memory, schedule generation, I/O) and remediation (chunking, multiprocessing, caching schedules by term-sheet hash, Numba or Rust core).

## 10. Success criteria

All invariant tests green; `make run` under 3 minutes from a clean machine; benchmark report generated; `SUBMISSION.md` under 800 words; you can explain every formula and trade-off live.
