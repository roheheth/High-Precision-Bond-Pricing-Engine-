**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Rohith Elindram  
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCT0100  
**GitHub Repository Link:** https://github.com/roheheth/High-Precision-Bond-Pricing-Engine-  
**Target Commit Hash:** `<fill in submission form after final git commit>`

## 1. Problem Definition
BondEngine is a deterministic, high-throughput fixed-income pricing, risk, and elasticity engine. Given an immutable bond term sheet, settlement date, and yield or zero curve, it computes unadjusted accrual schedules, adjusted payment dates, accrued interest, clean/dirty price, YTM, Z-spread, analytical risk metrics, a PV audit trail, and price-yield/demand elasticity.

## 2. Solution Approach & Conventions
- **Trader / Desk:** Price vs. yield solving, cash-flow audit export, and `-300..+300 bp` shock curves.
- **Risk / Ops:** Portfolio CSV/NDJSON batch valuation (`100k+` bonds) with per-row error isolation (distinct JSON parse vs. validation errors) and SHA-256 hashing.
- **Analyst:** Price-yield elasticity (`-ModDur * y`) and associational `log_log_ols` demand fit on synthetic RFQ data (`data/demand_history.csv`, `n=120`, flagged `is_synthetic=True`; no IV/cost-shifters). Regimes are derived strictly from bootstrap CIs (`inconclusive` when straddling `-1.0` or `0.0`), small samples (`n < 30`) emit `low_confidence=True`, and suggested price bands come from a `1 + epsilon` revenue formula anchored to an engine `reference_price` (or illustrative sample median).
- **Evaluator:** One-command verification via `make run` or `docker build -t bondengine . && docker run --rm -p 8000:8000 bondengine`.

**Key Trade-Off:** Hot-path math uses `float64` NumPy while an independent 50-digit `Decimal` oracle (implementing its own schedule, calendars, and all 6 day counts) proves parity (`< 1e-9`) across all conventions.

**Conventions:**
- *Time & Discounting:* Default `yield_time_basis="period_count"` (Street/ISMA); `yield_time_basis="day_count"` discounts on `year_fraction(settle, accrual_end)` (`ACT/ACT ICMA` stays period-count by definition), matching QuantLib `cleanPrice` (`< 1e-8`). Optional `discount_on_payment_date=True` discounts on adjusted payment dates while keeping accrual unadjusted. Curve pricing checks `settlement_date == curve.as_of_date` unless overridden, defaulting to `"period_count"` (or `"act365f"`).
- *Amortization vs. Redemption Premium:* `amortization_schedule` amounts represent **cash principal repaid** (summing to `face * redemption_percent / 100`); remaining par notional shrinks by `principal_retired = cash_paid / (redemption_percent / 100)`, and coupons accrue strictly on remaining par principal.
- *Solver Tolerance:* Newton/Brent yield and Z-spread solvers use relative dirty-price tolerance `1e-15 + 0.1 * tol * max(|target_dirty|, |notional|)` across face scales `1e-3..1e15`.

## 3. User Interface Design
Zero-CDN vanilla HTML/CSS/JS SPA served by FastAPI with vendored `Chart.js v4.4.7`, dark/light themes, tabular monospace numerics, and pass/fail badges across 7 screens: **Pricer**, **Cash-Flow Audit**, **Risk & Sensitivity**, **Batch**, **Elasticity**, **Curve & Z-Spread**, and **Tests** (`GET /verify`).

## 4. System Architecture
- **Domain (`domain/`):** Pure `daycount.py` (6 conventions), `calendar.py` (4 BDCs + holidays), Pydantic v2 `BondTermSheet`, and backward `schedule.py` (stubs, EOM, step-ups, `principal_retired`).
- **Pricing, Risk & Independent Oracle (`pricing/`, `risk/`, `oracle/`):** `pricer.py` (`log1p` compounding), relative-tolerance `yield_solver.py`, analytic + bump risk, and standalone 50-digit `Decimal` oracle (`zero` imports from production schedule/daycount/cashflow modules).
- **Unified Vectorized Batch (`batch/`):** `_extract_bond_cf_arrays` delegates directly to public `generate_schedule` + `build_cash_flows` into 1D CSR NumPy arrays evaluated via `np.add.reduceat` / `np.interp`.

## 5. Invariants, Concurrency & Security
109 tests (unit, ISDA/ICMA & QuantLib vectors, Hypothesis parity, API/CLI, security regressions) and `GET /verify` prove all 13 PRD invariants: yield round-trip (`< 1e-10`), monotonicity, par across all 6 day counts on coupon dates (`30/360 US`, `30E/360`, `ACT/ACT ICMA`, and non-leap `365/365` `ACT/365F` -> `100`; actual-day variations -> oracle), `dirty = clean + accrued`, zero-coupon/zero-yield identities, analytic-vs-bump risk parity, principal retired & cash conservation (`105%`/`95%`/`100%`), scalar-vs-vector (`< 1e-12`), independent `Decimal` oracle (`< 1e-9` across all 4 BDCs + `discount_on_payment_date=True`), canonical `output_hash` determinism, row error isolation, and flat-curve parity. Security enforces bounded threadpooled compute (`503`), chunked bootstrap bounds, CSP/`nosniff`, HTML escaping, and HTTP `422` mapping.

## 6. Empirical Benchmarks (Linux Docker Python 3.12.8)
Measured by `bench/run_bench.py` (`Linux 6.6.87 WSL2 x86_64`, 8 cores, `3.74 GB` container RAM, `Python 3.12.8`, `NumPy 2.2.6`):
- **Single Price / Yield Solve (500 bonds):** Price `p50=0.2419 ms` (`p95=0.7177 ms`); Yield `p50=0.1979 ms` (`p95=0.6065 ms`, mean `4.45` iters, `0` Brent fallbacks).
- **Vector vs. Scalar (1k):** `1.20x` speedup (`0.2521 s` vs `0.3038 s`) via unified schedule extraction.
- **Batch Scaling:** `1k` in `0.2108 s` (`4,744.4/s`, hash `53c5c254398e`); `10k` in `2.4320 s` (`4,111.8/s`); `100k` in `30.2885 s` (`3,301.6/s`).
- **Container & Supply Chain:** Multi-stage `python:3.12.8-slim` runtime image (hash-pinned `requirements.lock`) passes `109/109` tests (`91%` coverage) + `13/13` invariants.

## 7. Scalability Limits (10x / 1M Bonds)
At 1M bonds, Python schedule date stepping, `Decimal` rounding objects, GIL-bound CSR packing, and CSV I/O dominate wall time. **Remediation:** schedule caching (active), `50k`-row `multiprocessing` chunks, vectorized fixed-point rounding, Numba/Rust schedule extraction, and Parquet I/O.

## 8. AI Assistance Audit Log (Summary)
Antigravity / Gemini assistant used across architecture, adversarial hardening, and the 7-issue audit pass (details in `AI_LOG.md`), catching and fixing `log1p` cancellation drift, `Decimal.quantize` overflow, Pydantic `bytes`/`ValueError` serialization crashes, non-par amortization scaling (`principal_retired`), face-scale solver tolerance, NDJSON parse isolation, duplicate batch schedule removal, standalone `Decimal` oracle verification, and CI-driven/anchored elasticity.
