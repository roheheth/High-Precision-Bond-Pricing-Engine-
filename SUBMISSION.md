**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Rohith Elindram  
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCT0100  
**GitHub Repository Link:** https://github.com/roheheth/High-Precision-Bond-Pricing-Engine-  
**Target Commit Hash:** `7c78bdc20df14483bdc4298fddca0e6e1f9bb622` (tested parent commit; `submission-freeze` updates only this SHA line)

## 1. Problem Definition
BondEngine is a deterministic, high-throughput fixed-income pricing, risk, and elasticity engine. Given an immutable bond term sheet, settlement date, and yield or zero curve, it computes unadjusted accrual schedules, adjusted payment dates, accrued interest, clean/dirty price, YTM, Z-spread, analytical risk metrics, a PV audit trail, and price-yield/demand elasticity.

## 2. Solution Approach & Conventions
- **Trader / Desk:** Price vs. yield solving, cash-flow audit export, and `-300..+300 bp` shock curves.
- **Risk / Ops:** Portfolio CSV/NDJSON batch valuation (`100k+` bonds) with per-row error isolation (distinct JSON parse vs. validation errors) and SHA-256 hashing.
- **Analyst:** Price-yield elasticity (`-ModDur * y`) and associational `log_log_ols` demand fit on synthetic RFQ data (`data/demand_history.csv`, `n=120`, `is_synthetic=True`; no IV/cost shifters). Bootstrap CIs infer `regime` (`inconclusive` if straddling `-1`/`0`); `n < 30` sets `low_confidence=True`; bands use `1 + epsilon` anchored to engine `reference_price` or sample median.
- **Evaluator:** One-command run via `make run` or `docker build -t bondengine . && docker run --rm -p 8000:8000 bondengine`.

**Key Trade-Off:** Hot-path math uses `float64` NumPy while a standalone 50-digit `Decimal` oracle (own schedule, calendars, 6 day counts) proves parity (`< 1e-9`).

**Conventions & Known Limits:**
- *Time & Payment Dates:* Default `yield_time_basis="period_count"` counts coupon periods (par = 100 on coupon dates for `30/360 US`, `30E/360`, `ACT/ACT ICMA`, non-leap annual `ACT/365F`); `day_count` matches QuantLib `cleanPrice` (`< 1e-8`). Default `discount_on_payment_date=False` adjusts reported payment dates cosmetically only (`True` discounts on shifted dates; accrual stays unadjusted). Static `ZeroCurve` enforces `settlement_date == as_of_date` (`allow_curve_date_mismatch=True` overrides; default `"period_count"` or `"act365f"`).
- *Amortization & Tolerance:* `amortization_schedule` is **cash principal repaid** (`face * redemption_percent / 100`); par notional drops by `cash / (redemption_percent / 100)`. Solvers use relative dirty-price tolerance `1e-15 + 0.1 * tol * max(|target_dirty|, |notional|)` (`1e-3..1e15`).

## 3. User Interface Design
Zero-CDN vanilla HTML/CSS/JS SPA served by FastAPI with vendored `Chart.js v4.4.7`, dark/light themes, tabular monospace numerics, and pass/fail badges across 7 screens: **Pricer**, **Cash-Flow Audit**, **Risk & Sensitivity**, **Batch**, **Elasticity**, **Curve & Z-Spread**, and **Tests** (`GET /verify`).

## 4. System Architecture
- **Domain (`domain/`):** Pure `daycount.py` (6 conventions), `calendar.py` (4 BDCs + holidays), Pydantic v2 `BondTermSheet`, and backward `schedule.py` (stubs, EOM, step-ups, `principal_retired`).
- **Pricing, Risk & Independent Oracle (`pricing/`, `risk/`, `oracle/`):** `pricer.py` (`log1p` compounding), relative-tolerance `yield_solver.py`, analytic + bump risk, and standalone 50-digit `Decimal` oracle (`zero` imports from production schedule/daycount/cashflow modules).
- **Unified Vectorized Batch (`batch/`):** `_extract_bond_cf_arrays` delegates directly to public `generate_schedule` + `build_cash_flows` into 1D CSR NumPy arrays evaluated via `np.add.reduceat` / `np.interp`.

## 5. Invariants, Concurrency & Security
109 tests (unit, ISDA/ICMA & QuantLib vectors, Hypothesis parity, API/CLI, security regressions) and `GET /verify` prove all 13 PRD invariants: yield round-trip (`< 1e-10`), monotonicity, par on coupon dates (explicitly `30/360 US`, `30E/360`, `ACT/ACT ICMA`, non-leap annual `ACT/365F`), `dirty = clean + accrued`, zero-coupon/zero-yield identities, analytic-vs-bump risk parity, principal retired & cash conservation (`105%`/`95%`/`100%`), scalar-vs-vector (`< 1e-12`), standalone `Decimal` oracle (`< 1e-9` across all 4 BDCs + `discount_on_payment_date=True`), canonical quantized `output_hash` determinism (identical across runs and verified Windows/Linux; `raw_hash` may differ `~1e-16`), row isolation, and flat-curve parity. Security enforces strict integer seed (`0 <= seed < 2^32`) and bootstrap caps (`<= 50M`), `503` semaphore, path-read blocking, CSP/`nosniff`, HTML escaping, and HTTP `422` mapping.

## 6. Empirical Benchmarks (Linux Docker Python 3.12.8)
Measured by `bench/run_bench.py` (`Linux 6.6.87 WSL2 x86_64`, 8 cores, `3.74 GB` container RAM, `Python 3.12.8`, `NumPy 2.2.6`):
- **Single Price / Yield Solve (500 bonds):** Price `p50=0.2553 ms` (`p99=0.9804 ms`); Yield `p50=0.2160 ms` (`p99=0.8572 ms`, mean `4.45` iters, `0` Brent fallbacks).
- **Speedups:** `float64` vs 50-digit `Decimal` oracle (200 bonds, 5 repeats + warm-up): scalar `2.58x` median (`2.26x–2.98x`), vector `2.91x` median (`2.35x–3.14x`); 1k vector vs scalar `0.84x` on unified schedule extraction.
- **Batch Scaling:** `1k` in `0.2379 s` (`4,203.7/s`, hash `53c5c254398e`); `10k` in `2.2188 s` (`4,506.9/s`); `100k` in `26.4227 s` (`3,784.6/s`).
- **Container & Supply Chain:** Multi-stage `python:3.12.8-slim` runtime image (`requirements.lock`, `pip-audit` clean on both lockfiles) passes `109/109` tests (`91%` coverage) + `13/13` invariants.

## 7. Scalability Limits (10x / 1M Bonds)
At 1M bonds, Python schedule date stepping, `Decimal` rounding objects, GIL-bound CSR packing, and CSV I/O dominate wall time. **Remediation:** schedule caching (active), `50k`-row `multiprocessing` chunks, vectorized fixed-point rounding, Numba/Rust schedule extraction, and Parquet I/O.

## 8. AI Assistance Audit Log (Summary)
Antigravity / Gemini assistant used across architecture, adversarial hardening, and the 7-issue audit pass (details in `AI_LOG.md`), catching and fixing `log1p` cancellation drift, `Decimal.quantize` overflow, Pydantic `bytes`/`ValueError` serialization crashes, non-par amortization scaling (`principal_retired`), face-scale solver tolerance, NDJSON parse isolation, duplicate batch schedule removal, standalone `Decimal` oracle verification, and CI-driven/anchored elasticity.
