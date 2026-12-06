# BondEngine — Deterministic Fixed-Income Pricing Engine

Deterministic, high-throughput bond pricing, schedule generation, risk analytics, elasticity estimation, and batch valuation library with a FastAPI REST API, CLI, and zero-CDN trading-desk web UI.

> **Determinism:** Canonical `output_hash` is identical across runs, thread counts and NumPy SIMD levels; raw float bits may differ at `~1e-16` (exposed optionally via `raw_hash`).

## Architecture Flow

```text
Term Sheet / CSV / NDJSON
   │
   ▼
[domain/]  termsheet.py (strict Pydantic v2) ─▶ calendar.py ─▶ daycount.py (6 conventions) ─▶ schedule.py (backward + stubs)
   │
   ├──▶ [pricing/]   cashflows.py ─▶ pricer.py (float64) ─▶ yield_solver.py (Newton + Brent) ─▶ curve.py (SHA-256)
   ├──▶ [oracle/]    decimal_pricer.py (50-digit Decimal parity oracle, < 1e-9)
   ├──▶ [risk/]      analytics.py (Mac/Mod Dur, Convexity, DV01) ─▶ bump.py (central-diff cross-check)
   ├──▶ [elasticity/] price_yield.py (-ModDur*y) & demand_fit.py (log-log OLS + seeded bootstrap CI)
   ├──▶ [batch/]     engine.py (flat CSR NumPy kernels, row isolation, output hash) & io.py
   └──▶ [api/ + cli/ + ui/static/] FastAPI REST API, CLI, and vanilla JS 7-screen UI (vendored Chart.js 4.4.7)
```

## Quick Start

### Option A — Local Make (Linux / macOS)
```bash
make run
```
Creates `.venv`, installs pinned dependencies, runs `pytest -q`, runs `bondengine.cli.main demo` (1,000-bond sample batch, quick benchmark, 13-invariant summary), and starts the FastAPI server on `http://localhost:8000` (completes up to server start in under 3 minutes).

### Option B — Docker (Pinned Python 3.12.8)
```bash
docker build -t bondengine . && docker run --rm -p 8000:8000 bondengine
```
Runs the full demo check inside the container, then `exec`s Uvicorn on `:8000` with a `/health` `HEALTHCHECK`.

### Windows PowerShell Alternative
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --no-deps -r requirements.lock
$env:PYTHONPATH = "src;."
python -m pytest -q
python -m bondengine.cli.main demo
python -m uvicorn bondengine.api.app:app --host 0.0.0.0 --port 8000
```

### Direct Python / CLI Commands (Linux, macOS, or Windows)

```bash
# 1. Run full test suite (unit, golden, property, invariants, API, CLI)
python -m pytest -v

# 2. Run 13-invariant verification summary
python -m bondengine.cli.main verify

# 3. Price bundled 1,000-bond sample portfolio
python -m bondengine.cli.main batch --input data/sample_bonds.csv

# 4. Run full benchmark suite (1k / 10k / 100k) and update bench/results.md
python -m bench.run_bench

# 5. Start REST API + Web UI server
python -m uvicorn bondengine.api.app:app --host 0.0.0.0 --port 8000
```

## Conventions

- **Yield discounting (`yield_time_basis`):** Defaults to `"period_count"` (Street / ICMA convention), accumulating coupon-period fractions from settlement and deriving `time_in_years = time_in_periods / frequency` for every day-count convention. Setting `yield_time_basis="day_count"` instead computes `time_in_years = year_fraction(settlement_date, accrual_end)` using the bond's day count (with `ACT/ACT ICMA` remaining period-count by definition) and `time_in_periods = time_in_years * frequency`, matching QuantLib `BondFunctions.cleanPrice(..., ql.Compounded, ...)` to `< 1e-8` (accrued interest matches QuantLib to `< 1e-10` under both bases).
- **Curve & payment-date timing (`time_basis`, `discount_on_payment_date`):** Curve pricing validates `settlement_date == curve.as_of_date` by default (`allow_curve_date_mismatch=True` to override) and defaults to `time_basis="period_count"` (alternative `"act365f"` uses `(payment_date - curve.as_of_date) / 365`). Set `discount_on_payment_date=True` to discount on calendar-adjusted payment dates while keeping accrued interest and coupons on unadjusted accrual dates.

## REST API Endpoints

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` | Service health, Python & NumPy versions |
| `POST /price` | Price from yield or zero curve + full cash-flow audit trail |
| `POST /yield` | Solve YTM (Newton-Raphson + Brent fallback) from clean/dirty price |
| `POST /schedule` | Unadjusted accrual periods, adjusted payment dates, stub metadata |
| `POST /risk` | Analytical duration, convexity, DV01 + bump-and-reprice check |
| `POST /elasticity/price-yield` | Price-yield elasticity & `-300..+300 bp` shock curve |
| `POST /elasticity/demand` | Log-log OLS demand fit, bootstrap CI, revenue-maximizing band |
| `POST /zspread` | Solve continuous Z-spread over a zero curve |
| `POST /batch` | Vectorized JSON or CSV/NDJSON batch valuation with row isolation |
| `GET /verify` | Execute all 13 PRD invariant checks and return empirical proof |

## Troubleshooting

- **`make` not available on Windows:** Run the direct `python -m ...` commands listed above, or use WSL / Git Bash / Docker.
- **Port `8000` already in use:** Override with `make run PORT=8080` or `--port 8080`.
- **Docker daemon error on Windows:** Ensure Docker Desktop is running before `docker build` / `docker run`.
- **ModuleNotFoundError `bondengine`:** Ensure `PYTHONPATH=src` is set (configured automatically in `pyproject.toml` for `pytest` and in `Dockerfile`).
