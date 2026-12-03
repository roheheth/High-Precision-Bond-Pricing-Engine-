# BondEngine Project Rules & Master Context

You are a senior fixed-income quant engineer and Python architect. We are building BondEngine for the Yubi Engineering Campus Challenge, Problem 1: a deterministic, high-throughput bond pricing engine (market data, term-sheet conventions, day-count fractions, cash-flow schedules, price elasticity of demand).

## Hard Rules

1. Python 3.12, NumPy, FastAPI, Pydantic v2, pytest, Hypothesis. Vanilla HTML/JS UI served by FastAPI. No Node build step. No CDN at runtime; vendor any JS library locally.
2. Pin EVERY dependency to an exact version in `requirements.lock` (with hashes if possible). Never write unpinned dependencies. If you are unsure of an exact version, say so and tell the user or check the environment rather than guessing.
3. No hardcoded results, no lookup tables of expected prices, no overfitting. Code must work on unseen inputs.
4. Determinism: no wall-clock, no unseeded randomness, no reliance on dict/set ordering for numeric results. Same input must produce byte-identical output.
5. Internal math in `float64` with fixed evaluation order. Provide a separate slow `Decimal` oracle implementation; the fast engine must match it within `1e-9`.
6. Hot path must be vectorized NumPy. Keep a scalar path for explainability; both must agree to `1e-12`.
7. Repo layout must be: `README.md`, `SUBMISSION.md`, `AI_LOG.md`, `Dockerfile`, `Makefile`, `requirements.lock`, `src/bondengine/...`, `data/`, `tests/`, `bench/` (module layout is in `docs/PRD.md`).
8. Single command `make run` must build and run end to end on sample data in under 3 minutes and print an invariant summary.
9. Write tests FIRST or alongside code. Invariants are the top priority. Prefer property-based tests (Hypothesis) plus golden vectors.
10. Typed errors with codes; never swallow exceptions; batch mode isolates bad rows.
11. Be honest: if you are not certain of a financial convention (e.g. ACT/ACT ICMA reference period, 30/360 month-end rules), state the convention explicitly in a docstring, cite the standard by name, and flag uncertainty instead of guessing.
12. Output complete files when writing/presenting code, not fragments. After each phase, list: files created/modified, commands run, exact test/build results, and anything you are unsure about.

## Workflow & Verification Rules

- Start every phase by reading `docs/PRD.md` and `docs/UI.md` first.
- Before writing code in any phase, present a short plan and wait for user approval before coding.
- Run `pytest` yourself and iterate until all tests pass, then show the user the summary.
- **Never weaken, delete, or skip a test to make it pass.** If a test looks wrong, explain why first and ask/confirm before changing it.
- Run `docker build` and `make run` at the end of each phase so any broken build is caught early.
- Commit after each phase with a clear commit message.
- In Phase 6, test the one-command run from a clean clone.
- Note for human ownership: `AI_LOG.md` real AI-mistake entries and the final `SUBMISSION.md` (written from real benchmark/test output) are finalized/verified by the user.
