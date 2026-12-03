# UI Design Document — BondEngine

## 1. Design principles

Professional trading-desk feel: dense but calm, numbers first, every number explainable. Light and dark mode. Desktop-first, usable on a tablet.

## 2. Design tokens

- **Fonts:** Inter for text; JetBrains Mono (or system monospace) for all numerics, right-aligned with tabular figures.
- **Colors:** background `#0F1420` (dark) / `#F7F8FA` (light); surface `#171E2E` / `#FFFFFF`; primary `#4F6BED`; positive `#1FA97A`; negative `#E5484D`; warning `#F5A623`; text `#E8ECF4` / `#1B2230`; border `#2A3347` / `#E1E5EC`.
- **Spacing scale:** 4/8/12/16/24/32; radius 8; one subtle shadow.
- **Assets:** Pinned and vendored assets only; no network calls at runtime.

## 3. Layout

Left sidebar navigation, top bar with as-of date, curve snapshot name and hash chip, theme toggle. Main content area uses a two-column form-plus-results layout.

## 4. Screens

### Screen 1 - Pricer (default)

```text
+------------------------------------------------------------+
| BondEngine   As-of 2026-12-03   Curve: INR-0312 #a91f      |
+--------+---------------------------------------------------+
| Pricer | TERM SHEET               | RESULT                 |
| Batch  | Face     [100]           | Clean    98.7342       |
| Risk   | Coupon % [8.25]          | Accrued   1.9041       |
| Elast. | Frequency [Semi v]       | Dirty   100.6383       |
| Curve  | Day count [ACT/365F v]   | YTM       8.61%        |
| Tests  | Issue    [date]          | Mod Dur  3.42  Cvx 14.8|
|        | Maturity [date]          | DV01     0.0344        |
|        | BDC      [Mod Foll v]    | [Cash flows] [Audit]   |
|        | Settlement [date]        |                        |
|        | Solve for: (o) Price     | Price vs Yield chart   |
|        |            ( ) Yield     |                        |
|        | [ Calculate ]            |                        |
+--------+--------------------------+------------------------+
```

**Behavior:** inline validation per field, 'Solve for' toggle swaps which input is active, preset dropdown (loads sample bonds), result updates on Calculate, copy-as-JSON button.

### Screen 2 - Cash-flow and audit table

Columns: accrual start, accrual end, payment date (adjusted), day-count fraction, coupon, principal, discount factor, PV. Totals row. Highlights the stub period. Export CSV.

### Screen 3 - Risk and sensitivity

Price-yield curve with duration-only and duration+convexity approximations overlaid, showing the approximation error widening. Slider for a yield shock from -300 to +300 bp with live price change. Table: analytic vs bump-and-reprice for duration, convexity, DV01 with a pass/fail match badge.

### Screen 4 - Batch

Drag-and-drop CSV, progress bar, results table (virtualized), per-row error badges, summary cards: bonds processed, errors, bonds/sec, elapsed, output hash. Download results.

### Screen 5 - Elasticity

Two tabs: Price-yield elasticity (single bond) and Demand elasticity (scatter of price vs quantity on log axes, fitted line, epsilon with confidence interval, R-squared, suggested price band, assumptions note).

### Screen 6 - Curve

Upload or pick curve snapshot, chart of zero rates and discount factors, interpolation selector, Z-spread calculator.

### Screen 7 - Verification dashboard

Button runs the invariant suite through the API and shows each invariant with pass/fail, counts of random cases tested, and runtime. This directly supports the 'empirical proof' criterion in the demo.

## 5. States and accessibility

Empty, loading, error and success state for every panel. Error messages show the typed error code and a fix hint. Keyboard navigable, visible focus rings, contrast at least 4.5:1, never color-only meaning (icons plus text for pass/fail).
