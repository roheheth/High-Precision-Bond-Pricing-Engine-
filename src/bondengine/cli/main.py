"""Command-line interface for BondEngine (`price`, `batch`, `verify`, `bench`)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Sequence

from bondengine.api.verifier import run_invariant_suite
from bondengine.batch.engine import run_batch
from bondengine.batch.io import (
    generate_sample_bonds,
    load_batch_csv,
    load_batch_ndjson,
    write_batch_csv,
    write_batch_ndjson,
)
from bondengine.domain.errors import BondEngineError
from bondengine.domain.termsheet import BondTermSheet, parse_strict_seed, strict_date
from bondengine.pricing.curve import ZeroCurve
from bondengine.pricing.pricer import price_from_yield
from bondengine.pricing.yield_solver import yield_from_price
from bondengine.risk.analytics import compute_risk_metrics


def _cmd_price(args: argparse.Namespace) -> int:
    ts = BondTermSheet(
        identifier=args.id,
        currency=args.currency,
        face_value=args.face,
        coupon_rate=args.coupon,
        frequency=args.freq,
        day_count=args.day_count,
        issue_date=strict_date(args.issue, "issue_date"),
        maturity_date=strict_date(args.maturity, "maturity_date"),
        business_day_convention=args.bdc,
    )
    settle = strict_date(args.settlement, "settlement_date")

    if args.yield_val is not None:
        res = price_from_yield(ts, settle, args.yield_val, compounding=args.compounding)
        risk = compute_risk_metrics(ts, settle, args.yield_val, compounding=args.compounding) if settle < ts.maturity_date else None
        payload = {
            "identifier": ts.identifier,
            "settlement_date": settle.isoformat(),
            "yield_value": args.yield_val,
            "clean_price": res.clean_price,
            "accrued_interest": res.accrued_interest,
            "dirty_price": res.dirty_price,
            "clean_price_rounded": res.clean_price_rounded,
            "dirty_price_rounded": res.dirty_price_rounded,
            "modified_duration": risk.modified_duration if risk else None,
            "convexity": risk.convexity if risk else None,
            "dv01_per_100_face": risk.dv01_per_100_face if risk else None,
        }
    elif args.target_price is not None:
        solved = yield_from_price(
            ts, settle, args.target_price, is_clean=not args.dirty, compounding=args.compounding
        )
        risk = compute_risk_metrics(ts, settle, solved.yield_value, compounding=args.compounding)
        payload = {
            "identifier": ts.identifier,
            "settlement_date": settle.isoformat(),
            "yield_value": solved.yield_value,
            "method": solved.method,
            "iterations": solved.iterations,
            "clean_price": solved.clean_price,
            "accrued_interest": solved.accrued_interest,
            "dirty_price": solved.dirty_price,
            "modified_duration": risk.modified_duration,
            "convexity": risk.convexity,
            "dv01_per_100_face": risk.dv01_per_100_face,
        }
    else:
        print("Error: supply either --yield or --price", file=sys.stderr)
        return 2

    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if in_path.suffix.lower() in (".ndjson", ".jsonl"):
        reqs = load_batch_ndjson(in_path)
    else:
        reqs = load_batch_csv(in_path)

    curve = None
    if args.curve:
        c_path = Path(args.curve)
        curve = ZeroCurve.from_json_file(c_path) if c_path.suffix.lower() == ".json" else ZeroCurve.from_csv(c_path)

    res = run_batch(reqs, curve=curve)
    if args.output:
        out_path = Path(args.output)
        if out_path.suffix.lower() in (".ndjson", ".jsonl"):
            write_batch_ndjson(res, out_path)
        else:
            write_batch_csv(res, out_path)

    summary = {
        "total_rows": res.total_rows,
        "succeeded": res.succeeded,
        "failed": res.failed,
        "elapsed_seconds": round(res.elapsed_seconds, 6),
        "bonds_per_second": round(res.bonds_per_second, 2),
        "output_hash": res.output_hash,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cli_seed(raw: str) -> int:
    """Strictly parse CLI --seed integer in [0, 2^32 - 1]."""
    try:
        return parse_strict_seed(raw, allow_str=True)
    except BondEngineError as exc:
        raise argparse.ArgumentTypeError(exc.message) from exc


def _cmd_verify(args: argparse.Namespace) -> int:
    seed = parse_strict_seed(args.seed)
    report = run_invariant_suite(seed=seed)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"BondEngine Invariant Verification: "
            f"{report['passed_count']}/{report['total_invariants']} passed "
            f"({report['total_cases_tested']} cases in {report['total_runtime_ms']} ms)"
        )
        for inv in report["invariants"]:  # type: ignore[index]
            badge = "PASS" if inv["passed"] else "FAIL"
            print(
                f"  [{badge}] #{inv['id']:02d} {inv['name']} "
                f"({inv['cases_tested']} cases, {inv['runtime_ms']} ms) -> {inv['details']}"
            )
    return 0 if report["overall_passed"] else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    try:
        from bench.run_bench import run_benchmarks  # type: ignore[import-not-found]

        run_benchmarks(quick=args.quick, write_report=not args.quick)
        return 0
    except ImportError:
        n = 1000 if args.quick else 10000
        reqs = generate_sample_bonds(n_bonds=n, seed=12345)
        t0 = time.perf_counter()
        res = run_batch(reqs)
        elapsed = time.perf_counter() - t0
        print(
            json.dumps(
                {
                    "mode": "quick" if args.quick else "standard",
                    "bonds": n,
                    "elapsed_seconds": round(elapsed, 4),
                    "bonds_per_second": round(n / elapsed, 2),
                    "output_hash": res.output_hash,
                },
                indent=2,
            )
        )
        return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    """Run sample 1,000-bond batch, quick benchmark, and 13-invariant verify."""
    sample_path = Path(args.input)
    reqs = load_batch_csv(sample_path)
    batch_res = run_batch(reqs)

    try:
        from bench.run_bench import run_benchmarks  # type: ignore[import-not-found]

        bench_rep = run_benchmarks(quick=True, write_report=False)
        sp = bench_rep["single_price"]
        sy = bench_rep["single_yield_solve"]
        bench_10k = next(
            (r for r in bench_rep["batch_scaling"] if r["n_bonds"] == 10_000),
            bench_rep["batch_scaling"][-1],
        )
        bench_line = (
            f"price p99={sp['p99_ms']:.3f}ms, yield p99={sy['p99_ms']:.3f}ms, "
            f"10k={bench_10k['bonds_per_second']:,.1f} bonds/s"
        )
    except ImportError:
        bench_line = f"1k sample={batch_res.bonds_per_second:,.1f} bonds/s"

    verify_rep = run_invariant_suite(seed=101)
    ok = (batch_res.failed == 0) and bool(verify_rep["overall_passed"])

    print("=== BondEngine End-to-End Demo ===")
    print(
        f"Sample Batch ({sample_path}): {batch_res.succeeded}/{batch_res.total_rows} ok, "
        f"{batch_res.failed} failed, {batch_res.bonds_per_second:,.1f} bonds/s, "
        f"hash={batch_res.output_hash[:12]}"
    )
    print(f"Quick Benchmark: {bench_line}")
    print(
        f"Invariant Suite: {verify_rep['passed_count']}/{verify_rep['total_invariants']} passed "
        f"({verify_rep['total_cases_tested']} cases in {verify_rep['total_runtime_ms']} ms)"
    )
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bondengine", description="BondEngine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="Price a bond or solve yield")
    p_price.add_argument("--id", default="CLI-BOND")
    p_price.add_argument("--currency", default="INR")
    p_price.add_argument("--face", type=float, default=100.0)
    p_price.add_argument("--coupon", type=float, required=True)
    p_price.add_argument("--freq", type=int, default=2)
    p_price.add_argument("--day-count", default="ACT/365F")
    p_price.add_argument("--issue", required=True)
    p_price.add_argument("--maturity", required=True)
    p_price.add_argument("--settlement", required=True)
    p_price.add_argument("--bdc", default="Modified Following")
    p_price.add_argument("--compounding", default="periodic")
    p_price.add_argument("--yield", dest="yield_val", type=float, default=None)
    p_price.add_argument("--price", dest="target_price", type=float, default=None)
    p_price.add_argument("--dirty", action="store_true")

    p_batch = sub.add_parser("batch", help="Run batch pricing from CSV or NDJSON")
    p_batch.add_argument("--input", required=True)
    p_batch.add_argument("--output", default=None)
    p_batch.add_argument("--curve", default=None)

    p_verify = sub.add_parser("verify", help="Run all 13 PRD invariant checks")
    p_verify.add_argument("--seed", type=_cli_seed, default=101)
    p_verify.add_argument("--json", action="store_true")

    p_bench = sub.add_parser("bench", help="Run performance benchmarks")
    p_bench.add_argument("--quick", action="store_true")

    p_demo = sub.add_parser("demo", help="Run sample batch, quick bench, and verify summary")
    p_demo.add_argument("--input", default="data/sample_bonds.csv")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "price":
            return _cmd_price(args)
        if args.command == "batch":
            return _cmd_batch(args)
        if args.command == "verify":
            return _cmd_verify(args)
        if args.command == "bench":
            return _cmd_bench(args)
        if args.command == "demo":
            return _cmd_demo(args)
    except BondEngineError as exc:
        print(json.dumps({"error": exc.to_dict()}, indent=2), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
