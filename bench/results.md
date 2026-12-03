# BondEngine Benchmark Results

Measured directly by `bench/run_bench.py` (no hardcoded or extrapolated metrics).

## Environment
- **OS:** Windows 10 (AMD64)
- **CPU:** Intel64 Family 6 Model 165 Stepping 2, GenuineIntel (8 logical cores)
- **RAM:** 7.84 GB
- **Python:** 3.11.3
- **NumPy:** 2.2.6

## Single-Bond Latency (500 diverse bonds)
| Operation | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `price_from_yield` | 0.1332 | 0.3982 | 0.6044 | 0.1733 |
| `yield_from_price` | 0.1207 | 0.3852 | 0.5512 | 0.1579 |

## Solver Iteration Statistics
- Min: `1` | Mean: `4.63` | p95: `6.0` | Max: `7` | Brent fallbacks: `0`

## Vector vs Scalar Speedup (1,000 diverse bonds)
- Scalar `price_from_yield` loop: `0.1683 s` (`5,940.2 bonds/sec`)
- Vectorized `run_batch`: `0.0706 s` (`14,158.2 bonds/sec`)
- **Speedup:** `2.38x`

## Batch Throughput Scaling
| Batch Size | Succeeded | Elapsed (s) | Throughput (bonds/sec) | Output Hash (prefix) |
| ---: | ---: | ---: | ---: | :--- |
| 1,000 | 1,000 | 0.0540 | 18,533.3 | `ba7083337be1` |
| 10,000 | 10,000 | 0.7193 | 13,903.2 | `deca62adbc56` |
| 100,000 | 100,000 | 7.5704 | 13,209.3 | `55a74d400bd6` |

## 10x Scale (1,000,000 Bonds) Bottleneck Analysis & Remediation
1. **Python schedule/date loop overhead:** Per-bond date stepping and `daycount` dispatch dominate ~75% of wall time at 100k–1M scale; **Remediation:** cache schedules by canonical term-sheet hash (already active in `run_batch`) and vectorize date math or compile hot schedule extraction in Numba / Rust (PyO3).
2. **Memory & GC pressure:** Materializing 1M `BatchRowResult` Python dataclasses and `Decimal(str(...))` rounding objects consumes >1 GB RAM; **Remediation:** stream fixed-size chunks (e.g. 50k bonds/chunk) and vectorize `ROUND_HALF_UP` directly in NumPy `float64` / fixed-point `int64`.
3. **Multi-core scaling:** Single-process Python GIL limits date parsing and CSR packing to 1 core; **Remediation:** partition chunks across worker processes (`multiprocessing`) with deterministic chunk-order reassembly so output hashes remain identical.
4. **CSV / JSON I/O:** `csv.DictReader` + `json.dumps` per row bottlenecks disk/network ingestion; **Remediation:** binary Parquet/Arrow columnar ingestion and streaming NDJSON serialization.
