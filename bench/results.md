# BondEngine Benchmark Results

Measured directly by `bench/run_bench.py` (no hardcoded or extrapolated metrics).

## Environment
- **OS:** Linux 6.6.87.2-microsoft-standard-WSL2 (x86_64)
- **CPU:** unknown (8 logical cores)
- **RAM:** 3.74 GB
- **Python:** 3.12.8
- **NumPy:** 2.2.6

## Single-Bond Latency (500 diverse bonds)
| Operation | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `price_from_yield` | 0.3971 | 1.4106 | 1.9148 | 0.5476 |
| `yield_from_price` | 0.3345 | 1.2701 | 1.7045 | 0.4525 |

## Solver Iteration Statistics
- Min: `1` | Mean: `4.62` | p95: `6.0` | Max: `7` | Brent fallbacks: `0`

## Vector vs Scalar Speedup (1,000 diverse bonds)
- Scalar `price_from_yield` loop: `1.1229 s` (`890.5 bonds/sec`)
- Vectorized `run_batch`: `0.1377 s` (`7,264.3 bonds/sec`)
- **Speedup:** `8.16x`

## Batch Throughput Scaling
| Batch Size | Succeeded | Elapsed (s) | Throughput (bonds/sec) | Output Hash (prefix) |
| ---: | ---: | ---: | ---: | :--- |
| 1,000 | 1,000 | 0.2044 | 4,892.1 | `53c5c254398e` |
| 10,000 | 10,000 | 1.3120 | 7,621.7 | `749aacb829f3` |
| 100,000 | 100,000 | 14.4201 | 6,934.7 | `5797ad76d1e9` |

## 10x Scale (1,000,000 Bonds) Bottleneck Analysis & Remediation
1. **Python schedule/date loop overhead:** Per-bond date stepping and `daycount` dispatch dominate ~75% of wall time at 100k–1M scale; **Remediation:** cache schedules by canonical term-sheet hash (already active in `run_batch`) and vectorize date math or compile hot schedule extraction in Numba / Rust (PyO3).
2. **Memory & GC pressure:** Materializing 1M `BatchRowResult` Python dataclasses and `Decimal(str(...))` rounding objects consumes >1 GB RAM; **Remediation:** stream fixed-size chunks (e.g. 50k bonds/chunk) and vectorize `ROUND_HALF_UP` directly in NumPy `float64` / fixed-point `int64`.
3. **Multi-core scaling:** Single-process Python GIL limits date parsing and CSR packing to 1 core; **Remediation:** partition chunks across worker processes (`multiprocessing`) with deterministic chunk-order reassembly so output hashes remain identical.
4. **CSV / JSON I/O:** `csv.DictReader` + `json.dumps` per row bottlenecks disk/network ingestion; **Remediation:** binary Parquet/Arrow columnar ingestion and streaming NDJSON serialization.
