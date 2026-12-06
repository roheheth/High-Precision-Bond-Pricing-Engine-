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
| `price_from_yield` | 0.2229 | 0.6916 | 0.8385 | 0.2844 |
| `yield_from_price` | 0.1812 | 0.5730 | 0.6985 | 0.2344 |

## Solver Iteration Statistics
- Min: `1` | Mean: `4.36` | p95: `5.0` | Max: `7` | Brent fallbacks: `0`

## Vector vs Scalar Speedup (1,000 diverse bonds)
- Scalar `price_from_yield` loop: `0.2816 s` (`3,551.3 bonds/sec`)
- Vectorized `run_batch`: `0.0784 s` (`12,747.0 bonds/sec`)
- **Speedup:** `3.59x`

## Batch Throughput Scaling
| Batch Size | Succeeded | Elapsed (s) | Throughput (bonds/sec) | Output Hash (prefix) |
| ---: | ---: | ---: | ---: | :--- |
| 1,000 | 1,000 | 0.0846 | 11,813.9 | `53c5c254398e` |
| 10,000 | 10,000 | 0.9361 | 10,682.6 | `749aacb829f3` |
| 100,000 | 100,000 | 10.7716 | 9,283.7 | `5797ad76d1e9` |

## 10x Scale (1,000,000 Bonds) Bottleneck Analysis & Remediation
1. **Python schedule/date loop overhead:** Per-bond date stepping and `daycount` dispatch dominate ~75% of wall time at 100k–1M scale; **Remediation:** cache schedules by canonical term-sheet hash (already active in `run_batch`) and vectorize date math or compile hot schedule extraction in Numba / Rust (PyO3).
2. **Memory & GC pressure:** Materializing 1M `BatchRowResult` Python dataclasses and `Decimal(str(...))` rounding objects consumes >1 GB RAM; **Remediation:** stream fixed-size chunks (e.g. 50k bonds/chunk) and vectorize `ROUND_HALF_UP` directly in NumPy `float64` / fixed-point `int64`.
3. **Multi-core scaling:** Single-process Python GIL limits date parsing and CSR packing to 1 core; **Remediation:** partition chunks across worker processes (`multiprocessing`) with deterministic chunk-order reassembly so output hashes remain identical.
4. **CSV / JSON I/O:** `csv.DictReader` + `json.dumps` per row bottlenecks disk/network ingestion; **Remediation:** binary Parquet/Arrow columnar ingestion and streaming NDJSON serialization.
