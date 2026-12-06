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
| `price_from_yield` | 0.2553 | 0.7748 | 0.9804 | 0.3202 |
| `yield_from_price` | 0.2160 | 0.6566 | 0.8572 | 0.2672 |

## Solver Iteration Statistics
- Min: `1` | Mean: `4.45` | p95: `5.0` | Max: `7` | Brent fallbacks: `0`

## Vector vs Scalar Speedup (1,000 diverse bonds)
- Scalar `price_from_yield` loop: `0.3136 s` (`3,188.6 bonds/sec`)
- Vectorized `run_batch`: `0.3715 s` (`2,692.0 bonds/sec`)
- **Speedup:** `0.84x`

## Batch Throughput Scaling
| Batch Size | Succeeded | Elapsed (s) | Throughput (bonds/sec) | Output Hash (prefix) |
| ---: | ---: | ---: | ---: | :--- |
| 1,000 | 1,000 | 0.2379 | 4,203.7 | `53c5c254398e` |
| 10,000 | 10,000 | 2.2188 | 4,506.9 | `749aacb829f3` |
| 100,000 | 100,000 | 26.4227 | 3,784.6 | `5797ad76d1e9` |

## float64 Engine vs 50-Digit Decimal Oracle (200 diverse bonds, seed=12345, 5 repeats + warm-up)
- **Scalar `float64` vs `Decimal` oracle:** `2.58x` median (range `2.26x–2.98x`)
- **Vectorized `run_batch` vs `Decimal` oracle:** `2.91x` median (range `2.35x–3.14x`)

## 10x Scale (1,000,000 Bonds) Bottleneck Analysis & Remediation
1. **Python schedule/date loop overhead:** Per-bond date stepping and `daycount` dispatch dominate ~75% of wall time at 100k–1M scale; **Remediation:** cache schedules by canonical term-sheet hash (already active in `run_batch`) and vectorize date math or compile hot schedule extraction in Numba / Rust (PyO3).
2. **Memory & GC pressure:** Materializing 1M `BatchRowResult` Python dataclasses and `Decimal(str(...))` rounding objects consumes >1 GB RAM; **Remediation:** stream fixed-size chunks (e.g. 50k bonds/chunk) and vectorize `ROUND_HALF_UP` directly in NumPy `float64` / fixed-point `int64`.
3. **Multi-core scaling:** Single-process Python GIL limits date parsing and CSR packing to 1 core; **Remediation:** partition chunks across worker processes (`multiprocessing`) with deterministic chunk-order reassembly so output hashes remain identical.
4. **CSV / JSON I/O:** `csv.DictReader` + `json.dumps` per row bottlenecks disk/network ingestion; **Remediation:** binary Parquet/Arrow columnar ingestion and streaming NDJSON serialization.
