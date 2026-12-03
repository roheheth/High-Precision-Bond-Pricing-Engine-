"""Vectorized batch pricing engine, CSV/NDJSON I/O, and deterministic sample data generators."""

from bondengine.batch.engine import (
    BatchBondRequest,
    BatchResult,
    BatchRowResult,
    run_batch,
)
from bondengine.batch.io import (
    DEFAULT_SAMPLE_SEED,
    generate_demand_history,
    generate_sample_bonds,
    generate_sample_curve,
    load_batch_csv,
    load_batch_ndjson,
    write_batch_csv,
    write_batch_ndjson,
    write_sample_datasets,
)

__all__ = [
    "BatchBondRequest",
    "BatchResult",
    "BatchRowResult",
    "DEFAULT_SAMPLE_SEED",
    "generate_demand_history",
    "generate_sample_bonds",
    "generate_sample_curve",
    "load_batch_csv",
    "load_batch_ndjson",
    "run_batch",
    "write_batch_csv",
    "write_batch_ndjson",
    "write_sample_datasets",
]
