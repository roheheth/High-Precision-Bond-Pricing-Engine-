"""Unit tests for CSV/NDJSON batch I/O, bundled data/ files, and independent-seed generators."""

import csv
import json
from pathlib import Path

import pytest

from bondengine.batch.engine import run_batch
from bondengine.batch.io import (
    generate_demand_history,
    generate_sample_bonds,
    load_batch_csv,
    load_batch_ndjson,
    write_batch_csv,
    write_batch_ndjson,
)
from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.termsheet import BondTermSheet
from bondengine.elasticity.demand_fit import fit_demand_elasticity
from bondengine.pricing.curve import ZeroCurve
from bondengine.pricing.pricer import price_from_yield


@pytest.mark.unit
def test_bundled_data_files_load_and_price_cleanly() -> None:
    bonds_path = Path("data/sample_bonds.csv")
    curve_path = Path("data/curve_2026-12-03.csv")
    demand_path = Path("data/demand_history.csv")

    assert bonds_path.exists()
    assert curve_path.exists()
    assert demand_path.exists()

    reqs = load_batch_csv(bonds_path)
    assert len(reqs) == 1000
    res = run_batch(reqs)
    assert res.total_rows == 1000
    assert res.failed == 0
    assert res.succeeded == 1000

    curve = ZeroCurve.from_csv(curve_path, name="INR-0312")
    assert len(curve.tenors) == 12

    prices: list[float] = []
    quantities: list[float] = []
    with demand_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            prices.append(float(row["price"]))
            quantities.append(float(row["quantity"]))
    fit = fit_demand_elasticity(prices, quantities)
    assert fit.epsilon < -1.0
    assert fit.r_squared > 0.90


@pytest.mark.unit
def test_csv_and_ndjson_round_trip_and_malformed_row_isolation(tmp_path) -> None:
    reqs = generate_sample_bonds(20, seed=4242)
    res = run_batch(reqs)

    csv_out = tmp_path / "batch_out.csv"
    ndjson_out = tmp_path / "batch_out.ndjson"
    write_batch_csv(res, csv_out)
    write_batch_ndjson(res, ndjson_out)
    assert csv_out.exists()
    assert ndjson_out.exists()

    # NDJSON input with 1 valid row and 1 malformed JSON line
    ndjson_in = tmp_path / "in.ndjson"
    sample = reqs[0]
    assert isinstance(sample.term_sheet, BondTermSheet)
    valid_line = json.dumps(
        {
            "term_sheet": {
                "identifier": sample.term_sheet.identifier,
                "currency": sample.term_sheet.currency,
                "face_value": sample.term_sheet.face_value,
                "coupon_rate": sample.term_sheet.coupon_rate,
                "frequency": sample.term_sheet.frequency.value,
                "day_count": sample.term_sheet.day_count.value,
                "issue_date": sample.term_sheet.issue_date.isoformat(),
                "maturity_date": sample.term_sheet.maturity_date.isoformat(),
            },
            "settlement_date": "2026-12-03",
            "yield_value": sample.yield_value,
        }
    )
    ndjson_in.write_text(valid_line + "\n{bad json\n", encoding="utf-8")
    loaded = load_batch_ndjson(ndjson_in)
    assert len(loaded) == 2
    batch = run_batch(loaded)
    assert batch.succeeded == 1
    assert batch.failed == 1
    assert batch.results[0].status == "ok"
    assert batch.results[1].status == "error"


@pytest.mark.unit
def test_independent_seed_generator_passes_all_invariants() -> None:
    # Different seed from DEFAULT_SAMPLE_SEED
    reqs = generate_sample_bonds(250, seed=987654321)
    res = run_batch(reqs)
    assert res.failed == 0
    for req, row in zip(reqs, res.results):
        assert isinstance(req.term_sheet, BondTermSheet)
        assert req.yield_value is not None
        s = price_from_yield(req.term_sheet, req.settlement_date, req.yield_value)  # type: ignore[arg-type]
        assert row.clean_price == pytest.approx(s.clean_price, abs=1e-12)
        assert row.dirty_price == pytest.approx(row.clean_price + row.accrued_interest, abs=1e-12)

    demand = generate_demand_history(n_obs=80, seed=987654321, true_epsilon=-0.65)
    fit = fit_demand_elasticity([p for p, _ in demand], [q for _, q in demand], seed=11)
    assert fit.epsilon == pytest.approx(-0.65, abs=0.1)


@pytest.mark.unit
def test_batch_size_limit_enforced() -> None:
    reqs = generate_sample_bonds(5, seed=111)
    with pytest.raises(BondEngineError) as exc:
        run_batch(reqs, max_batch_size=3)
    assert exc.value.code == ErrorCode.BATCH_SIZE_LIMIT_EXCEEDED
