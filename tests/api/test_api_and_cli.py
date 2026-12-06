"""API, Static UI, and CLI integration tests."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bondengine.api.app import app
from bondengine.cli.main import main as cli_main

client = TestClient(app)

SAMPLE_TS = {
    "identifier": "API-TEST-01",
    "currency": "INR",
    "face_value": 100.0,
    "coupon_rate": 0.0825,
    "frequency": 2,
    "day_count": "ACT/365F",
    "issue_date": "2024-01-15",
    "maturity_date": "2031-01-15",
    "business_day_convention": "Modified Following",
    "end_of_month": True,
}


@pytest.mark.api
def test_health_and_static_ui_no_cdn() -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    html = r_ui.text
    assert "BondEngine" in html
    assert "/static/vendor/chart.umd.min.js" in html
    assert "https://" not in html and "http://" not in html

    r_chart = client.get("/static/vendor/chart.umd.min.js")
    assert r_chart.status_code == 200
    assert len(r_chart.content) > 100_000


@pytest.mark.api
def test_price_yield_schedule_risk_round_trip() -> None:
    # 1. Price from yield
    r_price = client.post(
        "/price",
        json={
            "term_sheet": SAMPLE_TS,
            "settlement_date": "2026-12-03",
            "yield_value": 0.0861,
            "compounding": "periodic",
        },
    )
    assert r_price.status_code == 200
    p_data = r_price.json()
    assert len(p_data["audit_trail"]) > 0
    assert p_data["dirty_price"] == pytest.approx(p_data["clean_price"] + p_data["accrued_interest"], abs=1e-12)
    assert p_data["risk"]["modified_duration"] > 0

    # 2. Solve yield back from clean price
    r_yield = client.post(
        "/yield",
        json={
            "term_sheet": SAMPLE_TS,
            "settlement_date": "2026-12-03",
            "price": p_data["clean_price"],
            "is_clean": True,
            "compounding": "periodic",
        },
    )
    assert r_yield.status_code == 200
    y_data = r_yield.json()
    assert y_data["yield_value"] == pytest.approx(0.0861, abs=1e-10)

    # 3. Schedule
    r_sched = client.post("/schedule", json={"term_sheet": SAMPLE_TS})
    assert r_sched.status_code == 200
    s_data = r_sched.json()
    assert s_data["unadjusted_dates"][0] == "2024-01-15"
    assert s_data["unadjusted_dates"][-1] == "2031-01-15"

    # 4. Risk
    r_risk = client.post(
        "/risk",
        json={
            "term_sheet": SAMPLE_TS,
            "settlement_date": "2026-12-03",
            "yield_value": 0.0861,
            "shock_bp": 100.0,
        },
    )
    assert r_risk.status_code == 200
    rk = r_risk.json()
    assert rk["bump"]["passed"] is True
    assert len(rk["shock_curve"]) == 25


@pytest.mark.api
def test_curve_zspread_and_elasticity_endpoints() -> None:
    curve_payload = {
        "name": "INR-TEST",
        "as_of_date": "2026-12-03",
        "interpolation": "log_linear_df",
        "points": [
            {"tenor": 0.5, "rate": 0.065},
            {"tenor": 2.0, "rate": 0.070},
            {"tenor": 10.0, "rate": 0.075},
        ],
    }
    r_cp = client.post(
        "/price",
        json={
            "term_sheet": SAMPLE_TS,
            "settlement_date": "2026-12-03",
            "curve": curve_payload,
            "spread": 0.01,
        },
    )
    assert r_cp.status_code == 200
    cp_data = r_cp.json()
    assert cp_data["curve_hash"] is not None

    r_zs = client.post(
        "/zspread",
        json={
            "term_sheet": SAMPLE_TS,
            "settlement_date": "2026-12-03",
            "price": cp_data["clean_price"],
            "is_clean": True,
            "curve": curve_payload,
        },
    )
    assert r_zs.status_code == 200
    assert r_zs.json()["z_spread"] == pytest.approx(0.01, abs=1e-9)

    r_py = client.post(
        "/elasticity/price-yield",
        json={
            "term_sheet": SAMPLE_TS,
            "settlement_date": "2026-12-03",
            "yield_value": 0.0861,
        },
    )
    assert r_py.status_code == 200
    assert r_py.json()["elasticity"] < 0.0

    r_dem = client.post(
        "/elasticity/demand",
        json={
            "prices": [95.0, 97.0, 99.0, 101.0, 103.0, 105.0],
            "quantities": [1200.0, 1140.0, 1085.0, 1030.0, 980.0, 935.0],
            "seed": 42,
            "n_bootstrap": 200,
        },
    )
    assert r_dem.status_code == 200
    assert r_dem.json()["epsilon"] < 0.0
    assert r_dem.json()["r_squared"] > 0.99


@pytest.mark.api
def test_batch_json_and_csv_upload_and_error_isolation() -> None:
    bad_ts = dict(SAMPLE_TS)
    bad_ts["issue_date"] = "2035-01-01"

    r_json = client.post(
        "/batch",
        json={
            "items": [
                {"term_sheet": SAMPLE_TS, "settlement_date": "2026-12-03", "yield_value": 0.08},
                {"term_sheet": bad_ts, "settlement_date": "2026-12-03", "yield_value": 0.08},
            ]
        },
    )
    assert r_json.status_code == 200
    b = r_json.json()
    assert b["total_rows"] == 2
    assert b["succeeded"] == 1
    assert b["failed"] == 1
    assert b["results"][0]["status"] == "ok"
    assert b["results"][1]["error"]["code"] == "INVALID_DATE_ORDER"

    # CSV upload test using sample_bonds.csv slice
    csv_text = "\n".join(Path("data/sample_bonds.csv").read_text(encoding="utf-8").splitlines()[:21])
    r_csv = client.post(
        "/batch",
        files={"file": ("subset.csv", csv_text.encode("utf-8"), "text/csv")},
    )
    assert r_csv.status_code == 200
    bc = r_csv.json()
    assert bc["total_rows"] == 20
    assert bc["succeeded"] == 20


@pytest.mark.api
def test_verify_samples_and_typed_errors() -> None:
    r_ver = client.get("/verify")
    assert r_ver.status_code == 200
    v = r_ver.json()
    assert v["overall_passed"] is True
    assert v["total_invariants"] == 13

    assert client.get("/samples/bonds?limit=5").status_code == 200
    assert client.get("/samples/curve").status_code == 200
    assert client.get("/samples/demand").status_code == 200

    # Typed business-validation error -> 422
    r_err = client.post(
        "/price",
        json={
            "term_sheet": SAMPLE_TS,
            "settlement_date": "2035-01-01",
            "yield_value": 0.08,
        },
    )
    assert r_err.status_code == 422
    assert r_err.json()["error"]["code"] == "SETTLEMENT_AFTER_MATURITY"


@pytest.mark.api
def test_cli_subcommands(tmp_path, capsys) -> None:
    rc_price = cli_main(
        [
            "price",
            "--coupon",
            "0.0825",
            "--issue",
            "2024-01-15",
            "--maturity",
            "2031-01-15",
            "--settlement",
            "2026-12-03",
            "--yield",
            "0.0861",
        ]
    )
    assert rc_price == 0
    out_p = json.loads(capsys.readouterr().out)
    assert out_p["clean_price"] > 90.0

    out_csv = tmp_path / "cli_out.csv"
    rc_batch = cli_main(["batch", "--input", "data/sample_bonds.csv", "--output", str(out_csv)])
    assert rc_batch == 0
    out_b = json.loads(capsys.readouterr().out)
    assert out_b["succeeded"] == 1000
    assert out_csv.exists()

    rc_verify = cli_main(["verify", "--json"])
    assert rc_verify == 0
    out_v = json.loads(capsys.readouterr().out)
    assert out_v["overall_passed"] is True

    rc_bench = cli_main(["bench", "--quick"])
    assert rc_bench == 0
    capsys.readouterr()

    rc_demo = cli_main(["demo", "--input", "data/sample_bonds.csv"])
    assert rc_demo == 0
    demo_out = capsys.readouterr().out
    assert "Sample Batch" in demo_out
    assert "Invariant Suite: 13/13 passed" in demo_out
