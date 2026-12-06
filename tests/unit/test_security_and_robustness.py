"""Security, memory, concurrency, XSS/CSP, and HTTP status-code tests (Task 7)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request

import pytest
from fastapi.testclient import TestClient

from bondengine.api.app import _HEAVY_ENDPOINT_SEM, app
from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.pricing.curve import ZeroCurve


SAMPLE_TS = {
    "identifier": "SEC-01",
    "currency": "INR",
    "face_value": 100.0,
    "coupon_rate": 0.08,
    "frequency": 2,
    "day_count": "ACT/365F",
    "issue_date": "2024-01-15",
    "maturity_date": "2031-01-15",
    "business_day_convention": "Modified Following",
    "end_of_month": True,
}


@pytest.mark.api
def test_7a_curve_json_rejects_file_paths_and_handles_from_json_file(tmp_path) -> None:
    secret_file = tmp_path / "secret.json"
    secret_file.write_text(
        json.dumps(
            {
                "name": "FILE-CURVE",
                "as_of_date": "2026-12-03",
                "points": [{"tenor": 1.0, "rate": 0.07}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(BondEngineError) as exc_info:
        ZeroCurve.from_json(str(secret_file))
    assert exc_info.value.code == ErrorCode.INVALID_CURVE

    with pytest.raises(BondEngineError) as etc_exc:
        ZeroCurve.from_json("/etc/passwd")
    assert etc_exc.value.code == ErrorCode.INVALID_CURVE

    loaded = ZeroCurve.from_json_file(secret_file)
    assert loaded.name == "FILE-CURVE"

    client = TestClient(app)
    csv_text = "\n".join(Path("data/sample_bonds.csv").read_text(encoding="utf-8").splitlines()[:3])
    r = client.post(
        "/batch",
        files={"file": ("sub.csv", csv_text.encode("utf-8"), "text/csv")},
        data={"curve_json": "/etc/passwd"},
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == ErrorCode.INVALID_CURVE.value


@pytest.mark.api
def test_7b_seed_bounds_rejected_with_422() -> None:
    from bondengine.cli.main import main as cli_main

    client = TestClient(app)
    assert client.get("/verify?seed=-5").status_code == 422
    assert client.get("/verify?seed=4294967296").status_code == 422
    assert client.get("/verify?seed=true").status_code == 422
    assert client.get("/verify?seed=42.0").status_code == 422
    assert client.get("/verify?seed=42.5").status_code == 422
    assert client.get("/verify?seed=abc").status_code == 422
    assert client.get("/verify?seed=").status_code == 422
    assert client.get("/samples/demand?seed=-1").status_code == 422
    assert client.get("/samples/demand?seed=true").status_code == 422
    assert client.get("/samples/demand?seed=42.0").status_code == 422
    assert client.get("/samples/demand?seed=").status_code == 422

    base_dem = {
        "prices": [95.0, 97.0, 99.0],
        "quantities": [1200.0, 1140.0, 1085.0],
    }
    # Reject negative, huge (>= 2**32), bool, float, string, null on JSON seed
    for bad_seed in (-5, 4294967296, True, False, 42.0, 42.5, "42", None):
        r_dem = client.post("/elasticity/demand", json={**base_dem, "seed": bad_seed})
        assert r_dem.status_code == 422, f"Expected 422 for seed={bad_seed!r}, got {r_dem.status_code}"

    # Valid boundary seeds (0 and 2**32 - 1) succeed
    for ok_seed in (0, 4294967295):
        r_ok = client.post("/elasticity/demand", json={**base_dem, "seed": ok_seed, "n_bootstrap": 20})
        assert r_ok.status_code == 200
        assert r_ok.json()["seed"] == ok_seed

    # CLI verify --seed must reject out-of-range, bool, float, or non-integer cleanly
    for bad_cli_seed in ("-1", "4294967296", "42.0", "true", "abc"):
        with pytest.raises(SystemExit) as exc:
            cli_main(["verify", "--seed", bad_cli_seed])
        assert exc.value.code == 2


@pytest.mark.unit
def test_7c_bootstrap_matrix_cap_422_and_chunked_rss_under_300mb() -> None:
    client = TestClient(app)
    r_big = client.post(
        "/elasticity/demand",
        json={
            "prices": [float(80 + (i % 40)) for i in range(50_000)],
            "quantities": [float(1000 - (i % 40) * 5) for i in range(50_000)],
            "n_bootstrap": 5000,
        },
    )
    assert r_big.status_code == 422

    # n_bootstrap single-parameter cap (> 5000) and strict integer checks
    small_payload = {"prices": [95.0, 97.0, 99.0], "quantities": [1200.0, 1140.0, 1085.0]}
    for bad_nb in (9, 5001, True, 100.5, "100"):
        assert client.post("/elasticity/demand", json={**small_payload, "n_bootstrap": bad_nb}).status_code == 422
    for ok_nb in (10, 5000):
        assert client.post("/elasticity/demand", json={**small_payload, "n_bootstrap": ok_nb}).status_code == 200

    # Subprocess peak-RSS check on 10,000 observations x 1,000 bootstraps
    script = (
        "import sys, tracemalloc; sys.path.insert(0, 'src'); "
        "import numpy as np; "
        "from bondengine.elasticity.demand_fit import fit_demand_elasticity; "
        "rng = np.random.default_rng(42); "
        "p = rng.uniform(90.0, 110.0, size=10_000); "
        "q = 10000.0 * (p ** -1.5) * rng.uniform(0.95, 1.05, size=10_000); "
        "tracemalloc.start(); "
        "res = fit_demand_elasticity(p, q, seed=42, n_bootstrap=1000); "
        "cur, peak = tracemalloc.get_traced_memory(); "
        "tracemalloc.stop(); "
        "rss_mb = peak / (1024 * 1024); "
        "print(f'{rss_mb:.2f}'); "
        "assert res.n_observations == 10000; "
        "assert rss_mb < 300.0, f'Peak traced memory too high: {rss_mb} MB'"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    peak_mb = float(proc.stdout.strip())
    assert peak_mb < 300.0


@pytest.mark.api
def test_7d_concurrency_semaphore_503_and_uvicorn_health_nonblocking() -> None:
    client = TestClient(app)

    # 1. Verify semaphore returns 503 + Retry-After when 2 permits are held
    assert _HEAVY_ENDPOINT_SEM.acquire(blocking=False)
    assert _HEAVY_ENDPOINT_SEM.acquire(blocking=False)
    try:
        r_busy = client.get("/verify?seed=101")
        assert r_busy.status_code == 503
        assert r_busy.headers.get("retry-after") == "1"
    finally:
        _HEAVY_ENDPOINT_SEM.release()
        _HEAVY_ENDPOINT_SEM.release()

    # 2. Verify real Uvicorn /health stays < 250 ms while a heavy /batch request is in flight
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    env = dict(os.environ)
    env["PYTHONPATH"] = f"src{os.pathsep}{env.get('PYTHONPATH', '')}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "bondengine.api.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        ready = False
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=0.5) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.1)
        assert ready, "Uvicorn server did not become ready"

        csv_bytes = Path("data/sample_bonds.csv").read_bytes()
        batch_status: list[int] = []

        def _send_heavy_batch() -> None:
            payload = {
                "items": [
                    {
                        "term_sheet": SAMPLE_TS,
                        "settlement_date": "2026-12-03",
                        "yield_value": 0.08 + (i % 10) * 0.001,
                    }
                    for i in range(5000)
                ]
            }
            req = urllib.request.Request(
                f"{base_url}/batch",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                batch_status.append(resp.status)

        t = threading.Thread(target=_send_heavy_batch)
        t.start()
        time.sleep(0.05)

        t0 = time.perf_counter()
        with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as hresp:
            assert hresp.status == 200
        health_ms = (time.perf_counter() - t0) * 1000.0
        t.join(timeout=20.0)
        assert batch_status == [200]
        assert health_ms < 250.0, f"/health blocked: {health_ms:.2f} ms"
        assert len(csv_bytes) > 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.mark.api
def test_7e_csp_nosniff_and_xss_escaping() -> None:
    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    csp = r_home.headers.get("content-security-policy", "")
    assert "default-src 'self'" in csp
    assert "script-src 'self'" in csp
    assert r_home.headers.get("x-content-type-options") == "nosniff"

    # Batch preserves verbatim identifier in JSON; verify UI app.js wraps all sinks with escapeHtml
    xss_id = '<img src=x onerror="alert(1)">'
    r_batch = client.post(
        "/batch",
        json={"items": [{"term_sheet": {**SAMPLE_TS, "identifier": xss_id}, "settlement_date": "2026-12-03", "yield_value": 0.08}]},
    )
    assert r_batch.status_code == 200
    assert r_batch.json()["results"][0]["identifier"] == xss_id

    js_text = Path("src/bondengine/ui/static/app.js").read_text(encoding="utf-8")
    assert "function escapeHtml(" in js_text
    # Ensure identifier and error fields are escaped before innerHTML interpolation
    assert "escapeHtml(r.identifier)" in js_text
    assert "escapeHtml(errText)" in js_text
    assert "escapeHtml(data.name)" in js_text
    assert "escapeHtml(inv.name)" in js_text
    assert 'global-error-msg").textContent' in js_text
    assert 'global-error-hint").textContent' in js_text
    # Audit every innerHTML assignment block in app.js
    in_html_block = False
    for line_no, line in enumerate(js_text.splitlines(), 1):
        if ".innerHTML =" in line:
            in_html_block = not line.rstrip().endswith(";")
        elif in_html_block and line.rstrip().endswith(";"):
            in_html_block = False
        if (".innerHTML =" in line or in_html_block) and "${" in line:
            # Extract each ${...} expression and ensure it either calls escapeHtml( or only selects static badge HTML
            exprs = re.findall(r"\$\{([^}]+)\}", line)
            for expr in exprs:
                if "badge-" in expr and "<span" in expr:
                    continue
                assert "escapeHtml(" in expr or expr.strip() == "badge", (
                    f"Unescaped template interpolation in innerHTML at app.js:{line_no}: {expr}"
                )


@pytest.mark.api
def test_7f_http_status_422_business_errors_vs_400_transport() -> None:
    client = TestClient(app)

    # NO_YIELD_SOLUTION -> 422
    r_nys = client.post(
        "/yield",
        json={
            "term_sheet": SAMPLE_TS,
            "settlement_date": "2026-12-03",
            "price": -50.0,
            "is_clean": False,
        },
    )
    assert r_nys.status_code == 422
    assert r_nys.json()["error"]["code"] == ErrorCode.NO_YIELD_SOLUTION.value

    # INVALID_DAYCOUNT -> 422
    r_dc = client.post(
        "/price",
        json={
            "term_sheet": {**SAMPLE_TS, "day_count": "BAD/DC"},
            "settlement_date": "2026-12-03",
            "yield_value": 0.08,
        },
    )
    assert r_dc.status_code == 422
    assert r_dc.json()["error"]["code"] == ErrorCode.UNSUPPORTED_DAYCOUNT.value

    # Malformed non-UTF-8 CSV upload -> 400
    r_bad_bytes = client.post(
        "/batch",
        files={"file": ("bad.csv", b"\xff\xfe\x00\x80", "text/csv")},
    )
    assert r_bad_bytes.status_code == 400
