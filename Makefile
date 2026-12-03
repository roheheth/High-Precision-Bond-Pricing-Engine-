PYTHON ?= python
IMAGE_TAG ?= bondengine:latest
PORT ?= 8000

.PHONY: test verify bench bench-quick batch docker-build docker-run run clean

test:
	$(PYTHON) -m pytest -v

verify:
	$(PYTHON) -m bondengine.cli.main verify

bench:
	$(PYTHON) -m bench.run_bench

bench-quick:
	$(PYTHON) -m bench.run_bench --quick --no-write

batch:
	$(PYTHON) -m bondengine.cli.main batch --input data/sample_bonds.csv

docker-build:
	docker build -t $(IMAGE_TAG) .

docker-run: docker-build
	docker run --rm -p $(PORT):8000 $(IMAGE_TAG)

run:
	$(PYTHON) -m pytest -q
	$(PYTHON) -m bondengine.cli.main batch --input data/sample_bonds.csv
	$(PYTHON) -m bench.run_bench --quick --no-write
	$(PYTHON) -m bondengine.cli.main verify
	$(PYTHON) -m uvicorn bondengine.api.app:app --host 0.0.0.0 --port $(PORT)

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('.pytest_cache'), pathlib.Path('.hypothesis')]]; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
