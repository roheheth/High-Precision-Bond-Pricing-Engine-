PYTHON ?= python3
VENV ?= .venv
VENV_PYTHON := $(VENV)/bin/python
PYTHON_EXEC := $(if $(wildcard $(VENV_PYTHON)),$(VENV_PYTHON),$(PYTHON))
IMAGE_TAG ?= bondengine:latest
PORT ?= 8000

export PYTHONPATH := $(CURDIR)/src:$(CURDIR)

.PHONY: venv install install-dev test verify bench bench-quick batch demo docker-build docker-run run clean

venv:
	@if [ ! -x "$(VENV_PYTHON)" ]; then $(PYTHON) -m venv "$(VENV)"; fi

install: venv
	"$(VENV_PYTHON)" -m pip install --no-cache-dir --require-hashes --no-deps -r requirements.lock
	"$(VENV_PYTHON)" -c "import os, site, pathlib; pathlib.Path(site.getsitepackages()[0], 'bondengine.pth').write_text(os.getcwd() + '/src\n' + os.getcwd() + '\n')"

install-dev: install
	"$(VENV_PYTHON)" -m pip install --no-cache-dir --require-hashes --no-deps -r requirements-dev.lock

test:
	"$(PYTHON_EXEC)" -m pytest -v

verify:
	"$(PYTHON_EXEC)" -m bondengine.cli.main verify

bench:
	"$(PYTHON_EXEC)" -m bench.run_bench

bench-quick:
	"$(PYTHON_EXEC)" -m bench.run_bench --quick --no-write

batch:
	"$(PYTHON_EXEC)" -m bondengine.cli.main batch --input data/sample_bonds.csv

demo:
	"$(PYTHON_EXEC)" -m bondengine.cli.main demo

docker-build:
	docker build -t "$(IMAGE_TAG)" .

docker-run: docker-build
	docker run --rm -p "$(PORT)":8000 "$(IMAGE_TAG)"

run: install-dev
	"$(VENV_PYTHON)" -m pytest -q
	"$(VENV_PYTHON)" -m bondengine.cli.main demo
	"$(VENV_PYTHON)" -m uvicorn bondengine.api.app:app --host 0.0.0.0 --port "$(PORT)"

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('.pytest_cache'), pathlib.Path('.hypothesis'), pathlib.Path('.venv')]]; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
