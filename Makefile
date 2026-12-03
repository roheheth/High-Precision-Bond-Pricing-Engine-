PYTHON ?= python
IMAGE_TAG ?= bondengine:latest

.PHONY: test docker-build run clean

test:
	$(PYTHON) -m pytest -v

docker-build:
	docker build -t $(IMAGE_TAG) .

run:
	$(PYTHON) -m pytest -q
	@echo "Phase 1 domain tests complete."

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('.pytest_cache'), pathlib.Path('.hypothesis')]]; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
