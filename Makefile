.PHONY: run test rebuild-reference rebuild-2yr rebuild-6yr clean

PYTHON ?= python3

run:
	PYTHONPATH=src $(PYTHON) -m snap_outage.cli run-all

test:
	PYTHONPATH=src $(PYTHON) -m pytest -v

rebuild-reference:
	PYTHONPATH=src $(PYTHON) -m snap_outage.prepare --rebuild-reference

rebuild-2yr:
	PYTHONPATH=src $(PYTHON) -m snap_outage.prepare --stream --start-year 2023 --end-year 2025 --also-midnight

rebuild-6yr:
	PYTHONPATH=src $(PYTHON) -m snap_outage.prepare --stream --start-year 2019 --end-year 2025 --also-midnight

clean:
	rm -rf .pytest_cache src/**/__pycache__ tests/__pycache__
