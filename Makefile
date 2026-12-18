PYTHON ?= python
export PYTHONHASHSEED ?= 42

.PHONY: reproduce test audit features evaluate figures map

reproduce:
	PYTHONHASHSEED=42 $(PYTHON) -m snowml run --all

test:
	PYTHONHASHSEED=42 $(PYTHON) -m pytest

audit:
	PYTHONHASHSEED=42 $(PYTHON) -m snowml audit

features:
	PYTHONHASHSEED=42 $(PYTHON) -m snowml features

evaluate:
	PYTHONHASHSEED=42 $(PYTHON) -m snowml evaluate

figures:
	PYTHONHASHSEED=42 $(PYTHON) -m snowml figures

map:
	PYTHONHASHSEED=42 $(PYTHON) -m snowml map --grids-root "$${GRIDS_ROOT:?set GRIDS_ROOT to the directory with the DEM, slope, aspect, ndsi, and hrrr grids}"
