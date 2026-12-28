PY ?= python
export PYTHONPATH := src

.PHONY: all data evaluate figures test

all: evaluate figures test

# Only needed to rebuild data/processed/samples.parquet from the raw archive (1.2 GB download).
data:
	$(PY) -m rwq.download
	$(PY) -m rwq.build_dataset

evaluate:
	$(PY) -m rwq.evaluate

figures:
	$(PY) -m rwq.figures

test:
	$(PY) -m pytest -q tests
