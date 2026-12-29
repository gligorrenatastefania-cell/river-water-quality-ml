PY ?= python
export PYTHONPATH := src

.PHONY: all data evaluate figures compare test

all: evaluate figures test

# Only needed to rebuild data/processed/ from scratch (about 14 GB of downloads, ~30 minutes).
data:
	$(PY) -m rwq.download
	$(PY) -m rwq.build_dataset
	$(PY) -m rwq.landcover
	$(PY) -m rwq.upstream
	$(PY) -m rwq.rain

evaluate:
	$(PY) -m rwq.evaluate

figures:
	$(PY) -m rwq.figures

compare:
	$(PY) -m rwq.comparisons

test:
	$(PY) -m pytest -q tests
