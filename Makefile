PY ?= python
export PYTHONPATH := src

.PHONY: all data evaluate figures test

all: evaluate figures test

# Only needed to rebuild data/processed/ from scratch (GRQA 1.2 GB + WorldCover ~200 MB downloads).
data:
	$(PY) -m rwq.download
	$(PY) -m rwq.build_dataset
	$(PY) -m rwq.landcover

evaluate:
	$(PY) -m rwq.evaluate

figures:
	$(PY) -m rwq.figures

test:
	$(PY) -m pytest -q tests
