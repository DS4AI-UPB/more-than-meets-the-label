PY ?= python

.PHONY: install install-gpu test test-fast lint format demo demo-raw prepare plan pilot status annotations verify \
        embed themes finetune run tables figures report all clean

install:
	$(PY) -m pip install -r requirements-dev.txt && $(PY) -m pip install -e . --no-deps

install-gpu:
	$(PY) -m pip install -r requirements-gpu.txt -r requirements-dev.txt && $(PY) -m pip install -e . --no-deps

test:
	$(PY) -m pytest -q

test-fast:
	$(PY) -m pytest -q -m "not slow"

lint:
	ruff check src tests scripts && ruff format --check src scripts

format:
	ruff check --fix src scripts && ruff format src scripts

demo:
	$(PY) -m rona_outlets demo /tmp/rona-outlets-demo

demo-raw:
	$(PY) -m rona_outlets demo /tmp/rona-outlets-demo-raw --from-raw

prepare:
	$(PY) -m rona_outlets clean && $(PY) -m rona_outlets verify corpus

plan:
	$(PY) -m rona_outlets annotate plan

pilot:
	$(PY) -m rona_outlets annotate run --limit 200

status:
	$(PY) -m rona_outlets annotate status

annotations:
	$(PY) -m rona_outlets annotate tables && $(PY) -m rona_outlets verify annotations

verify:
	$(PY) -m rona_outlets verify

embed:
	$(PY) -m rona_outlets embed

themes:
	$(PY) -m rona_outlets themes

finetune:
	$(PY) -m rona_outlets finetune

run:
	$(PY) -m rona_outlets run --resume

tables:
	$(PY) -m rona_outlets tables

figures:
	$(PY) -m rona_outlets figures

report:
	$(PY) -m rona_outlets report

all: run tables figures report

clean:
	rm -rf results .pytest_cache .ruff_cache
