.PHONY: setup check lint format format-check test typecheck audit demo validate-study wheel-check

DEMO_OUT ?= handoff-demo

setup:
	python -m pip install uv==0.13.13
	uv sync --frozen --extra dev

check: lint format-check typecheck test validate-study

lint:
	uv run --frozen --extra dev python -m ruff check scopebench scripts tests

format:
	uv run --frozen --extra dev python -m ruff format scopebench scripts tests

format-check:
	uv run --frozen --extra dev python -m ruff format --check scopebench scripts tests

test:
	uv run --frozen --extra dev python -m pytest -q

typecheck:
	uv run --frozen --extra dev python -m mypy scopebench

validate-study:
	uv run --frozen scopebench handoff validate-study

demo:
	uv run --frozen scopebench handoff demo --out "$(DEMO_OUT)"
	uv run --frozen scopebench handoff replay "$(DEMO_OUT)"

wheel-check:
	uv run --frozen --extra dev python -m pip wheel . --no-deps --wheel-dir dist
	uv run --frozen --extra dev python scripts/check_wheel.py "dist/scopebench-$$(uv version --short)-py3-none-any.whl"

audit:
	uv export --quiet --locked --no-dev --no-emit-project --format requirements.txt --output-file /tmp/scopebench-runtime-requirements.txt
	uv run --frozen --extra dev python -m pip_audit --require-hashes --disable-pip -r /tmp/scopebench-runtime-requirements.txt
