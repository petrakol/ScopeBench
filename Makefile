.PHONY: setup lint format test typecheck audit precommit-install precommit-run demo validate-study wheel-check

setup:
	python -m pip install uv==0.13.13
	uv sync --frozen --extra dev

lint:
	uv run --frozen --extra dev python -m ruff check scopebench scripts tests

format:
	uv run --frozen --extra dev python -m ruff format scopebench scripts tests

test:
	uv run --frozen --extra dev python -m pytest -q

typecheck:
	uv run --frozen --extra dev python -m mypy scopebench

audit:
	uv export --quiet --locked --no-dev --no-emit-project --format requirements.txt --output-file /tmp/scopebench-runtime-requirements.txt
	uv run --frozen --extra dev python -m pip_audit --require-hashes --disable-pip -r /tmp/scopebench-runtime-requirements.txt

precommit-install:
	uv run --frozen --extra dev pre-commit install

precommit-run:
	uv run --frozen --extra dev pre-commit run --all-files

demo:
	uv run --frozen scopebench handoff demo --out handoff-demo
	uv run --frozen scopebench handoff replay handoff-demo

validate-study:
	uv run --frozen scopebench handoff validate-study

wheel-check:
	uv run --frozen --extra dev python -m pip wheel . --no-deps --wheel-dir dist
	uv run --frozen --extra dev python scripts/check_wheel.py dist/scopebench-*.whl
