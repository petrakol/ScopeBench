.PHONY: check static lint format format-check test typecheck audit demo validate-study wheel-check package-check

DEMO_OUT ?= handoff-demo
TEST_ARGS ?=

check: static test validate-study

static: lint format-check typecheck

lint:
	uv run --frozen --extra dev python -m ruff check scopebench scripts tests

format:
	uv run --frozen --extra dev python -m ruff format scopebench scripts tests

format-check:
	uv run --frozen --extra dev python -m ruff format --check scopebench scripts tests

test:
	uv run --frozen --extra dev python -m pytest -q $(TEST_ARGS)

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

package-check:
	uv build --out-dir dist
	uv run --frozen --extra dev python -m scripts.check_package "dist/scopebench-$$(uv version --short)-py3-none-any.whl" "dist/scopebench-$$(uv version --short).tar.gz"

audit:
	uv run --frozen --extra dev python scripts/audit_dependencies.py
