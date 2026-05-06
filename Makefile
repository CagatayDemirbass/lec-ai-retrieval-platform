.PHONY: setup setup-semantic setup-ui run-ui prepare-data verify-data clean

setup:
	uv sync --extra dev

setup-semantic:
	uv sync --extra dev --extra semantic

setup-ui:
	uv sync --extra dev --extra ui

run-ui:
	uv run retrieval-ui

prepare-data:
	python3 scripts/prepare_raw_corpus.py

verify-data:
	python3 scripts/verify_downloads.py

clean:
	rm -rf .venv .pytest_cache .ruff_cache dist build *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
