test:
	uv run pytest tests/ -v --cov=. --cov-report=html --cov-report=term-missing

test-unit:
	uv run pytest tests/test_utils.py tests/test_engine.py -v

test-integ:
	uv run pytest tests/test_integration.py -v

lint:
	uv run ruff check .

format:
	uv run ruff format .

check-types:
	uv run mypy . --ignore-missing-imports

check-all: format lint check-types test-unit
	@echo "✅ All checks passed!"

run-dev:
	streamlit run app.py

# --- cleanup ---
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	rm -rf htmlcov/
	rm -rf .coverage
	@echo "Cleaned build artifacts."

reset_db: rm -r chroma_db_gdpr/*
