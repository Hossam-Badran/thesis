.PHONY: install smoke test
# Laptop: use the project venv (.venv, made by uv, has no pip of its own).
# Colab: no .venv, so plain `python` (Colab notebooks call pip directly anyway).
PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)

install:
	@if command -v uv >/dev/null 2>&1; then \
		uv pip install --python $(PY) -r requirements.txt; \
	else \
		$(PY) -m pip install -r requirements.txt; \
	fi
smoke:
	PY=$(PY) bash scripts/smoke.sh
test:
	$(PY) -m pytest -q tests
