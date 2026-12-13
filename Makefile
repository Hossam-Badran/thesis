.PHONY: install smoke test
install:
	pip install -r requirements.txt
smoke:
	bash scripts/smoke.sh
test:
	pytest -q tests
