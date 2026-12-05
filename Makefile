PYTHON := $(shell command -v python3 2>/dev/null || command -v python 2>/dev/null || echo python)

.PHONY: run test stress benchmark docker-run

run:
	$(PYTHON) -c "import numpy, scipy, pandas, pydantic" 2>/dev/null || $(PYTHON) -m pip install --no-cache-dir -r requirements.txt
	$(PYTHON) -m src.cli run

test:
	$(PYTHON) -m pytest tests/

stress:
	$(PYTHON) -m src.cli stress

benchmark:
	$(PYTHON) -m src.cli benchmark

docker-run:
	docker build -t yubi-apm-p5 . && docker run --rm yubi-apm-p5
