PY ?= python
DATASET_DIR ?= ../transmobil_dataset/transmobil_dataset

.PHONY: data train calibrate experiment evaluate serve dashboard replay lint test

data:
	mkdir -p data/raw
	cp $(DATASET_DIR)/*.csv $(DATASET_DIR)/*.parquet data/raw/
	$(PY) -m transmobil.data

train:
	$(PY) -m transmobil.quantile

calibrate:
	$(PY) -m transmobil.conformal

experiment:
	$(PY) -m transmobil.conformal.experiment

evaluate:
	$(PY) -m transmobil.metrics

serve:
	uvicorn transmobil.api.app:app --reload

dashboard:
	streamlit run dashboard/streamlit_app.py

replay:
	$(PY) -m transmobil.api.replay

lint:
	ruff check .
	ruff format --check .
	mypy src/transmobil/conformal src/transmobil/agent src/transmobil/data src/transmobil/metrics tests

test:
	pytest
