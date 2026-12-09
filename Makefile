CONFIG ?= configs/default.yaml
PY ?= python

.PHONY: install data-airbus data-ais train eval infer fuse compress app test

install:
	pip install -r requirements.txt && pip install -e .

data-airbus:          ## needs ~/.kaggle/kaggle.json and accepted competition rules
	bash scripts/download_airbus.sh

data-ais:             ## e.g. make data-ais START=2024-03-01 END=2024-05-31
	$(PY) scripts/download_ais.py --start $(START) --end $(END) --out data/ais

train:
	$(PY) -m dvd.train --config $(CONFIG)

eval:
	$(PY) -m dvd.evaluate --config $(CONFIG)

infer:
	$(PY) -m dvd.inference.sentinel2 --config $(CONFIG)

fuse:
	$(PY) -m dvd.fusion.match --config $(CONFIG)

compress:
	$(PY) -m dvd.compression.benchmark --config $(CONFIG)

app:
	streamlit run app/streamlit_app.py

test:
	pytest -q
