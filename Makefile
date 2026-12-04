# NiftyPulse Makefile
# Run from the niftypulse/ directory

PYTHON = python
CONFIG = configs/config.yaml

.PHONY: all install data features train backtest live app test clean

all: install data features train backtest

install:
	pip install -r requirements.txt

## Step 1: collect data (pilot 50 stocks, 1d only initially)
data:
	$(PYTHON) scripts/step1_collect_data.py --config $(CONFIG) --tf 1d
	$(PYTHON) scripts/step1_collect_data.py --config $(CONFIG) --tf 1h
	$(PYTHON) scripts/step1_collect_data.py --config $(CONFIG) --tf 15m
	$(PYTHON) scripts/step1_collect_data.py --config $(CONFIG) --tf 5m

## Step 2: build features and labels
features:
	$(PYTHON) scripts/step2_build_features.py --config $(CONFIG) --tf 1d
	$(PYTHON) scripts/step2_build_features.py --config $(CONFIG) --tf 1h
	$(PYTHON) scripts/step2_build_features.py --config $(CONFIG) --tf 15m
	$(PYTHON) scripts/step2_build_features.py --config $(CONFIG) --tf 5m

## Step 3: train LightGBM model
train:
	$(PYTHON) scripts/step3_train_lgbm.py --config $(CONFIG) --tf 1d --horizon 1
	$(PYTHON) scripts/step3_train_lgbm.py --config $(CONFIG) --tf 1h --horizon 1
	$(PYTHON) scripts/step3_train_lgbm.py --config $(CONFIG) --tf 15m --horizon 1
	$(PYTHON) scripts/step3_train_lgbm.py --config $(CONFIG) --tf 5m --horizon 1

## Step 4: run backtest with costs
backtest:
	$(PYTHON) scripts/step4_backtest.py --config $(CONFIG) --tf 1d --horizon 1

## Step 7: start live paper-trading loop (run manually in terminal)
live:
	$(PYTHON) scripts/step7_live_loop.py --config $(CONFIG)

## Step 8: start API
api:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

## Step 8: start Streamlit dashboard
app:
	streamlit run app/dashboard.py

## Run all tests
test:
	$(PYTHON) -m pytest tests/ -v --tb=short

## Clean generated data (keep raw downloads)
clean-processed:
	rm -rf data/processed

clean-models:
	rm -rf models/

clean: clean-processed clean-models
