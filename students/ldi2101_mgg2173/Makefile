ENV_NAME = neuralbandit-drift
PYTHON_VERSION = 3.12

SHELL = /bin/bash

# INPLACE=0 (default): original notebooks are not modified. INPLACE=1: overwrite them with their outputs.
INPLACE ?= 0

# Python of the Conda environment (used directly, so that no other Python on the system is used by mistake)
ENV_PYTHON = $$(conda info --base)/envs/$(ENV_NAME)/bin/python

.PHONY: install run

install:
	conda env remove --name $(ENV_NAME) --all -y || true
	conda create --name $(ENV_NAME) -y python=$(PYTHON_VERSION)
	$(ENV_PYTHON) -m pip install -r requirements.txt
	$(ENV_PYTHON) -m pip install ipykernel
	$(ENV_PYTHON) -c "import site; from pathlib import Path; Path(site.getsitepackages()[0], 'neuralbandit_drift.pth').write_text('$(CURDIR)\n')"
	$(ENV_PYTHON) -m ipykernel install --user --name $(ENV_NAME) --display-name "Python (NeuralBandit Drift)"

run:
	conda run --no-capture-output -n $(ENV_NAME) env INPLACE=$(INPLACE) bash run_pipeline.sh