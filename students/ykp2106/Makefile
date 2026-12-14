PYTHON ?= python3.11
VENV := .venv
BIN := $(VENV)/bin
SMOKE ?= 0
export SMOKE

# Everything, in order: install, both downloads, tests, all experiments, then figures and tables.
# SMOKE=1 make all runs the experiments at tiny scale into results/smoke*/ (setup, data and test are unchanged).
# Each step runs as its own make invocation so the order holds even under make -j.
all:
	$(MAKE) setup
	$(MAKE) data
	$(MAKE) data-routerbench
	$(MAKE) test
	$(MAKE) reproduce
	$(MAKE) extension
	$(MAKE) extension-ablations
	$(MAKE) figures

.PHONY: all setup data data-routerbench test reproduce extension extension-ablations figures paper paper-check overleaf clean

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt
	$(BIN)/pip install -e .

data:
	$(BIN)/python -c "from src.envs.covertype import load_covertype; load_covertype()"

data-routerbench:
	$(BIN)/python -c "from src.envs.routerbench_data import load_routerbench; load_routerbench()"

test:
	$(BIN)/pytest

reproduce: data
	@status=0; $(BIN)/python experiments/launch_reproduction.py --config experiments/configs/reproduction.yaml || status=$$?; \
	$(BIN)/python experiments/check_reproduction.py --config experiments/configs/reproduction.yaml; \
	exit $$status

extension: data-routerbench
	@status=0; sstatus=0; \
	$(BIN)/python experiments/launch_extension.py --config experiments/configs/extension.yaml || status=$$?; \
	$(BIN)/python experiments/summarize_extension.py --config experiments/configs/extension.yaml || sstatus=$$?; \
	if [ $$status -ne 0 ]; then exit $$status; fi; exit $$sstatus

extension-ablations: data-routerbench
	@status=0; sstatus=0; \
	$(BIN)/python experiments/launch_extension.py --config experiments/configs/extension_ablations.yaml || status=$$?; \
	$(BIN)/python experiments/summarize_extension.py --config experiments/configs/extension_ablations.yaml || sstatus=$$?; \
	if [ $$status -ne 0 ]; then exit $$status; fi; exit $$sstatus

# SMOKE=1 (exported above) makes every script read results/smoke*/ and write there, never to figures/ or paper/.
figures:
	$(BIN)/python experiments/plot_fig1.py --config experiments/configs/reproduction.yaml
	$(BIN)/python experiments/plot_routing.py
	$(BIN)/python experiments/make_tables.py

# Needs a LaTeX install with acmart; otherwise use `make overleaf` and compile on Overleaf.
paper: figures paper-check
	latexmk -pdf -cd paper/main.tex

# Static checks (citations, labels, inputs, figures, empty sections); no LaTeX needed.
paper-check:
	$(BIN)/python experiments/check_paper.py paper/main.tex

# Zip for Overleaf: paper sources at the root of the zip, figures/*.pdf in figures/.
# The unzipped tree is re-checked so a file missing from the zip fails the build.
overleaf: figures paper-check
	@rm -rf paper_overleaf.zip .overleaf_tmp && mkdir -p .overleaf_tmp/figures
	cp paper/main.tex paper/refs.bib .overleaf_tmp/
	cp -R paper/sections paper/tables .overleaf_tmp/
	cp figures/*.pdf .overleaf_tmp/figures/
	cd .overleaf_tmp && zip -qr ../paper_overleaf.zip . -x '*.DS_Store'
	@rm -rf .overleaf_tmp
	@$(BIN)/python experiments/check_paper.py --zip paper_overleaf.zip || { rm -f paper_overleaf.zip; exit 1; }
	@echo "Wrote paper_overleaf.zip"

clean:
	rm -rf $(VENV) .pytest_cache *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
