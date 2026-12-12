.PHONY: test demo all analyze paper
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
WORKERS ?= 2
test:
	python -m unittest discover -s tests -v
demo:
	python -m src.experiment --config configs/demo.json --workers 1
all:
	WORKERS=$(WORKERS) bash run_all.sh
analyze:
	python scripts/summarize.py results/main results/sensitivity results/reproduction results/reproduction_literal_ips results/cover_ablation results/validation_v2 results/matched_ips
	python scripts/make_figures.py
	python scripts/make_tables.py
paper:
	cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
