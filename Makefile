# 655 empirical study: experiments, tests and figures.   Usage: make <target> [ARGS="..."]
# Run from the repository root. Needs Python >= 3.11 (and make; README.md lists the plain-Python commands).
#
# Setup
#   make install                create .venv and install the pinned requirements.txt
#                               (pick the interpreter with SYSTEM_PYTHON, e.g. make install SYSTEM_PYTHON=python3.12)
# Tests
#   make test                   pytest suite (about 30 s)
#   make repro                  the reproducibility and seed-independence tests (about 10 s)
# Figures and report (from the saved results in results/, nothing is rerun)
#   make figures                redraw every figure: report/figures/*.pdf and the PNGs in results/ (seconds)
#   make report                 compile report/report.tex (needs pdflatex)
# Experiments (settings in configs/*.toml, outputs in results/; times measured with 6 workers on 8 CPUs)
#   make true-values            random walk and maze true value plots (seconds)
#   make compare-bases          Fourier vs polynomial, Figure 9.5, evaluation seeds 1000-1029 (about 3 min)
#   make compare-bases-tuned    the same at each basis's best step size from step-size-study (about 3 min)
#   make step-size-study        every basis and order x 31 step sizes, tuning seeds 0-29 (6 min on 62 workers)
#   make maze-compare-bases     maze: TD(0), Fourier vs polynomial, evaluation seeds 1000-1029 (about 35 min)
#   make maze-compare-bases-tuned  the same with each (basis, order) at its best step size (about 31 min)
#   make maze-step-size-study   maze: TD(0), both bases x orders 5/10/20 x 41 step sizes (2 h on 62 workers)
# Groups
#   make quick                  every experiment and figure with tiny settings into results/quick/ (about 1 min)
#   make fast                   test + every experiment except the two step-size studies + figures (about 75 min)
#   make all                    test + every experiment + figures (many hours on a laptop)
#   make clean                  delete the scratch outputs in results/quick
#   make clean-all              delete ALL of results/ (committed to git: restore with git checkout -- results)
#                               and the __pycache__ folders
#
# Every experiment target passes ARGS through:   make compare-bases ARGS="--seeds 3 --episodes 500"
# Recipes call only Python, so they work from PowerShell, cmd, Git Bash, macOS and Linux.

ifeq ($(OS),Windows_NT)
  VENV_PYTHON := .venv/Scripts/python.exe
  SYSTEM_PYTHON ?= python
else
  VENV_PYTHON := .venv/bin/python
  SYSTEM_PYTHON ?= python3
endif
# The venv's interpreter; give PYTHON=... on the make command line to use another one.
PYTHON := $(VENV_PYTHON)
ARGS ?=

QUICK_OUT := results/quick
QUICK := --seeds 2 --episodes 30 --workers 2

.DEFAULT_GOAL := help
.PHONY: help venv install test true-values compare-bases compare-bases-tuned step-size-study \
        maze-compare-bases maze-compare-bases-tuned maze-step-size-study figures report quick fast all repro clean clean-all

help:
	@$(SYSTEM_PYTHON) -c "import itertools; [print(l[2:]) for l in itertools.takewhile(lambda l: l.startswith('#'), open('Makefile', encoding='utf-8').read().splitlines())]"

# --- setup -------------------------------------------------------------------------

venv:
	$(SYSTEM_PYTHON) -c "import sys; sys.exit('Python 3.11 or newer is needed, found ' + sys.version.split()[0]) if sys.version_info < (3, 11) else None"
	$(SYSTEM_PYTHON) -m venv .venv

install: venv
	$(PYTHON) -m pip install -r requirements.txt

# --- tests -------------------------------------------------------------------------

test:
	$(PYTHON) -m pytest $(ARGS)

# --- experiments (settings in configs/*.toml) --------------------------------------

true-values:
	$(PYTHON) -m env.plot_random_walk $(ARGS)
	$(PYTHON) -m env.plot_maze $(ARGS)

compare-bases:
	$(PYTHON) -m experiments.compare_bases $(ARGS)

compare-bases-tuned:
	$(PYTHON) -m experiments.compare_bases --config configs/compare_bases_tuned.toml $(ARGS)

step-size-study:
	$(PYTHON) -m experiments.step_size_study $(ARGS)

maze-compare-bases:
	$(PYTHON) -m experiments.maze_compare_bases $(ARGS)

maze-compare-bases-tuned:
	$(PYTHON) -m experiments.maze_compare_bases --config configs/maze_compare_bases_tuned.toml $(ARGS)

maze-step-size-study:
	$(PYTHON) -m experiments.maze_step_size_study $(ARGS)

# --- report ------------------------------------------------------------------------

figures:
	$(PYTHON) -m experiments.make_figures $(ARGS)

report:
	$(PYTHON) report/build.py

# --- groups ------------------------------------------------------------------------

quick:
	$(PYTHON) -m env.plot_random_walk --out $(QUICK_OUT)/figures/random_walk_true_value.png
	$(PYTHON) -m env.plot_maze --out $(QUICK_OUT)/figures/maze_true_value.png
	$(PYTHON) -m experiments.compare_bases $(QUICK) --orders 3 5 --out-dir $(QUICK_OUT)/compare_bases
	$(PYTHON) -m experiments.step_size_study $(QUICK) --orders 3 --alpha-min 1e-4 --alpha-max 1e-3 --alphas-per-decade 2 --out-dir $(QUICK_OUT)/step_size_study
	$(PYTHON) -m experiments.maze_compare_bases $(QUICK) --orders 2 3 --out-dir $(QUICK_OUT)/maze_compare_bases
	$(PYTHON) -m experiments.maze_step_size_study $(QUICK) --orders 3 --alpha-min 1e-3 --alpha-max 1e-1 --alphas-per-decade 1 --out-dir $(QUICK_OUT)/maze_step_size_study
	$(PYTHON) -m experiments.make_figures --compare-bases $(QUICK_OUT)/compare_bases/errors.npz --compare-bases-tuned $(QUICK_OUT)/compare_bases/errors.npz --step-size-study $(QUICK_OUT)/step_size_study/results.npz --maze $(QUICK_OUT)/maze_compare_bases/errors.npz --maze-tuned $(QUICK_OUT)/maze_compare_bases/errors.npz --maze-step-size $(QUICK_OUT)/maze_step_size_study/results.npz --out-dir $(QUICK_OUT)/report_figures --png-dir $(QUICK_OUT)/figures

fast: test true-values compare-bases compare-bases-tuned maze-compare-bases maze-compare-bases-tuned figures

all: test true-values compare-bases compare-bases-tuned maze-compare-bases maze-compare-bases-tuned \
     step-size-study maze-step-size-study figures

# --- reproducibility ---------------------------------------------------------------
# Same seed -> bit-identical runs; 1 or 3 workers -> identical arrays; seed sets disjoint.

repro:
	$(PYTHON) -m pytest tests/test_reproducibility.py -v

clean:
	$(PYTHON) -c "import shutil; shutil.rmtree('$(QUICK_OUT)', ignore_errors=True)"

clean-all:
	$(PYTHON) -c "import shutil; shutil.rmtree('results', ignore_errors=True)"
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(d, ignore_errors=True) for d in pathlib.Path('.').rglob('__pycache__') if '.venv' not in d.parts]"