# 655 empirical study: experiments, tests and figures.   Usage: make <target> [ARGS="..."]
#
# Setup
#   make install                create .venv and install the pinned requirements.txt
# Tests
#   make test                   pytest suite (about 30 s)
#   make repro                  rerun small experiments with 1 and 4 workers; check results match exactly (about 1 min)
# Experiments (settings in configs/*.toml, outputs in results/)
#   make true-values            random walk and maze true value plots (seconds)
#   make single-run             gradient MC with state aggregation, Figure 9.1, seed 0 (about 1 min)
#   make sweep                  step sizes for one feature map, tuning seeds 0-29 (about 1.5 min)
#   make compare-bases          Fourier vs polynomial, Figure 9.5, evaluation seeds 1000-1029 (about 2.5 min)
#   make step-size-study        every basis and order x 31 step sizes, tuning seeds 0-29 (about 1 h 50 min)
#   make maze-td-vs-mc          maze: TD(0) vs gradient MC, evaluation seeds 1000-1029 (about 13 min)
#   make maze-step-size-study   maze: TD(0) and MC x 41 step sizes, tuning seeds 0-29 (about 3 h 20 min)
# Groups
#   make quick                  every experiment with tiny settings into results/quick/ (about 1 min)
#   make fast                   test + every experiment except the two step-size studies + figures (about 20 min)
#   make all                    fast + both step-size studies + figures (about 5 h 30 min)
# Report
#   make figures                redraw report/figures/*.pdf from saved results
#   make report                 compile report/report.tex (needs pdflatex)
#   make clean                  delete the scratch outputs results/quick and results/repro
#   make clean-all              delete ALL of results/, including hours-long step-size studies (keeps report/figures)
#
# Every experiment target passes ARGS through:   make compare-bases ARGS="--seeds 3 --episodes 500"
# Recipes call only Python, so they work from PowerShell, cmd, Git Bash, macOS and Linux.

ifeq ($(OS),Windows_NT)
  VENV_PYTHON := .venv/Scripts/python.exe
else
  VENV_PYTHON := .venv/bin/python
endif
PYTHON ?= $(VENV_PYTHON)
SYSTEM_PYTHON ?= python
ARGS ?=

QUICK_OUT := results/quick
QUICK := --seeds 2 --episodes 30 --workers 2
REPRO_OUT := results/repro

.DEFAULT_GOAL := help
.PHONY: help venv install test true-values single-run sweep compare-bases step-size-study \
        maze-td-vs-mc maze-step-size-study figures report quick fast all repro clean clean-all

help:
	@$(SYSTEM_PYTHON) -c "import itertools; [print(l[2:]) for l in itertools.takewhile(lambda l: l.startswith('#'), open('Makefile', encoding='utf-8').read().splitlines())]"

# --- setup -------------------------------------------------------------------------

venv:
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

single-run:
	$(PYTHON) -m experiments.gradient_mc_random_walk $(ARGS)

sweep:
	$(PYTHON) -m experiments.sweep_gradient_mc $(ARGS)

compare-bases:
	$(PYTHON) -m experiments.compare_bases $(ARGS)

step-size-study:
	$(PYTHON) -m experiments.step_size_study $(ARGS)

maze-td-vs-mc:
	$(PYTHON) -m experiments.maze_td_vs_mc $(ARGS)

maze-step-size-study:
	$(PYTHON) -m experiments.maze_step_size_study $(ARGS)

# --- report ------------------------------------------------------------------------

figures:
	$(PYTHON) -m experiments.make_figures

report:
	$(PYTHON) report/build.py

# --- groups ------------------------------------------------------------------------

quick:
	$(PYTHON) -m env.plot_random_walk --out $(QUICK_OUT)/figures/random_walk_true_value.png
	$(PYTHON) -m env.plot_maze --out $(QUICK_OUT)/figures/maze_true_value.png
	$(PYTHON) -m experiments.gradient_mc_random_walk --episodes 500 --alpha 2e-4 --out $(QUICK_OUT)/figures/gradient_mc_aggregation.png
	$(PYTHON) -m experiments.sweep_gradient_mc $(QUICK) --out-dir $(QUICK_OUT)/gradient_mc_sweep
	$(PYTHON) -m experiments.compare_bases $(QUICK) --orders 3 5 --out-dir $(QUICK_OUT)/compare_bases
	$(PYTHON) -m experiments.step_size_study $(QUICK) --orders 3 --alpha-min 1e-4 --alpha-max 1e-3 --alphas-per-decade 2 --out-dir $(QUICK_OUT)/step_size_study
	$(PYTHON) -m experiments.maze_td_vs_mc $(QUICK) --orders 2 3 --out-dir $(QUICK_OUT)/maze_td_vs_mc
	$(PYTHON) -m experiments.maze_step_size_study $(QUICK) --order 3 --alpha-min 1e-3 --alpha-max 1e-1 --alphas-per-decade 1 --out-dir $(QUICK_OUT)/maze_step_size_study
	$(PYTHON) -m experiments.make_figures --compare-bases $(QUICK_OUT)/compare_bases/errors.npz --step-size-study $(QUICK_OUT)/step_size_study/results.npz --maze $(QUICK_OUT)/maze_td_vs_mc/errors.npz --maze-step-size $(QUICK_OUT)/maze_step_size_study/results.npz --out-dir $(QUICK_OUT)/report_figures

fast: test true-values single-run sweep compare-bases maze-td-vs-mc figures

all: fast step-size-study maze-step-size-study
	$(PYTHON) -m experiments.make_figures

# --- reproducibility ---------------------------------------------------------------
# The same experiments twice, with 1 worker and with 4, then an exact comparison of every array.

repro:
	$(PYTHON) -c "import shutil; shutil.rmtree('$(REPRO_OUT)', ignore_errors=True)"
	$(PYTHON) -m experiments.compare_bases --orders 5 10 --seeds 3 --episodes 300 --workers 1 --out-dir $(REPRO_OUT)/a/compare_bases
	$(PYTHON) -m experiments.compare_bases --orders 5 10 --seeds 3 --episodes 300 --workers 4 --out-dir $(REPRO_OUT)/b/compare_bases
	$(PYTHON) -m experiments.maze_td_vs_mc --orders 5 --seeds 3 --episodes 50 --workers 1 --out-dir $(REPRO_OUT)/a/maze_td_vs_mc
	$(PYTHON) -m experiments.maze_td_vs_mc --orders 5 --seeds 3 --episodes 50 --workers 4 --out-dir $(REPRO_OUT)/b/maze_td_vs_mc
	$(PYTHON) -m experiments.compare_results $(REPRO_OUT)/a $(REPRO_OUT)/b

clean:
	$(PYTHON) -c "import shutil; [shutil.rmtree(d, ignore_errors=True) for d in ('$(QUICK_OUT)', '$(REPRO_OUT)')]"

clean-all:
	$(PYTHON) -c "import shutil; shutil.rmtree('results', ignore_errors=True)"
	# clean python in all folder and subfolders
	$(PYTHON) -c "import shutil, glob; [shutil.rmtree(d, ignore_errors=True) for d in glob.glob('**/__pycache__', recursive=True)]"