# Contributing to Task-Dependent Optimal Encoding Dimension in Single-Photon Photonic Processors

We welcome corrections to the model, reproducibility reports and improvements to the code or figures. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Report a problem

Open a [GitHub issue](https://github.com/97RyanW/Task-Dependent-Optimal-Encoding-Dimension-in-Single-Photon-Photonic-Processors/issues) with the command you ran, the commit, your operating system and Python version, and the expected and observed results. For a numerical discrepancy, include the input parameters and identify the relevant equation, table or figure.

## Reproduce the calculations

Run these commands from the repository root. The December reference calculations used Python 3.12. The commands below use macOS or Linux shell syntax.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p paper/generated paper/figures
python code/python/run_experiments.py
python code/python/verify_results.py
python code/python/make_figures.py
```

The scripts read `results/parameters.json` and regenerate files in `results/` and `paper/`. Save any local results you want to keep before rerunning them. Review `results/summary.json` for the optimal dimensions and schedules, and `results/verification.json` for the numerical checks.

The December manuscript package includes an additional check of the finite-job bounds and the order-finding example. In a checkout containing both `code/python/check_dimensions.py` and `paper/main.tex`, run the following command after the experiments.

```bash
python code/python/check_dimensions.py
```

This check uses the manuscript’s baseline parameters and compares the computed values with Table 2. It writes `results/dimension_checks.json`.

## Optional Mathematica verification

Open `code/wolfram/verification.nb` and evaluate the input cell, or run the script from the project root.

```bash
wolframscript -file code/wolfram/verify_results.wls
```

If you run this check, report the Wolfram version and include the outcome from `results/wolfram_verification.json`.

## Submit a change

1. Create a branch and keep each pull request focused on one change.
2. Document any changes to the task, error budget, loss model or hardware assumptions. Keep alternative scenarios separate from the reference parameters.
3. Run the affected checks and report the commands and results. If an optimum changes, include the competing costs and the bound used to exclude larger dimensions.
4. Regenerate affected figures and tables from the numerical outputs. Commit the relevant sources and results. Leave virtual environments, caches and temporary build files out of the pull request.

For citation details, see [CITATION.cff](CITATION.cff).