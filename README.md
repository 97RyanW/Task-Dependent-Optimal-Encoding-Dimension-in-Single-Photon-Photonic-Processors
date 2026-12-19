# Task-Dependent Optimal Encoding Dimension in Single-Photon Photonic Processors

Ryan R. C. Wee and Josef Bruzzese · Version 4 · December 2026

This package accompanies the manuscript **Task-Dependent Optimal Encoding Dimension in Single-Photon Photonic Processors**. 

Version 4 reproduces everything beforehand and now includes the single-photon quantum-walk benchmark. The photon starts in mode 0. We estimate the probability of a detection in mode 0 or 1 on the half-line at dimensionless walk time 2. The target is 0.1336797369, the absolute tolerance is 0.02 and the required confidence is 99%. The reference hardware coefficients in Table 1 are illustrative.

## What is included

- Executable Python experiments and independent numerical verification.
- CSV/JSON/NPZ computation results, the random seed and runtime versions.
- Wolfram Language verification scripts and an evaluated Mathematica notebook.
- Mathematical notes, a literature/claim audit, and a project progress record.
- A single reproduction command and release packager.

## Execution status

Python calculations, 12 groups of independent numerical checks, figure generation and LaTeX compilation were executed for the original release. Its source is supplied for later independent execution, not represented as completed Mathematica results.

`results/verification.json` is the executed Python record. 
`results/wolfram_status.json` records the original Wolfram execution boundary.
When the Wolfram script is actually run, it creates a separate `results/wolfram_verification.json` with its computed outputs.

## Reproduce on a Mac

Use Python 3.11 or later (the original run used Python 3.12).

```bash
cd /path/to/optimal_encoding
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce.sh
```

```bash
python code/python/run_experiments.py
python code/python/verify_results.py
python code/python/make_figures.py
```

The Wolfram checks use an activated local kernel through `wolframscript`:

```bash
wolframscript -file code/wolfram/verify_results.wls
```

Alternatively open `code/wolfram/verification.nb` in Mathematica and evaluate its input cell. The notebook is delivered unevaluated. The script uses exact symbolic identities and 60-digit finite-chain calculations before comparing independently computed resource optima with the saved Python results.

To run everything with Wolfram explicitly required:

```bash
bash reproduce.sh --with-wolfram
```

## Parameters and units

Changing parameters regenerates numerical values and figures, but the manuscript also contains interpretive statements and some written-out scenario values. Those must be reviewed after a parameter change. Regenerating plots alone does not automatically make the entire narrative valid for a different experiment.

## Reproduction structure

The numerical calculations are deterministic for the saved seed. PDF metadata, execution timestamps and file compression can differ between runs, so exact byte identity is not claimed.

The lower-envelope certificate, not the displayed plotting range, establishes globality of the relaxed dimension search. The sensitivity maps are relaxed maps; the finite-policy 0.25-percent guarantee applies to the four baseline cases, not every phase-map cell.
