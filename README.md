# Cold-Start Forecasting under Domain Shift

Minimal reproducible code for the manuscript:

**Cold-Start Forecasting under Domain Shift: Reliability-Gated Metadata Graphs and Local Calibration**

The repository contains the experiment code, frozen split files, aggregate result tables, figure-generation scripts, and LaTeX manuscript sources. Raw BDG2 and IDEAL data are not redistributed.

## Repository Layout

- `src/data/`: preprocessing and split generation.
- `src/graphs/`: metadata graph construction and graph diagnostics.
- `src/baselines/`: LightGBM and TCN baselines.
- `src/models/`: metadata MLP, GraphSAGE, GSL, few-shot, and IDEAL models.
- `src/analysis/`: benchmark compilation, reliability gate, diagnostics, calibration, and figures.
- `scripts/`: convenience launchers for multiseed runs.
- `results/splits/`: frozen train/validation/test split IDs.
- `results/tables/`: aggregate tables used by the manuscript.
- `results/figures/`: publication figures.
- `paper_latex/`: LaTeX manuscript.

## Data

Download the raw datasets from their official maintainers:

- BDG2: Building Data Genome Project 2 / ASHRAE Great Energy Predictor III.
- IDEAL: IDEAL Household Energy Dataset.

Place the raw files in the paths expected by the preprocessing scripts, or pass custom paths where supported. The release intentionally excludes raw and processed data files to respect dataset redistribution terms.

## Environment

```bash
python -m venv .venv
.venv/Scripts/activate  # Windows
pip install -r requirements.txt
```

## Reproduction Outline

The full experimental run is computationally heavier than the manuscript build. A typical workflow is:

```bash
python src/data/sprint_initial_pipeline.py
python src/data/p2_splits.py
python src/graphs/metadata_graphs.py
python src/baselines/lightgbm_p1.py
python src/models/metadata_graph_p1.py --help
python src/analysis/reliability_gate.py
python src/analysis/generate_figures.py
```

The reported manuscript tables are generated from saved per-building predictions and aggregate tables rather than manually edited. The frozen splits and aggregate tables included here allow inspection of the reported results without redistributing raw target series.

## Manuscript

Compile from `paper_latex/`:

```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

## Code Availability

Repository: <https://github.com/MarcSemperLloret/Cold-Start-Forecasting-under-Domain-Shift>
