# PCA stability

This project studies how PCA results change when population composition is
perturbed. The pipeline simulates and preprocesses data, bootstraps reference
samples, applies perturbations, runs PCA, computes metrics, and compares each
perturbed resample with its matched unperturbed baseline.

## Setup

Requires Python 3.13+, [`uv`](https://docs.astral.sh/uv/), and EIGENSOFT
`smartpca` on `PATH`.

```bash
uv sync
command -v smartpca
```

Run commands from the repository root. Scenarios and PCA settings are in
`conf/`; generated data and reports go under `data/`.

## Run the pipeline

Run one perturbation pathway:

```bash
uv run python src/run.py \
  --scenario OutOfAfrica_3G09_chr22 \
  --perturbation random \
  --population YRI \
  --removal-fraction 0.3 \
  --resample-count 100 \
  --workers 8
```

Use `non_random` to remove individuals based on their PC-space distance, or
`remove_population` to remove a population entirely. Random and non-random
pathways accept removal fractions from 0.1 to 0.9. Each run has a timestamp;
use `--reuse-inputs --timestamp <timestamp>` to resume it from saved inputs.

To run all configured pathways:

```bash
./src/run_all_paths.sh --scenario OutOfAfrica_3G09_chr22
# on Slurm: sbatch src/pca_sbatch --scenario OutOfAfrica_3G09_chr22
```

Populations default to those listed under `individuals` in the scenario's
config; override with `--populations "YRI CEU"`.

The sweep covers random and non-random removals from 0.1 to 0.9, plus complete
population removal, for YRI, CEU, and CHB. Set `RUN_TIMESTAMP` to resume a run.
`RESAMPLES`, `WORKERS`, and `PATHWAY_JOBS` control the resample count and
parallelism.

The pipeline stages simulate and preprocess data, create bootstrap resamples,
apply perturbations, run PCA, calculate metrics, and write statistical
comparisons. Outputs are organized by stage, scenario, pathway, and timestamp
under `data/`. Stage 07 reports include explained variance, principal angles,
projection metrics, and pairwise population-difference scores.

## Visualise results

Generate the stdpopsim demographic-model diagrams using each scenario's
`population_colors`:

```bash
uv run python src/pipeline/00_visualise_demography.py
```

This writes PDF and PNG files under `data/00_visualise_demography/`.

Plot PC pairs containing PC1 or PC2 for the original data and
a resample from each available pathway:

```bash
uv run python src/pipeline/05_visualise_pca.py \
  --scenario OutOfAfrica_3G09_chr22 \
  --timestamp <timestamp> \
  --resample-name resample_0001
```

Plot metric changes across removal fractions from the stage-07 reports:

```bash
uv run python src/pipeline/08_visualise_report.py \
  --scenario OutOfAfrica_3G09_chr22 \
  --timestamp <timestamp>
```

Plots are saved under `data/05_visualise_pca/` and
`data/08_visualise_report/`.
Both stages also write `.pgf` fragments for LaTeX documents. Include a
fragment with `\input{...}` and load `\usepackage{pgf}` in the document
preamble; the document supplies the text fonts when it compiles the plot.
PGF export requires a TeX installation on the plotting machine. Select the
text-measurement engine with `--tex-system xelatex` or `--tex-system lualatex`,
or set `MPL_PGF_TEXSYSTEM`; the default is `pdflatex`.

## Exploration notebooks

`src/exploration/demographic_model_cluster_analysis.ipynb` runs PCA and
explores PC-pair plots and K-means clusters for the Ancient Europe or Papuans
models. 
`src/exploration/chromosome_comparison.ipynb` compares Out-of-Africa
PCA results across autosomes 1–21 against chromosome 22.
