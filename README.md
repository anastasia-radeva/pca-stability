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
```

Run all commands from the repository root.

## Scenarios

Defined in `conf/parameters/stdpopsim.yml`:

- Simulated: `OutOfAfrica_3G09_chr22`, `OutOfAfrica_3G09_yri10x_chr22`,
  `PapuansOutOfAfrica_10J19_chr22`, `AncientEurope_4A21_chr22`
- Empirical: `Apoikia_ModernPCA_AncientProjection` (from Psonis et al. 2026)

## Pipelines

1. **Single pathway**: one perturbation end to end.

   ```bash
   uv run python src/run.py --scenario OutOfAfrica_3G09_chr22 \
     --perturbation random --population YRI --removal-fraction 0.3
   ```

   `--perturbation` is `random`, `non_random` or `remove_population`. Add
   `--timestamp <ts> --reuse-inputs` to resume a run.

2. **All pathways**: random and non-random removals from 0.1 to 0.9, plus
   population removal.

   ```bash
   ./src/run_all_paths.sh --scenario OutOfAfrica_3G09_chr22
   ```

   Set `RESAMPLES`, `WORKERS`, `PATHWAY_JOBS` or `RUN_TIMESTAMP` to tune or
   resume. On Slurm: `sbatch src/pca_sbatch --scenario <name>`.

Stages `01`–`07` in `src/pipeline/` (simulate, preprocess, resample, perturb,
PCA, metrics, report) run in this order. Each can be run alone with
`--help`.

## Visualisation

```bash
uv run python src/pipeline/00_visualise_demography.py   # demographic models
uv run python src/pipeline/05_visualise_pca.py \
  --scenario <name> --timestamp <ts> --resample-name resample_0001
uv run python src/pipeline/08_visualise_report.py \
  --scenario <name> --timestamp <ts>                    # metrics and tables
```

Outputs go to `data/00_visualise_demography/`, `data/05_visualise_pca/` and
`data/08_visualise_report/` as PNG, PDF and `.pgf` (for LaTeX `\input{...}`).
PGF export needs a TeX installation.

## Exploration

Notebooks in `src/exploration/` cover cluster analysis of the demographic
models and chromosome comparisons. Their outputs go to `data/exploration/`.
