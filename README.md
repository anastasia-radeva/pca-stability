# PCA Stability

This project tests how PCA changes when population composition is altered.
It simulates data, preprocesses it, bootstraps the reference samples, applies
perturbations, reruns PCA, and compares paired unperturbed and perturbed results.

## Setup

Requirements:

- Python 3.13+
- `uv`
- `smartpca` from EIGENSOFT on `PATH`

From the repository root:

```bash
uv sync
command -v smartpca
```

## Layout

```text
conf/       Simulation and PCA configuration
src/        Pipeline stages and main runner
data/       Generated datasets, PCA results, metrics, and reports
```

Each run gets one timestamp, shared across stages. Outputs are grouped by
scenario and that timestamp:

```text
01_simulated/<scenario>/<timestamp>/
02_preprocessed/<scenario>/<timestamp>/
03_resampled/<scenario>/<timestamp>/resample_XXXX/
04_perturbed/<scenario>/<perturbation>/<timestamp>/resample_XXXX/
05_pca/<scenario>/<unperturbed|perturbation>/<timestamp>/resample_XXXX/
06_metrics/<scenario>/<unperturbed|perturbation>/<timestamp>/resample_XXXX/
07_report/<scenario>/<perturbation>/<timestamp>/
```

The runner generates a timestamp automatically and prints the output paths at
the end. You can pass `--timestamp <timestamp>` to use a specific run identifier.
All stages then read from and write to that timestamp, so outputs from different
runs are not mixed.

## Run one pathway

Run one perturbation scenario:

```bash
uv run python src/run.py \
  --scenario OutOfAfrica_3G09_chr22 \
  --perturbation random \
  --population YRI \
  --removal-fraction 0.3 \
  --resample-count 100 \
  --workers 8 \
  --data-root data
```

## Reuse a previous run

To rerun PCA and regenerate metrics and the report from an existing run, provide
its timestamp and `--pca-only`. This reads the saved resamples and perturbations;
it does not simulate, preprocess, resample, or rebuild the perturbed datasets.

```bash
uv run python src/run.py \
  --scenario OutOfAfrica_3G09_chr22 \
  --perturbation random \
  --timestamp <timestamp> \
  --pca-only \
  --data-root data
```

Replace `<timestamp>` with the directory name shared by the run's stage
directories, for example `20260926_132500_123456`. `--pca-only` requires this
option and errors if the matching resamples or perturbed inputs are missing.

Available perturbations:

```text
random              Randomly remove a fraction of one population
non_random          Remove the most extreme individuals by PC-space distance
remove_population   Remove one population completely
```

For `random` and `non_random`, use `--removal-fraction` from `0.1` to `0.9`.
Use `remove_population` for complete removal.

For each bootstrap resample, the runner creates unperturbed and perturbed
datasets. The unperturbed dataset remains in `03_resampled` and is read there
as the baseline. PCA, metrics, and reports are read and written only within the selected timestamp.
`--workers` controls parallel processing of resamples.

## Run all study pathways

The script creates simulation, preprocessing, resamples, and unperturbed
baseline PCA once per scenario, then reuses them for all populations, removal
fractions, and both perturbation strategies. Each pathway gets a distinct output
label, while sharing the scenario's run timestamp:

```bash
chmod +x src/run_all_paths.sh
./src/run_all_paths.sh
```

Edit `ROOT`, `RESAMPLES`, `WORKERS`, and `PC_COUNT` at the top of the script
before running it.

For manual runs, run the first pathway normally, then pass its timestamp with
`--reuse-inputs` for subsequent perturbations. For example:

```bash
uv run python src/run.py \
  --scenario OutOfAfrica_3G09_chr22 \
  --perturbation non_random \
  --perturbation-label nonrandom_YRI_0.3 \
  --population YRI \
  --removal-fraction 0.3 \
  --timestamp <timestamp-from-first-run> \
  --reuse-inputs \
  --data-root data
```

`--reuse-inputs` skips simulation, preprocessing, and resampling, and reuses
existing baseline PCA results when available. It requires a timestamp with
saved resamples.

## Main results

```text
06_metrics/<scenario>/<perturbation>/<timestamp>/aggregate_metrics.json
07_report/<scenario>/<perturbation>/<timestamp>/metric_summary.tsv
07_report/<scenario>/<perturbation>/<timestamp>/population_projection_summary.tsv
07_report/<scenario>/<perturbation>/<timestamp>/baseline_comparison.tsv
```
