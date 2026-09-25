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

The main runner stores each stage below the selected data root:

```text
03_resampled/
04_perturbed/
05_pca/
06_metrics/
07_report/
```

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
  --data-root data/study_runs/OutOfAfrica_random_YRI_0.3
```

Available perturbations:

```text
random              Randomly remove a fraction of one population
non_random          Remove the most extreme individuals by PC-space distance
remove_population   Remove one population completely
```

For `random` and `non_random`, use `--removal-fraction` from `0.1` to `0.9`.
Use `remove_population` for complete removal.

For each bootstrap resample, the runner creates unperturbed and perturbed
datasets, runs PCA on both, computes metrics, and performs the paired report.
`--workers` controls parallel processing of resamples.

## Run all study pathways

The script runs all configured scenarios, populations, removal fractions, and
both sampling strategies:

```bash
chmod +x src/run_all_paths.sh
./src/run_all_paths.sh
```

Edit `ROOT`, `RESAMPLES`, `WORKERS`, and `PC_COUNT` at the top of the script
before running it.

## Main results

```text
06_metrics/.../aggregate_metrics.json
07_report/.../metric_summary.tsv
07_report/.../population_projection_summary.tsv
07_report/.../baseline_comparison.tsv
```
