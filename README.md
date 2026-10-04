# PCA Stability

This project studies how PCA results change when population composition is
perturbed. The pipeline simulates and preprocesses data, bootstraps reference
samples, applies perturbations, runs PCA, computes metrics, and compares each
perturbed resample with its matched unperturbed baseline.

## Setup

Requirements: Python 3.13+, [`uv`](https://docs.astral.sh/uv/), and `smartpca` from EIGENSOFT on `PATH`.

```bash
uv sync
command -v smartpca
```

Run commands from the repository root. Generated data and reports are stored
under `data/`; configuration is in `conf/`.

## Run One Full Pathway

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

Perturbations:

| `--perturbation` | Effect |
|---|---|
| `random` | Randomly removes a fraction of one population. |
| `non_random` | Removes individuals selected by their PC-space distance. |
| `remove_population` | Removes one population completely. |

For `random` and `non_random`, set `--removal-fraction` from `0.1` to `0.9`.

The runner creates one timestamp per run and uses it across pipeline stages;
pass `--timestamp <timestamp>` to select an existing run. 

Unperturbed bootstrap  resamples in `03_resampled` are the baseline for their 
corresponding perturbed resamples. 

Unperturbed PCA metrics are computed and stored once per resample and reused
across perturbation pathways for the same timestamp. The baseline aggregate
manifest is also created once.

The perturbed `.geno`, `.snp`, `.ind`, and `.pops` inputs are required by
`smartpca`, so they are created for PCA and removed after a successful PCA run
to optimise storage.
The perturbation's `removed.ind` is retained. A later `--pca-only` run
reconstructs missing perturbation inputs from the saved bootstrap resample
before rerunning PCA.

## Skip Data Simulation

To run PCA and generate metrics and reports from existing data and perturbations:

```bash
uv run python src/run.py \
  --scenario OutOfAfrica_3G09_chr22 \
  --perturbation random \
  --timestamp <timestamp> \
  --pca-only \
  --data-root data
```

To run another perturbation using existing simulations, preprocessing, and
resamples, use `--reuse-inputs` instead:

```bash
uv run python src/run.py \
  --scenario OutOfAfrica_3G09_chr22 \
  --perturbation non_random \
  --perturbation-label nonrandom_YRI_0.3 \
  --population YRI \
  --removal-fraction 0.3 \
  --timestamp <timestamp> \
  --reuse-inputs \
  --data-root data
```

Both options require the selected timestamp's saved inputs.

## Run All Study Pathways

```bash
chmod +x src/run_all_paths.sh
./src/run_all_paths.sh
```

By default, the script assumes the populations YRI, CEU, then CHB. For each population it
runs fractions 0.1–0.9, random then non-random at each fraction, and finally
complete population removal: 19 pathways per population, 57 total. Simulation,
preprocessing, resampling, and baseline PCA are shared across pathways.

The script completes the first enabled pathway synchronously to create or
verify shared inputs and baseline results. It then runs up to `PATHWAY_JOBS`
pathways concurrently; each pathway uses `WORKERS` resample workers. The
defaults (`PATHWAY_JOBS=1`, `WORKERS=32`) allow up to 32 worker processes at
once. Keep their product within the CPUs allocated to your job. Each
pathway has its own log in `<DATA_ROOT>/logs/` (default `data/logs/`).

To resume a saved run and skip random pathways:

```bash
RUN_TIMESTAMP=<timestamp> RUN_RANDOM=0 ./src/run_all_paths.sh
```

Set `RUN_NONRANDOM=0` or `RUN_REMOVE_POPULATION=0` to skip those pathway types.
When the timestamp's resamples already exist, the sweep resumes by validating
each resample, baseline/perturbation PCA, and per-resample metrics. Healthy
outputs are reused; incomplete resample inputs are regenerated, and a missing
or unreadable PCA is rerun once. For a partially completed pathway, leave that
pathway enabled so it can fill in missing resamples. Direct calls to `src/run.py`
need `--reuse-inputs --timestamp <timestamp>` for the same resume behavior.
The run settings can be overridden with environment variables:

```bash
export RESAMPLES=100 WORKERS=8 PATHWAY_JOBS=2 PC_COUNT=100 \
./src/run_all_paths.sh
```

`DATA_ROOT` defaults to `data`; `RESAMPLES`, `WORKERS`, `PATHWAY_JOBS`, and
`PC_COUNT` default to `100`, `32`, `1`, and `100`, respectively. Keep
`WORKERS * PATHWAY_JOBS` within the CPUs allocated to your job.

## Report metrics

Reports are written under
`data/07_report/<scenario>/<perturbation>/<timestamp>/`.

| File | Contents |
|---|---|
| `metric_summary.tsv` | Per-resample metric summaries and paired differences from baseline. |
| `baseline_comparison.tsv` | Statistical comparisons of perturbed results with the matched baseline. |
| `population_projection_summary.tsv` | Projection distance, source-population assignment accuracy, and distance-margin comparisons by population. |
| `distribution_summary.tsv` | Summary statistics for metric distributions. |

Metrics cover explained variance by PC, PCs needed to reach the variance
threshold, smallest/average/largest principal angles, population-centroid
distances, and population-difference statistics. 

Projection metrics summarize held-out samples within each bootstrap resample: 
the Mahalanobis distance to each population model, 
the fraction assigned to their source population, 
and the distance margin (source distance minus nearest distance).

Projection  distances and assignments use **PC1 and PC2**, with the empirical
covariance estimated from non-held-out reference samples. A positive margin
means another population was closer.

The report compares scalar metrics across paired resamples with a Wilcoxon
signed-rank test. 
For distribution-valued metrics, it compares distributions
within each resample using the two-sample Kolmogorov–Smirnov statistic, then
tests those paired statistics against the bootstrap baseline. 

The `--pc-count` option controls other metrics that use a configurable number of
leading PCs; it does not change the two-PC projection metrics.
