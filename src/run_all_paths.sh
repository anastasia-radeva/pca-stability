#!/usr/bin/env bash
set -euo pipefail

ROOT="data"
RESAMPLES=100
WORKERS=16
PC_COUNT=100

run_random() {
    local scenario="$1"
    local population="$2"
    local fraction="$3"

    uv run python src/run.py \
        --scenario "$scenario" \
        --perturbation random \
        --population "$population" \
        --removal-fraction "$fraction" \
        --resample-count "$RESAMPLES" \
        --workers "$WORKERS" \
        --pc-count "$PC_COUNT" \
        --write-tsv \
        --data-root "$ROOT/${scenario}/random_${population}_${fraction}"
}

run_nonrandom() {
    local scenario="$1"
    local population="$2"
    local fraction="$3"

    uv run python src/run.py \
        --scenario "$scenario" \
        --perturbation non_random \
        --population "$population" \
        --removal-fraction "$fraction" \
        --resample-count "$RESAMPLES" \
        --workers "$WORKERS" \
        --pc-count "$PC_COUNT" \
        --write-tsv \
        --data-root "$ROOT/${scenario}/nonrandom_${population}_${fraction}"
}

run_remove_population() {
    local scenario="$1"
    local population="$2"

    uv run python src/run.py \
        --scenario "$scenario" \
        --perturbation remove_population \
        --population "$population" \
        --resample-count "$RESAMPLES" \
        --workers "$WORKERS" \
        --pc-count "$PC_COUNT" \
        --write-tsv \
        --data-root "$ROOT/${scenario}/remove_population_${population}"
}

FRACTIONS=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9)

run_scenario() {
    local scenario="$1"
    shift
    for population in "$@"; do
        for fraction in "${FRACTIONS[@]}"; do
            run_random "$scenario" "$population" "$fraction"
            run_nonrandom "$scenario" "$population" "$fraction"
        done

        run_remove_population "$scenario" "$population"
    done
}

# Keep this POSIX-compatible with macOS's default Bash 3.2; associative arrays
# (declare -A) are only available in Bash 4 and newer.
run_scenario OutOfAfrica_3G09_chr22 YRI CEU CHB
run_scenario PapuansOutOfAfrica_10J19_chr22 YRI CEU CHB Papuan DenA NeaA Den1 Den2 Nea1 Ghost
run_scenario AncientEurope_4A21_chr22 OOA NE WE CHG ANA WHG EHG YAM NEO Bronze