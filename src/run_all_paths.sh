#!/usr/bin/env bash
set -euo pipefail

ROOT="data"
RESAMPLES=100
WORKERS=16
PC_COUNT=100
RUN_TIMESTAMP=""
INPUTS_READY=0

run_pathway() {
    local label="$1"
    shift

    if [[ "$INPUTS_READY" -eq 1 ]]; then
        uv run python src/run.py \
            "$@" \
            --timestamp "$RUN_TIMESTAMP" \
            --perturbation-label "$label" \
            --resample-count "$RESAMPLES" \
            --workers "$WORKERS" \
            --pc-count "$PC_COUNT" \
            --write-tsv \
            --data-root "$ROOT" \
            --reuse-inputs
    else
        uv run python src/run.py \
            "$@" \
            --timestamp "$RUN_TIMESTAMP" \
            --perturbation-label "$label" \
            --resample-count "$RESAMPLES" \
            --workers "$WORKERS" \
            --pc-count "$PC_COUNT" \
            --write-tsv \
            --data-root "$ROOT"
    fi

    INPUTS_READY=1
}

run_random() {
    local scenario="$1"
    local population="$2"
    local fraction="$3"

    run_pathway "random_${population}_${fraction}" \
        --scenario "$scenario" \
        --perturbation random \
        --population "$population" \
        --removal-fraction "$fraction"
}

run_nonrandom() {
    local scenario="$1"
    local population="$2"
    local fraction="$3"

    run_pathway "nonrandom_${population}_${fraction}" \
        --scenario "$scenario" \
        --perturbation non_random \
        --population "$population" \
        --removal-fraction "$fraction"
}

run_remove_population() {
    local scenario="$1"
    local population="$2"

    run_pathway "remove_population_${population}" \
        --scenario "$scenario" \
        --perturbation remove_population \
        --population "$population"
}

FRACTIONS=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9)

run_scenario() {
    local scenario="$1"
    shift
    RUN_TIMESTAMP="$(date +%Y%m%d_%H%M%S)_$$"
    INPUTS_READY=0
    echo "Scenario $scenario uses shared run timestamp $RUN_TIMESTAMP"
    for population in "$@"; do
        for fraction in "${FRACTIONS[@]}"; do
            run_random "$scenario" "$population" "$fraction"
            run_nonrandom "$scenario" "$population" "$fraction"
        done

        run_remove_population "$scenario" "$population"
    done
}

run_scenario OutOfAfrica_3G09_chr22 YRI CEU CHB
# run_scenario PapuansOutOfAfrica_10J19_chr22 YRI CEU CHB Papuan DenA NeaA Den1 Den2 Nea1 Ghost
# run_scenario AncientEurope_4A21_chr22 OOA NE WE CHG ANA WHG EHG YAM NEO Bronze