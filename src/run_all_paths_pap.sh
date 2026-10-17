#!/usr/bin/env bash
set -euo pipefail

# In Slurm, each concurrent pathway gets one node; outside Slurm, concurrency is local.
# Keep WORKERS within CPUs per node and PATHWAY_JOBS within allocated nodes.
ROOT="${DATA_ROOT:-${ROOT:-data}}"
RESAMPLES="${RESAMPLES:-100}"
WORKERS="${WORKERS:-4}"
PATHWAY_JOBS="${PATHWAY_JOBS:-4}"
PC_COUNT="${PC_COUNT:-100}"
RUN_TIMESTAMP="${RUN_TIMESTAMP:-}"
RUN_RANDOM="${RUN_RANDOM:-1}"
RUN_NONRANDOM="${RUN_NONRANDOM:-1}"
RUN_REMOVE_POPULATION="${RUN_REMOVE_POPULATION:-1}"
BOOTSTRAP_INPUTS_READY=0
PARALLEL_PATHWAYS_READY=0
CURRENT_SCENARIO=""
PATHWAY_FAILURES=0
PATHWAY_PIDS=()
PATHWAY_LABELS=()

run_pathway() {
    local label="$1"
    shift

    local log_dir="$ROOT/logs"
    local log_file="$log_dir/${CURRENT_SCENARIO}_${RUN_TIMESTAMP}_${label}.log"
    mkdir -p "$log_dir"

    local command=(uv run python src/run.py "$@")
    command+=(
        --timestamp "$RUN_TIMESTAMP"
        --perturbation-label "$label"
        --resample-count "$RESAMPLES"
        --workers "$WORKERS"
        --pc-count "$PC_COUNT"
        --write-tsv
        --data-root "$ROOT"
        --log-file "$log_file"
    )

    if [[ "$PARALLEL_PATHWAYS_READY" -eq 0 ]]; then
        if [[ "$BOOTSTRAP_INPUTS_READY" -eq 1 ]]; then
            command+=(--reuse-inputs)
        fi
        echo "Preparing shared inputs and baseline with pathway $label"
        "${command[@]}"
        BOOTSTRAP_INPUTS_READY=1
        PARALLEL_PATHWAYS_READY=1
    else
        command+=(--reuse-inputs)
        while (( ${#PATHWAY_PIDS[@]} >= PATHWAY_JOBS )); do
            wait_for_oldest_pathway
        done
        if [[ -n "${SLURM_JOB_ID:-}" ]]; then
            pathway_command=(
                srun
                --exclusive
                --nodes=1
                --ntasks=1
                --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}"
                "${command[@]}"
            )
        else
            pathway_command=("${command[@]}")
        fi
        "${pathway_command[@]}" >"$log_file.console.log" 2>&1 &
        PATHWAY_PIDS[${#PATHWAY_PIDS[@]}]="$!"
        PATHWAY_LABELS[${#PATHWAY_LABELS[@]}]="$label"
        local pid="${PATHWAY_PIDS[$((${#PATHWAY_PIDS[@]} - 1))]}"
        echo "Started pathway $label (PID $pid); log: $log_file"
    fi
}

wait_for_oldest_pathway() {
    local pid="${PATHWAY_PIDS[0]}"
    local label="${PATHWAY_LABELS[0]}"
    if wait "$pid"; then
        echo "Completed pathway $label"
    else
        local status="$?"
        echo "Pathway $label failed with exit status $status" >&2
        PATHWAY_FAILURES=1
    fi

    if (( ${#PATHWAY_PIDS[@]} == 1 )); then
        PATHWAY_PIDS=()
        PATHWAY_LABELS=()
    else
        PATHWAY_PIDS=("${PATHWAY_PIDS[@]:1}")
        PATHWAY_LABELS=("${PATHWAY_LABELS[@]:1}")
    fi
}

wait_for_all_pathways() {
    while (( ${#PATHWAY_PIDS[@]} > 0 )); do
        wait_for_oldest_pathway
    done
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
    CURRENT_SCENARIO="$scenario"
    if [[ -z "$RUN_TIMESTAMP" ]]; then
        RUN_TIMESTAMP="$(date +%Y%m%d_%H%M%S)_$$"
    fi
    if [[ -d "$ROOT/03_resampled/$scenario/$RUN_TIMESTAMP" ]]; then
        BOOTSTRAP_INPUTS_READY=1
    else
        BOOTSTRAP_INPUTS_READY=0
    fi
    PARALLEL_PATHWAYS_READY=0
    echo "Scenario $scenario uses shared run timestamp $RUN_TIMESTAMP"
    for population in "$@"; do
        for fraction in "${FRACTIONS[@]}"; do
            if [[ "$RUN_RANDOM" == "1" ]]; then
                run_random "$scenario" "$population" "$fraction"
            fi
            if [[ "$RUN_NONRANDOM" == "1" ]]; then
                run_nonrandom "$scenario" "$population" "$fraction"
            fi
        done

        if [[ "$RUN_REMOVE_POPULATION" == "1" ]]; then
            run_remove_population "$scenario" "$population"
        fi
    done
    wait_for_all_pathways
    if [[ "$PATHWAY_FAILURES" -ne 0 ]]; then
        echo "One or more pathways failed for scenario $scenario." >&2
        return 1
    fi
}

if (( PATHWAY_JOBS < 1 )); then
    echo "PATHWAY_JOBS must be at least 1." >&2
    exit 1
fi
if (( WORKERS < 1 )); then
    echo "WORKERS must be at least 1." >&2
    exit 1
fi
if (( RESAMPLES < 1 )); then
    echo "RESAMPLES must be at least 1." >&2
    exit 1
fi
if (( PC_COUNT < 1 )); then
    echo "PC_COUNT must be at least 1." >&2
    exit 1
fi
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    if (( PATHWAY_JOBS > ${SLURM_JOB_NUM_NODES:-1} )); then
        echo "PATHWAY_JOBS cannot exceed the allocated Slurm node count." >&2
        exit 1
    fi
    if (( WORKERS > ${SLURM_CPUS_PER_TASK:-1} )); then
        echo "WORKERS cannot exceed CPUs allocated per Slurm task." >&2
        exit 1
    fi
fi

# Run the Ancient Europe model configured in conf/parameters/stdpopsim.yml.
# Each pathway launches WORKERS resample processes; PATHWAY_JOBS controls concurrent pathways.
# run_scenario AncientEurope_4A21_chr22 OOA NE WA CHG ANA WHG EHG YAM NEO Bronze
# run_scenario OutOfAfrica_3G09_chr22 YRI CEU CHB
run_scenario PapuansOutOfAfrica_10J19_chr22 YRI CEU CHB Papuan DenA NeaA Den1 Den2 Nea1 Ghost
