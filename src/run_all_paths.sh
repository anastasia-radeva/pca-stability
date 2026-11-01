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
RUN_PER_POPULATION="${RUN_PER_POPULATION:-1}"
GROUP_MIN_SIZES=()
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

# Thins every population with at least MIN_SIZE individuals at once (0 = all populations).
run_random_multi() {
    local scenario="$1"
    local min_size="$2"
    local fraction="$3"
    local label="random_ge${min_size}_${fraction}"
    if (( min_size == 0 )); then
        label="random_all_${fraction}"
    fi

    run_pathway "$label" \
        --scenario "$scenario" \
        --perturbation random_multi \
        --min-population-size "$min_size" \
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
# Optional extra, finer removal fractions, e.g. FINE_FRACTIONS="0.95 0.96 0.97 0.98 0.99".
# Existing pathways are reused, so only the new fractions are computed.
read -r -a EXTRA_FRACTIONS <<< "${FINE_FRACTIONS:-}"
FRACTIONS+=("${EXTRA_FRACTIONS[@]}")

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
    if [[ "$RUN_PER_POPULATION" != "1" ]]; then
        set --
    fi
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
    for min_size in ${GROUP_MIN_SIZES[@]+"${GROUP_MIN_SIZES[@]}"}; do
        for fraction in "${FRACTIONS[@]}"; do
            run_random_multi "$scenario" "$min_size" "$fraction"
        done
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

# Usage: run_all_paths.sh --scenario NAME [--populations "POP1 POP2 ..."] [--config FILE] [--fractions "F1 F2 ..."]
#        [--no-remove-population] [--random-only] [--no-per-population] [--group-min-sizes "N1 N2 ..."]
# Populations default to the fitted populations of the scenario in the stdpopsim config.
# --group-min-sizes adds one random_multi pathway per size and fraction that thins all populations
# with at least N individuals simultaneously (0 = every population).
SCENARIO=""
POPULATIONS=""
CONFIG="conf/parameters/stdpopsim.yml"
while (( $# > 0 )); do
    case "$1" in
        --scenario) SCENARIO="$2"; shift 2 ;;
        --populations) POPULATIONS="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --fractions) read -r -a FRACTIONS <<< "$2"; shift 2 ;;
        --no-remove-population) RUN_REMOVE_POPULATION=0; shift ;;
        --random-only) RUN_NONRANDOM=0; RUN_REMOVE_POPULATION=0; shift ;;
        --no-per-population) RUN_PER_POPULATION=0; shift ;;
        --group-min-sizes) read -r -a GROUP_MIN_SIZES <<< "$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done
if [[ -z "$SCENARIO" ]]; then
    echo "Usage: $0 --scenario NAME [--populations \"POP1 POP2\"] [--config FILE] [--fractions \"F1 F2 ...\"] [--no-remove-population] [--random-only] [--no-per-population] [--group-min-sizes \"N1 N2 ...\"]" >&2
    exit 1
fi
if [[ -z "$POPULATIONS" ]]; then
    POPULATIONS="$(PYTHONPATH=src uv run python -m pipeline.common --config "$CONFIG" --scenario "$SCENARIO")"
fi
read -r -a POPULATION_LIST <<< "$POPULATIONS"

# Each pathway launches WORKERS resample processes; PATHWAY_JOBS controls concurrent pathways.
run_scenario "$SCENARIO" "${POPULATION_LIST[@]}"
