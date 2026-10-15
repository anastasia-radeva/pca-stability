from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import msprime
import stdpopsim
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.common import LOGGER, add_logging_arguments, configure_stage_logging


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "conf" / "parameters" / "stdpopsim.yml"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "01_simulated"
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".cache" / "stdpopsim"


def load_scenarios(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load the stdpopsim scenario dictionaries from YAML."""

    with Path(config_path).open() as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a top-level mapping in {config_path}.")
    return data


def get_scenario(dictionary_name: str, config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Return one named scenario from the YAML config."""

    scenarios = load_scenarios(config_path)
    if dictionary_name not in scenarios:
        available = ", ".join(sorted(scenarios))
        raise ValueError(f"Unknown scenario '{dictionary_name}'. Available scenarios: {available}")

    scenario = scenarios[dictionary_name]
    if not isinstance(scenario, dict):
        raise ValueError(f"Scenario '{dictionary_name}' must be a dictionary.")
    return scenario


def build_output_dir(
    dictionary_name: str,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    timestamp: str | None = None,
) -> Path:
    """Build the timestamped output directory name requested by the user."""

    timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path(output_root) / f"{dictionary_name}/{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def scenario_to_command(
    dictionary_name: str,
    scenario: dict,
    output_dir: str | Path,
    *,
    seed: int | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
) -> list[str]:
    """Translate one scenario dictionary into a stdpopsim CLI command."""

    required_keys = {"species", "model", "engine", "contig", "genetic_map", "individuals"}
    missing = sorted(required_keys.difference(scenario))
    if missing:
        raise ValueError(
            f"Scenario '{dictionary_name}' is missing required keys: {', '.join(missing)}"
        )

    individuals = scenario["individuals"]
    if not isinstance(individuals, dict) or not individuals:
        raise ValueError(f"Scenario '{dictionary_name}' must define a non-empty individuals mapping.")
    output_path = Path(output_dir) / "simulation.ts"
    command = [
        "stdpopsim",
        "--cache-dir",
        str(cache_dir),
        "--engine",
        str(scenario["engine"]),
        str(scenario["species"]),
        "--demographic-model",
        str(scenario["model"]),
        "--genetic-map",
        str(scenario["genetic_map"]),
        "--chromosome",
        str(scenario["contig"]).replace("chr", ""),
        "-o",
        str(output_path),
    ]
    for population, count in individuals.items():
        command.append(f"{population}:{int(count)}")
    if seed is not None:
        command.extend(["--seed", str(seed)])

    return command


def build_sample_sets(scenario: dict) -> list[msprime.SampleSet]:
    """Build population sample sets with configured or model-default ages."""

    species = stdpopsim.get_species(str(scenario["species"]))
    model = species.get_demographic_model(str(scenario["model"]))
    individuals = scenario["individuals"]
    sampling_times = scenario.get("sampling_times", {})
    if not isinstance(sampling_times, dict):
        raise ValueError("'sampling_times' must map population names to generations.")

    populations = {population.name: population for population in model.populations}
    unknown_populations = sorted(set(individuals) - set(populations))
    unknown_sampling_times = sorted(set(sampling_times) - set(populations))
    if unknown_populations:
        raise ValueError(
            f"Unknown populations for model '{model.id}': {', '.join(unknown_populations)}."
        )
    if unknown_sampling_times:
        raise ValueError(
            f"Sampling times name populations not in model '{model.id}': "
            f"{', '.join(unknown_sampling_times)}."
        )

    sample_sets = []
    for population_name, count in individuals.items():
        population = populations[population_name]
        sampling_time = sampling_times.get(
            population_name,
            population.default_sampling_time,
        )
        if isinstance(sampling_time, bool) or not isinstance(sampling_time, int) or sampling_time < 0:
            raise ValueError(
                f"Sampling time for '{population_name}' must be a non-negative integer "
                "number of generations."
            )
        sample_sets.append(
            msprime.SampleSet(
                num_samples=int(count),
                population=population.id,
                time=sampling_time,
                ploidy=species.ploidy,
            )
        )
    return sample_sets


def simulate_with_sampling_times(
    scenario: dict,
    output_path: str | Path,
    *,
    seed: int | None,
    cache_dir: str | Path,
) -> Path:
    """Run stdpopsim directly so per-population sample ages can be supplied."""

    stdpopsim.set_cache_dir(cache_dir)
    species = stdpopsim.get_species(str(scenario["species"]))
    model = species.get_demographic_model(str(scenario["model"]))
    contig = species.get_contig(
        str(scenario["contig"]).replace("chr", ""),
        genetic_map=str(scenario["genetic_map"]),
        mutation_rate=model.mutation_rate,
        recombination_rate=model.recombination_rate,
    )
    tree_sequence = stdpopsim.get_engine(str(scenario["engine"])).simulate(
        demographic_model=model,
        contig=contig,
        samples=build_sample_sets(scenario),
        seed=seed,
    )
    output_path = Path(output_path)
    tree_sequence.dump(output_path)
    return output_path


def resolve_seed(scenario: dict, cli_seed: int | None) -> int | None:
    """Use the CLI seed when provided, otherwise fall back to the scenario seed."""

    if cli_seed is not None:
        return cli_seed
    scenario_seed = scenario.get("seed")
    return int(scenario_seed) if scenario_seed not in (None, "") else None


def run_scenario(
    dictionary_name: str,
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    seed: int | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    dry_run: bool = False,
    timestamp: str | None = None,
) -> Path:
    """Run one scenario through the stdpopsim command line."""

    started = time.perf_counter()
    scenario = get_scenario(dictionary_name, config_path)
    output_dir = build_output_dir(dictionary_name, output_root, timestamp)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    resolved_seed = resolve_seed(scenario, seed)

    output_path = output_dir / "simulation.ts"
    sampling_times = scenario.get("sampling_times")
    if sampling_times is not None:
        sample_sets = build_sample_sets(scenario)
        model = stdpopsim.get_species(str(scenario["species"])).get_demographic_model(
            str(scenario["model"])
        )
        population_names = {
            population.id: population.name
            for population in model.populations
        }
        sample_description = ", ".join(
            f"{population_names[sample.population]}:{sample.num_samples}@{sample.time}"
            for sample in sample_sets
        )
        (output_dir / "command.txt").write_text(
            "stdpopsim Python API simulation\n"
            f"species: {scenario['species']}\n"
            f"model: {scenario['model']}\n"
            f"engine: {scenario['engine']}\n"
            f"contig: {scenario['contig']}\n"
            f"genetic_map: {scenario['genetic_map']}\n"
            f"seed: {resolved_seed}\n"
            f"population samples (population:count@generations): {sample_description}\n"
        )
        if not dry_run:
            LOGGER.info("Running stdpopsim with explicit sampling times; output: %s", output_dir)
            simulate_with_sampling_times(
                scenario,
                output_path,
                seed=resolved_seed,
                cache_dir=cache_dir,
            )
    else:
        command = scenario_to_command(
            dictionary_name,
            scenario,
            output_dir,
            seed=resolved_seed,
            cache_dir=cache_dir,
        )
        (output_dir / "command.txt").write_text(" ".join(command) + "\n")
        if not dry_run:
            LOGGER.info("Running stdpopsim; output: %s", output_dir)
            with (output_dir / "stdout.log").open("w") as stdout_handle, (
                output_dir / "stderr.log"
            ).open("w") as stderr_handle:
                subprocess.run(command, check=True, stdout=stdout_handle, stderr=stderr_handle)

    LOGGER.info("Simulation stage complete in %.1fs: %s", time.perf_counter() - started, output_dir)
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI for the simple config-driven stdpopsim runner."""

    parser = argparse.ArgumentParser(description="Run stdpopsim from a named YAML scenario.")
    parser.add_argument(
        "--scenario",
        required=True,
        help="Scenario name from conf/parameters/stdpopsim.yml",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to the stdpopsim YAML config")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Parent directory for outputs")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="stdpopsim cache directory")
    parser.add_argument("--seed", type=int, help="Optional random seed")
    parser.add_argument("--timestamp", help="Run identifier for this output directory")
    parser.add_argument("--dry-run", action="store_true", help="Write files but do not execute stdpopsim")
    add_logging_arguments(parser)
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    configure_stage_logging(
        "01_simulate",
        args.scenario,
        args.output_root,
        log_file=args.log_file,
        no_color=args.no_color,
    )
    output_dir = run_scenario(
        args.scenario,
        config_path=args.config,
        output_root=args.output_root,
        seed=args.seed,
        cache_dir=args.cache_dir,
        dry_run=args.dry_run,
        timestamp=args.timestamp,
    )
    print(output_dir)


if __name__ == "__main__":
    main()
