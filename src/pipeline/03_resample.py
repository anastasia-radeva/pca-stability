from __future__ import annotations

import argparse
import random
import time
import shutil
from dataclasses import dataclass
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.common import (
    LOGGER,
    IndividualRecord,
    add_logging_arguments,
    configure_stage_logging,
    read_individual_records,
    write_individual_records,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREPROCESSED_ROOT = PROJECT_ROOT / "data" / "02_preprocessed"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "03_resampled"


@dataclass(frozen=True)
class ResampledDataset:
    dataset_dir: Path
    ind: Path
    geno: Path
    snp: Path
    poplist: Path
    selection_count: int


def _bootstrap_indices(rng: random.Random, population_size: int) -> list[int]:
    if population_size < 1:
        raise ValueError("Cannot bootstrap an empty dataset.")
    return [rng.randrange(population_size) for _ in range(population_size)]


def _write_bootstrapped_geno(source: Path, destination: Path, selected_indices: list[int]) -> None:
    with source.open() as src, destination.open("w") as dst:
        for line in src:
            row = line.rstrip("\n")
            dst.write("".join(row[index] for index in selected_indices) + "\n")


def _bootstrap_individual_records(records: list[IndividualRecord], selected_indices: list[int]) -> list[IndividualRecord]:
    bootstrapped: list[IndividualRecord] = []
    duplicate_counts: dict[str, int] = {}
    for resample_position, source_index in enumerate(selected_indices, start=1):
        record = records[source_index]
        count = duplicate_counts.get(record.sample_id, 0) + 1
        duplicate_counts[record.sample_id] = count
        sample_id = record.sample_id if count == 1 else f"{record.sample_id}_boot{count:02d}"
        bootstrapped.append(IndividualRecord(sample_id=sample_id, sex=record.sex, population=record.population))
    return bootstrapped


def _group_by_population(records: list[IndividualRecord]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        grouped.setdefault(record.population, []).append(index)
    return grouped


def _stratified_bootstrap_indices(
    rng: random.Random,
    grouped_indices: dict[str, list[int]],
    population_sizes: dict[str, int] | None = None,
    proportional: bool = False,
) -> tuple[list[int], dict[str, int]]:
    if not grouped_indices:
        raise ValueError("Cannot bootstrap an empty dataset.")

    # By default every population is resampled to the size of the smallest one;
    # `population_sizes` overrides this per population (e.g. an oversized YRI).
    # With `proportional`, every population keeps its own size instead.
    default_count = min(len(indices) for indices in grouped_indices.values())
    if default_count < 1:
        raise ValueError("Cannot bootstrap an empty population.")
    population_sizes = {str(key): int(value) for key, value in (population_sizes or {}).items()}
    unknown = set(population_sizes) - set(grouped_indices)
    if unknown:
        raise ValueError(f"bootstrap_sizes names unknown populations: {', '.join(sorted(unknown))}")

    selected_indices: list[int] = []
    selection_counts: dict[str, int] = {}
    for population in sorted(grouped_indices):
        indices = grouped_indices[population]
        per_population_count = population_sizes.get(
            population,
            len(indices) if proportional else default_count,
        )
        if per_population_count < 1:
            raise ValueError(f"bootstrap size for {population} must be at least 1.")
        sampled = [indices[rng.randrange(len(indices))] for _ in range(per_population_count)]
        selected_indices.extend(sampled)
        selection_counts[population] = len(sampled)
    return selected_indices, selection_counts


def _is_holdout(record: IndividualRecord) -> bool:
    return record.population.endswith("_holdout")


def _write_resampled_dataset_to_dir(
    scenario: str,
    output_dir: Path,
    *,
    preprocessed_root: str | Path = DEFAULT_PREPROCESSED_ROOT,
    seed: int = 1,
    dry_run: bool = False,
    timestamp: str | None = None,
    population_sizes: dict[str, int] | None = None,
    proportional: bool = False,
) -> ResampledDataset:
    geno_in, snp_in, ind_in, poplist_in = load_preprocessed_inputs(
        scenario,
        preprocessed_root,
        timestamp=timestamp,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    source_records = read_individual_records(ind_in)
    reference_positions = [
        index for index, record in enumerate(source_records) if not _is_holdout(record)
    ]
    reference_records = [source_records[index] for index in reference_positions]
    if not reference_records:
        raise ValueError(f"No non-holdout individuals found for scenario '{scenario}'.")
    grouped_reference_positions = _group_by_population(reference_records)
    rng = random.Random(seed)
    selected_reference_positions, selection_counts = _stratified_bootstrap_indices(
        rng,
        grouped_reference_positions,
        population_sizes,
        proportional=proportional,
    )
    bootstrapped_records = _bootstrap_individual_records(
        reference_records,
        selected_reference_positions,
    )
    selected_source_positions = [
        reference_positions[position] for position in selected_reference_positions
    ]
    holdout_positions = [
        index for index, record in enumerate(source_records) if _is_holdout(record)
    ]
    selected_source_positions.extend(holdout_positions)
    bootstrapped_records.extend(source_records[index] for index in holdout_positions)

    selection_count = len(selected_source_positions)
    if not dry_run:
        (output_dir / "stage.txt").unlink(missing_ok=True)
        _write_bootstrapped_geno(geno_in, output_dir / "combined.geno", selected_source_positions)
        shutil.copyfile(snp_in, output_dir / "combined.snp")
        write_individual_records(bootstrapped_records, output_dir / "combined.ind")
        shutil.copyfile(poplist_in, output_dir / "combined.pops")
        (output_dir / "stage.txt").write_text("03_resampled\n")
        (output_dir / "seed.txt").write_text(f"{seed}\n")
        (output_dir / "bootstrap_counts.txt").write_text(
            "\n".join(f"{population}\t{count}" for population, count in sorted(selection_counts.items())) + "\n"
        )
        (output_dir / "bootstrap_indices.txt").write_text(
            "\n".join(str(index) for index in selected_source_positions) + "\n"
        )
    return ResampledDataset(
        dataset_dir=output_dir,
        ind=output_dir / "combined.ind",
        geno=output_dir / "combined.geno",
        snp=output_dir / "combined.snp",
        poplist=output_dir / "combined.pops",
        selection_count=selection_count,
    )


def load_preprocessed_inputs(
    scenario: str,
    preprocessed_root: str | Path = DEFAULT_PREPROCESSED_ROOT,
    *,
    timestamp: str | None = None,
) -> tuple[Path, Path, Path, Path]:
    root = Path(preprocessed_root) / scenario
    if timestamp is not None:
        root /= timestamp
    geno = root / "combined.geno"
    snp = root / "combined.snp"
    ind = root / "combined.ind"
    poplist = root / "combined.pops"
    missing = [p for p in (geno, snp, ind, poplist) if not p.exists()]
    if missing:
        raise ValueError(f"Missing preprocessed inputs for '{scenario}': {', '.join(str(p) for p in missing)}")
    return geno, snp, ind, poplist


def write_resampled_dataset(
    scenario: str,
    *,
    preprocessed_root: str | Path = DEFAULT_PREPROCESSED_ROOT,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    seed: int = 1,
    dry_run: bool = False,
    timestamp: str | None = None,
    resample_index: int = 1,
    population_sizes: dict[str, int] | None = None,
    proportional: bool = False,
) -> ResampledDataset:
    if resample_index < 1:
        raise ValueError("resample_index must be at least 1.")
    output_dir = Path(output_root) / scenario
    if timestamp is not None:
        output_dir /= timestamp
    output_dir /= f"resample_{resample_index:04d}"
    result = _write_resampled_dataset_to_dir(
        scenario,
        output_dir,
        preprocessed_root=preprocessed_root,
        seed=seed,
        dry_run=dry_run,
        timestamp=timestamp,
        population_sizes=population_sizes,
        proportional=proportional,
    )
    return result


def write_resampled_datasets(
    scenario: str,
    *,
    count: int,
    preprocessed_root: str | Path = DEFAULT_PREPROCESSED_ROOT,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    seed: int = 1,
    dry_run: bool = False,
    timestamp: str | None = None,
    population_sizes: dict[str, int] | None = None,
    proportional: bool = False,
) -> list[ResampledDataset]:
    if count < 1:
        raise ValueError("--count must be at least 1.")

    results: list[ResampledDataset] = []
    scenario_root = Path(output_root) / scenario
    if timestamp is not None:
        scenario_root /= timestamp
    started = time.perf_counter()
    LOGGER.info("Creating %d bootstrap resamples from %s", count, Path(preprocessed_root) / scenario)
    for index in range(1, count + 1):
        output_dir = scenario_root / f"resample_{index:04d}"
        results.append(
            _write_resampled_dataset_to_dir(
                scenario,
                output_dir,
                preprocessed_root=preprocessed_root,
                seed=seed + index - 1,
                dry_run=dry_run,
                timestamp=timestamp,
                population_sizes=population_sizes,
                proportional=proportional,
            )
        )
        LOGGER.info("Resample %d/%d written: %s", index, count, output_dir)
    LOGGER.info("Resampling complete in %.1fs", time.perf_counter() - started)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Materialize the resampled dataset.")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--preprocessed-root", default=str(DEFAULT_PREPROCESSED_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--count", type=int, default=1, help="Number of resampled datasets to create")
    parser.add_argument("--timestamp", help="Run identifier used for input and output directories")
    parser.add_argument("--dry-run", action="store_true")
    add_logging_arguments(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_stage_logging(
        "03_resample",
        args.scenario,
        args.output_root,
        log_file=args.log_file,
        no_color=args.no_color,
    )
    results = write_resampled_datasets(
        args.scenario,
        count=args.count,
        preprocessed_root=args.preprocessed_root,
        output_root=args.output_root,
        seed=args.seed,
        dry_run=args.dry_run,
        timestamp=args.timestamp,
    )
    for result in results:
        print(result.dataset_dir)


if __name__ == "__main__":
    main()
