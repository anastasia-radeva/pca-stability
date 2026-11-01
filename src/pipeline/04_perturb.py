from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from .common import (
        LOGGER,
        IndividualRecord,
        add_logging_arguments,
        configure_stage_logging,
        parse_evec,
        read_individual_records,
        write_individual_records,
        write_population_file,
    )
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline.common import (
        LOGGER,
        IndividualRecord,
        add_logging_arguments,
        configure_stage_logging,
        parse_evec,
        read_individual_records,
        write_individual_records,
        write_population_file,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESAMPLED_ROOT = PROJECT_ROOT / "data" / "03_resampled"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "04_perturbed"
DEFAULT_BASELINE_PCA_ROOT = PROJECT_ROOT / "data" / "05_pca"

PROJECTED_SUFFIX = "_holdout"
MULTI_MIN_KEEP = 3


@dataclass(frozen=True)
class PerturbedDataset:
    dataset_dir: Path
    ind: Path
    geno: Path
    snp: Path
    poplist: Path
    retained_count: int
    removed_count: int
    perturbation: str


def split_projected_population(population: str, suffix: str = PROJECTED_SUFFIX) -> tuple[str, bool]:
    if population.endswith(suffix):
        return population[: -len(suffix)], True
    return population, False


def load_resampled_inputs(
    scenario: str,
    resampled_root: str | Path = DEFAULT_RESAMPLED_ROOT,
    resample_name: str | None = None,
    timestamp: str | None = None,
) -> tuple[Path, Path, Path, Path]:
    root = Path(resampled_root) / scenario
    if timestamp:
        root /= timestamp
    if resample_name:
        root /= resample_name
    geno = root / "combined.geno"
    snp = root / "combined.snp"
    ind = root / "combined.ind"
    poplist = root / "combined.pops"
    missing = [p for p in (geno, snp, ind, poplist) if not p.exists()]
    if missing:
        raise ValueError(f"Missing resampled inputs for '{scenario}': {', '.join(str(p) for p in missing)}")
    return geno, snp, ind, poplist


def parse_quantiles(populations: list[str], value) -> dict[str, float]:
    if isinstance(value, dict):
        result = {population: float(value.get(population, 1.0)) for population in populations}
    elif isinstance(value, list):
        if len(value) != len(populations):
            raise ValueError(f"Expected one fraction per population in sorted order {populations}.")
        result = {population: float(fraction) for population, fraction in zip(populations, value, strict=True)}
    else:
        raise ValueError("keep_fractions must be a dict or a list.")

    for population, fraction in result.items():
        if not 0.0 < fraction <= 0.9:
            raise ValueError(f"Fraction for '{population}' must be in (0, 0.9], got {fraction}.")
    return result


def load_baseline_pca_frame(
    scenario: str,
    baseline_pca_root: str | Path = DEFAULT_BASELINE_PCA_ROOT,
    resample_name: str | None = None,
    timestamp: str | None = None,
):
    evec_path = Path(baseline_pca_root) / scenario / "unperturbed"
    if timestamp:
        evec_path /= timestamp
    if resample_name:
        evec_path /= resample_name
    evec_path /= "combined.evec"
    if not evec_path.exists():
        raise ValueError(f"Missing baseline PCA output for '{scenario}': {evec_path}")
    _, frame = parse_evec(evec_path)
    return frame


def mahalanobis_scores(frame, pc_columns: list[str], population_column: str = "population") -> dict[str, float]:
    scores: dict[str, float] = {}
    for population, group in frame.groupby(population_column, sort=True):
        coords = group[pc_columns].to_numpy(dtype=float)
        center = coords.mean(axis=0)
        if coords.shape[0] < 2:
            cov = np.eye(coords.shape[1], dtype=float)
        else:
            cov = np.cov(coords, rowvar=False)
        cov = np.atleast_2d(cov)
        cov_inv = np.linalg.pinv(cov)
        for index, row in group.iterrows():
            delta = row[pc_columns].to_numpy(dtype=float) - center
            scores[str(row["sample_id"])] = float(np.sqrt(delta @ cov_inv @ delta))
    return scores


def _keep_count(size: int, removal_fraction: float) -> int:
    """Individuals to keep: removal is floored, so 40% of 2 removes 0."""
    # Round first to avoid float artefacts such as 10 * 0.3 -> 3.0000000000000004.
    return math.ceil(round(size * (1.0 - removal_fraction), 9))


def select_population_records(
    records: list[IndividualRecord],
    *,
    perturbation: str,
    keep_fractions=None,
    population: str | None = None,
    removal_fraction: float | None = None,
    min_population_size: int | None = None,
    seed: int = 1,
    baseline_pca_root: str | Path = DEFAULT_BASELINE_PCA_ROOT,
    scenario: str | None = None,
    resample_name: str | None = None,
    timestamp: str | None = None,
) -> tuple[list[int], list[IndividualRecord], list[IndividualRecord]]:
    grouped: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        base_population, is_holdout = split_projected_population(record.population)
        if is_holdout:
            continue
        grouped.setdefault(base_population, []).append(index)

    populations = sorted(grouped)
    rng = random.Random(seed)

    if perturbation in {"random", "random_disbalance"}:
        if population not in grouped:
            raise ValueError(f"random perturbation requires a known target population, got {population!r}.")
        if removal_fraction is None:
            raise ValueError("random perturbation requires --removal-fraction.")
        if not 0.0 < removal_fraction <= 1.0:
            raise ValueError("removal_fraction must be in (0, 1].")
        keep_count = _keep_count(len(grouped[population]), removal_fraction)
        retained_indices = [
            index
            for pop, indices in grouped.items()
            if pop != population
            for index in indices
        ]
        retained_indices.extend(sorted(rng.sample(grouped[population], k=keep_count)))
        retained_indices.extend(
            index for index, record in enumerate(records) if split_projected_population(record.population)[1]
        )
        retained = [records[index] for index in retained_indices]
        retained_set = set(retained_indices)
        removed = [record for i, record in enumerate(records) if i not in retained_set]
        return retained_indices, retained, removed

    if perturbation == "random_multi":
        if removal_fraction is None:
            raise ValueError("random_multi perturbation requires --removal-fraction.")
        if not 0.0 < removal_fraction < 1.0:
            raise ValueError("removal_fraction must be in (0, 1).")
        # Every population with at least `min_population_size` individuals in
        # this resample is thinned at once; 0 targets all populations.
        threshold = int(min_population_size or 0)
        targets = [pop for pop in populations if len(grouped[pop]) >= threshold]
        if not targets:
            raise ValueError(f"No population has at least {threshold} individuals.")
        retained_set = {
            index for pop, indices in grouped.items() if pop not in targets for index in indices
        }
        for pop in targets:
            size = len(grouped[pop])
            # Keep three so a population stays usable for per-population covariances.
            keep_count = min(size, max(MULTI_MIN_KEEP, _keep_count(size, removal_fraction)))
            retained_set.update(rng.sample(grouped[pop], k=keep_count))
        retained_set.update(
            index for index, record in enumerate(records) if split_projected_population(record.population)[1]
        )
        retained_indices = sorted(retained_set)
        retained = [records[index] for index in retained_indices]
        removed = [record for i, record in enumerate(records) if i not in retained_set]
        return retained_indices, retained, removed

    if perturbation in {"non_random", "non-random", "quantile"}:
        if population not in grouped:
            raise ValueError(f"non_random perturbation requires a known target population, got {population!r}.")
        if removal_fraction is None:
            raise ValueError("non_random perturbation requires --removal-fraction.")
        if not 0.0 < removal_fraction <= 1.0:
            raise ValueError("removal_fraction must be in (0, 1].")
        if scenario is None:
            raise ValueError("non-random perturbation requires a scenario name.")
        baseline_frame = load_baseline_pca_frame(
            scenario,
            baseline_pca_root=baseline_pca_root,
            resample_name=resample_name,
            timestamp=timestamp,
        )
        pc_columns = [column for column in baseline_frame.columns if column.startswith("PC")][:2]
        if len(pc_columns) < 2:
            raise ValueError("Baseline PCA output does not contain at least two principal components.")
        scores = mahalanobis_scores(baseline_frame, pc_columns)
        target_indices = grouped[population]
        keep_count = round(len(target_indices) * (1.0 - removal_fraction))
        ordered = sorted(
            target_indices,
            key=lambda idx: scores.get(records[idx].sample_id, 0.0),
            reverse=True,
        )
        retained_indices = [
            index for pop, indices in grouped.items() if pop != population for index in indices
        ]
        if keep_count:
            retained_indices.extend(ordered[-keep_count:])
        retained_indices.extend(
            index for index, record in enumerate(records) if split_projected_population(record.population)[1]
        )
        retained_set = set(retained_indices)
        retained = [records[index] for index in retained_indices]
        removed = [record for i, record in enumerate(records) if i not in retained_set]
        return retained_indices, retained, removed

    if perturbation in {"remove_population", "extreme"}:
        if population is None or not str(population).strip():
            raise ValueError("remove_population requires a non-empty 'population' parameter.")
        target = str(population)
        retained = [
            record for record in records
            if split_projected_population(record.population)[0] != target
            or split_projected_population(record.population)[1]
        ]
        removed = [
            record for record in records
            if split_projected_population(record.population)[0] == target
            and not split_projected_population(record.population)[1]
        ]
        if not retained:
            raise ValueError("Removing one population leaves no populations to analyse.")
        retained_indices = [index for index, record in enumerate(records) if record in retained]
        return retained_indices, retained, removed

    raise ValueError(
        "Unsupported perturbation. Expected one of: random, random_disbalance, random_multi, non_random, non-random, quantile, remove_population, extreme."
    )


def _write_geno_subset(source: Path, destination: Path, retained_indices: list[int]) -> None:
    with source.open() as src, destination.open("w") as dst:
        for line in src:
            line = line.rstrip("\n")
            dst.write("".join(line[index] for index in retained_indices) + "\n")


def perturb_dataset(
    scenario: str,
    *,
    resampled_root: str | Path = DEFAULT_RESAMPLED_ROOT,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    baseline_pca_root: str | Path = DEFAULT_BASELINE_PCA_ROOT,
    perturbation: str = "unperturbed",
    output_perturbation: str | None = None,
    keep_fractions=None,
    population: str | None = None,
    removal_fraction: float | None = None,
    min_population_size: int | None = None,
    seed: int = 1,
    dry_run: bool = False,
    resample_name: str | None = None,
    timestamp: str | None = None,
) -> PerturbedDataset:
    started = time.perf_counter()
    geno_in, snp_in, ind_in, poplist_in = load_resampled_inputs(
        scenario,
        resampled_root,
        resample_name=resample_name,
        timestamp=timestamp,
    )
    source_records = read_individual_records(ind_in)

    if perturbation in {"unperturbed", "", None}:
        retained_positions = [index for index, record in enumerate(source_records) if not split_projected_population(record.population)[1]]
        retained_records = [source_records[index] for index in retained_positions]
        removed_records: list[IndividualRecord] = []
    else:
        retained_positions, retained_records, removed_records = select_population_records(
            source_records,
            perturbation=perturbation,
            keep_fractions=keep_fractions,
            population=population,
            seed=seed,
            baseline_pca_root=baseline_pca_root,
            scenario=scenario,
            resample_name=resample_name,
            removal_fraction=removal_fraction,
            min_population_size=min_population_size,
            timestamp=timestamp,
        )

    output_dir = Path(output_root) / scenario / (output_perturbation or perturbation)
    if timestamp:
        output_dir /= timestamp
    if resample_name:
        output_dir /= resample_name
    output_dir.mkdir(parents=True, exist_ok=True)

    if not dry_run:
        (output_dir / "stage.txt").unlink(missing_ok=True)
        _write_geno_subset(geno_in, output_dir / "combined.geno", retained_positions)
        shutil.copyfile(snp_in, output_dir / "combined.snp")
        write_individual_records(retained_records, output_dir / "combined.ind")
        fit_populations = {
            split_projected_population(record.population)[0]
            for record in retained_records
            if not split_projected_population(record.population)[1]
        }
        write_population_file(sorted(fit_populations), output_dir / "combined.pops")
        (output_dir / "stage.txt").write_text("04_perturbed\n")
        if removed_records:
            (output_dir / "removed.ind").write_text(
                "\n".join(f"{record.sample_id} {record.sex} {record.population}" for record in removed_records) + "\n"
            )

    LOGGER.info(
        "%s perturbation complete for %s%s: retained=%d removed=%d (%.1fs)",
        perturbation,
        scenario,
        f"/{resample_name}" if resample_name else "",
        len(retained_records),
        len(removed_records),
        time.perf_counter() - started,
    )
    return PerturbedDataset(
        dataset_dir=output_dir,
        ind=output_dir / "combined.ind",
        geno=output_dir / "combined.geno",
        snp=output_dir / "combined.snp",
        poplist=output_dir / "combined.pops",
        retained_count=len(retained_records),
        removed_count=len(removed_records),
        perturbation=output_perturbation or perturbation,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apply perturbations to a resampled dataset.")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--resampled-root", default=str(DEFAULT_RESAMPLED_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--baseline-pca-root", default=str(DEFAULT_BASELINE_PCA_ROOT))
    parser.add_argument("--perturbation", default="unperturbed")
    parser.add_argument("--output-perturbation", help="Optional distinct output directory label")
    parser.add_argument("--resample-name", help="Optional resample_XXXX directory to perturb.")
    parser.add_argument("--timestamp", help="Run timestamp for resampled inputs and outputs")
    parser.add_argument("--removal-fraction", type=float, help="Fraction to remove from the target population (0.1-0.9).")
    parser.add_argument("--population", help="Population to remove for the extreme perturbation mode.")
    parser.add_argument(
        "--min-population-size",
        type=int,
        help="random_multi only: thin every population with at least this many individuals (0 = all).",
    )
    parser.add_argument(
        "--keep-fractions",
        help="JSON-like mapping or list of fractions used by the random and non-random perturbation modes.",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    add_logging_arguments(parser)
    return parser


def parse_keep_fractions(value: str | None):
    if value in {None, ""}:
        return None
    parsed = json.loads(value)
    if not isinstance(parsed, (dict, list)):
        raise argparse.ArgumentTypeError("--keep-fractions must be a JSON object or JSON array.")
    return parsed


def main() -> None:
    args = build_parser().parse_args()
    configure_stage_logging(
        "04_perturb",
        args.scenario,
        args.output_root,
        log_file=args.log_file,
        no_color=args.no_color,
    )
    print(
        perturb_dataset(
            args.scenario,
            resampled_root=args.resampled_root,
            output_root=args.output_root,
            baseline_pca_root=args.baseline_pca_root,
            perturbation=args.perturbation,
            output_perturbation=args.output_perturbation,
            population=args.population,
            keep_fractions=parse_keep_fractions(args.keep_fractions),
            seed=args.seed,
            resample_name=args.resample_name,
            removal_fraction=args.removal_fraction,
            min_population_size=args.min_population_size,
            dry_run=args.dry_run,
            timestamp=args.timestamp,
        ).dataset_dir
    )


if __name__ == "__main__":
    main()
