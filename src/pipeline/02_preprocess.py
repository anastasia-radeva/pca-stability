from __future__ import annotations

import argparse
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import numpy as np
import tskit
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.common import LOGGER, add_logging_arguments, configure_stage_logging


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "conf" / "parameters" / "stdpopsim.yml"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"


MAX_SAMPLE_ID_LENGTH = 20


@dataclass(frozen=True)
class ConversionStats:
    """Simple counter for sites retained during VCF conversion."""

    written_sites: int = 0
    multiallelic_sites: int = 0
    skipped_sites: int = 0


def load_scenarios(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load the shared stdpopsim scenario definitions."""

    with Path(config_path).open() as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a top-level mapping in {config_path}.")
    return data


def get_scenario(dictionary_name: str, config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Return one named simulation scenario."""

    scenarios = load_scenarios(config_path)
    if dictionary_name not in scenarios:
        available = ", ".join(sorted(scenarios))
        raise ValueError(f"Unknown scenario '{dictionary_name}'. Available scenarios: {available}")
    scenario = scenarios[dictionary_name]
    if not isinstance(scenario, dict):
        raise ValueError(f"Scenario '{dictionary_name}' must be a dictionary.")
    return scenario


def find_simulation_directories(
    dictionary_name: str,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    timestamp: str | None = None,
) -> list[Path]:
    """Find all timestamped simulation folders for one scenario."""

    root = Path(data_root)
    scenario_root = root / "01_simulated" / dictionary_name
    if not scenario_root.exists():
        raise ValueError(f"No simulation directory found for '{dictionary_name}' under {root / '01_simulated'}.")

    if timestamp is not None:
        directories = [scenario_root / timestamp]
    else:
        directories = sorted(
            path for path in scenario_root.iterdir() if path.is_dir() and (path / "simulation.ts").exists()
        )
    directories = [path for path in directories if path.is_dir() and (path / "simulation.ts").exists()]
    if not directories:
        raise ValueError(f"No simulation.ts files found for '{dictionary_name}' in {scenario_root}.")
    return directories


def build_individual_rows(scenario: dict) -> list[tuple[str, str, str]]:
    """Create stable individual labels from the scenario's population counts."""

    individuals = scenario.get("individuals")
    if not isinstance(individuals, dict) or not individuals:
        raise ValueError("Scenario must define a non-empty 'individuals' mapping.")

    rows: list[tuple[str, str, str]] = []
    for population, count in individuals.items():
        for index in range(1, int(count) + 1):
            rows.append((f"{population}_ind{index:03d}", "U", population))
    return rows


def write_ind_file(individual_rows: list[tuple[str, str, str]], ind_path: str | Path) -> Path:
    """Write one EIGENSTRAT .ind row per simulated individual."""

    path = Path(ind_path)
    path.write_text("\n".join(f"{sample_id} {sex} {population}" for sample_id, sex, population in individual_rows) + "\n")
    return path


def write_pop_file(populations: list[str], pop_path: str | Path) -> Path:
    """Write one population label per line."""

    path = Path(pop_path)
    path.write_text("\n".join(populations) + "\n")
    return path


def split_rows_by_population(
    individual_rows: list[tuple[str, str, str]],
    *,
    holdout_count: int | None,
    seed: int,
    projected_suffix: str = "_holdout",
) -> tuple[list[tuple[str, str, str]], list[int], list[int]]:
    """Mark holdout individuals by suffixing their IDs and population labels."""

    grouped: dict[str, list[int]] = {}
    for index, (_, _, population) in enumerate(individual_rows):
        grouped.setdefault(population, []).append(index)

    rng = random.Random(seed)
    reference_indices: list[int] = []
    holdout_indices: list[int] = []
    for population in sorted(grouped):
        indices = list(grouped[population])
        population_holdout_count = (
            holdout_count
            if holdout_count is not None
            else max(1, len(indices) // 3)
        )
        if population_holdout_count >= len(indices):
            raise ValueError(
                f"Population '{population}' has {len(indices)} individuals, "
                f"but the holdout count is {population_holdout_count}."
            )
        held_out = set(rng.sample(indices, k=population_holdout_count))
        holdout_indices.extend(index for index in indices if index in held_out)
        reference_indices.extend(index for index in indices if index not in held_out)

    reference_indices = sorted(reference_indices)
    holdout_indices = sorted(holdout_indices)
    marked_rows: list[tuple[str, str, str]] = []
    holdout_set = set(holdout_indices)
    for index, (sample_id, sex, population) in enumerate(individual_rows):
        if index in holdout_set:
            marked_rows.append((f"{sample_id}{projected_suffix}", sex, f"{population}{projected_suffix}"))
        else:
            marked_rows.append((sample_id, sex, population))
    return marked_rows, reference_indices, holdout_indices


def export_tree_sequence_to_vcf(
    ts_path: str | Path,
    vcf_path: str | Path,
    scenario: dict,
    individual_rows: list[tuple[str, str, str]],
) -> Path:
    """Export one tree sequence to a temporary diploid VCF.

    The tree sequence is written as diploid genotypes so the subsequent VCF to
    EIGENSTRAT conversion can follow the standard 0/1/2 genotype logic.
    """

    ts = tskit.load(ts_path)
    vcf_path = Path(vcf_path)
    ploidy = int(scenario.get("ploidy", 2))
    sample_names = [sample_id for sample_id, _, _ in individual_rows]
    expected_sample_count = len(sample_names) * ploidy

    # stdpopsim CLI output may populate the individuals table in a way that blocks
    # tskit's synthetic ploidy grouping for VCF export. We drop those assignments
    # here so write_vcf can group the sampled genomes into diploid records.
    tables = ts.dump_tables()
    tables.nodes.set_columns(
        flags=tables.nodes.flags,
        time=tables.nodes.time,
        population=tables.nodes.population,
        individual=np.full_like(tables.nodes.individual, tskit.NULL),
        metadata=tables.nodes.metadata,
        metadata_offset=tables.nodes.metadata_offset,
    )
    tables.individuals.clear()
    vcf_ts = tables.tree_sequence()

    with vcf_path.open("w") as handle:
        vcf_ts.write_vcf(
            handle,
            ploidy=ploidy,
            contig_id=str(scenario["contig"]).replace("chr", ""),
            individual_names=sample_names,
        )
    return vcf_path


def decode_gt_string(gt_string: str) -> str:
    """Convert one VCF genotype field into one EIGENSTRAT genotype character.

    This is a Python 3 port of the provided vcf2eigenstrat logic:
    - 0 = homozygous reference
    - 1 = heterozygous
    - 2 = homozygous alternate
    - 9 = missing or unsupported
    """

    genotype = gt_string.split(":")[0].replace("|", "/")
    if genotype == "0":
        return "0"
    if genotype == "1":
        return "2"
    if genotype == "0/0":
        return "0"
    if genotype in {"0/1", "1/0"}:
        return "1"
    if genotype == "1/1":
        return "2"
    return "9"


def vcf_to_eigenstrat(
    vcf_path: str | Path,
    out_prefix: str | Path,
    *,
    run_label: str,
) -> tuple[Path, Path, Path, ConversionStats]:
    """Convert one diploid VCF to EIGENSTRAT."""

    vcf_path = Path(vcf_path)
    out_prefix = Path(out_prefix)
    snp_path = out_prefix.with_suffix(".snp")
    ind_path = out_prefix.with_suffix(".ind")
    geno_path = out_prefix.with_suffix(".geno")

    stats = ConversionStats()
    sample_ids: list[str] = []

    with vcf_path.open() as vcf_handle, snp_path.open("w") as snp_handle, ind_path.open("w") as ind_handle, geno_path.open("w") as geno_handle:
        for line in vcf_handle:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                sample_ids = line.split()[9:]
                for sample_id in sample_ids:
                    ind_handle.write(f"{sample_id}\tU\tPOP\n")
                continue

            bits = line.split()
            ref = bits[3]
            alt = bits[4]
            alt_alleles = [allele for allele in alt.split(",") if allele]
            if len(alt_alleles) > 1:
                stats = ConversionStats(
                    written_sites=stats.written_sites,
                    multiallelic_sites=stats.multiallelic_sites + 1,
                    skipped_sites=stats.skipped_sites + 1,
                )
                continue

            snp_id = bits[2] if bits[2] != "." else f"{bits[0]}:{bits[1]}"
            snp_handle.write("    ".join([f"{run_label}_{snp_id}", bits[0], "0.0", bits[1], ref, alt]) + "\n")
            geno_handle.write("".join(decode_gt_string(gt) for gt in bits[9:]) + "\n")
            stats = ConversionStats(
                written_sites=stats.written_sites + 1,
                multiallelic_sites=stats.multiallelic_sites + int(len(alt_alleles) > 1),
                skipped_sites=stats.skipped_sites,
            )

    return snp_path, ind_path, geno_path, stats


def append_file(source: str | Path, destination_handle) -> None:
    """Append a text file into an already open destination handle."""

    with Path(source).open() as handle:
        for line in handle:
            destination_handle.write(line)


def append_selected_genotypes(source: str | Path, destination_handle, column_indices: list[int]) -> None:
    """Append genotype rows after selecting individual columns."""

    with Path(source).open() as handle:
        for line in handle:
            values = line.rstrip("\n")
            destination_handle.write("".join(values[index] for index in column_indices) + "\n")


def is_eigenstrat_scenario(scenario: dict) -> bool:
    """Real-data scenarios supply EIGENSTRAT files instead of a simulation."""

    return scenario.get("source") == "eigenstrat"


@dataclass(frozen=True)
class EigenstratInput:
    prefix: Path
    rows: list[tuple[str, str, str]]
    projected_count: int
    reference_counts: dict[str, int]
    kept_populations: list[str]


def load_eigenstrat_input(scenario: dict) -> EigenstratInput:
    """Read the .ind of a real-data scenario and decide which modern populations are fitted.

    The first `projected_individuals` rows are the individuals that are only
    projected (e.g. ancient samples); their label is the modern population they
    are assigned to, or "None" if they have no modern equivalent. All remaining
    rows form the reference panel; populations smaller than
    `min_population_size` are dropped.
    """

    prefix = Path(scenario["eigenstrat_prefix"])
    if not prefix.is_absolute():
        prefix = PROJECT_ROOT / prefix
    rows: list[tuple[str, str, str]] = []
    with prefix.with_suffix(".ind").open() as handle:
        for line in handle:
            fields = line.split()
            if fields:
                rows.append((fields[0], fields[1], fields[2]))
    projected_count = int(scenario.get("projected_individuals", 0))
    if not 0 < projected_count < len(rows):
        raise ValueError("'projected_individuals' must be between 1 and the number of individuals - 1.")
    reference_counts: dict[str, int] = {}
    for _, _, population in rows[projected_count:]:
        reference_counts[population] = reference_counts.get(population, 0) + 1
    min_size = int(scenario.get("min_population_size", 0))
    kept = sorted(population for population, count in reference_counts.items() if count >= min_size)
    return EigenstratInput(prefix, rows, projected_count, reference_counts, kept)


def list_reference_populations(scenario: dict) -> list[str]:
    """Populations fitted by the scenario, in the order used for perturbation pathways."""

    if is_eigenstrat_scenario(scenario):
        return load_eigenstrat_input(scenario).kept_populations
    return list(scenario["individuals"])


def unpack_packed_genotypes(
    geno_path: str | Path,
    destination_handle,
    column_indices: list[int],
    *,
    chunk_snps: int = 20000,
) -> int:
    """Write a packed EIGENSTRAT .geno as text rows, keeping only `column_indices`.

    Text EIGENSTRAT genotypes are the count of reference alleles (0, 1, 2) with
    9 for missing. In the packed format each individual uses two bits, most
    significant bits first: 00 -> 0, 01 -> 1, 10 -> 2, 11 -> missing
    (verified against EIGENSOFT's convertf).
    """

    lookup = np.frombuffer(b"0129", dtype=np.uint8)
    shifts = np.array([6, 4, 2, 0], dtype=np.uint8)
    columns = np.asarray(column_indices, dtype=np.int64)
    written = 0
    with Path(geno_path).open("rb") as handle:
        header = handle.read(48).split()
        individual_count, snp_count = int(header[1]), int(header[2])
        record_length = max(48, (individual_count + 3) // 4)
        handle.seek(record_length)
        remaining = snp_count
        while remaining > 0:
            take = min(chunk_snps, remaining)
            raw = handle.read(take * record_length)
            if len(raw) != take * record_length:
                raise ValueError(f"Packed genotype file {geno_path} is truncated.")
            packed = np.frombuffer(raw, dtype=np.uint8).reshape(take, record_length)
            codes = (packed[:, :, None] >> shifts) & 3
            codes = codes.reshape(take, record_length * 4)[:, :individual_count]
            text = np.empty((take, len(columns) + 1), dtype=np.uint8)
            text[:, :-1] = lookup[codes[:, columns]]
            text[:, -1] = ord("\n")
            destination_handle.write(text.tobytes().decode("ascii"))
            remaining -= take
            written += take
    return written


def preprocess_eigenstrat(
    dictionary_name: str,
    scenario: dict,
    *,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    timestamp: str | None = None,
) -> Path:
    """Prepare a real-data EIGENSTRAT dataset in the layout produced for simulations.

    Projected individuals receive the `_holdout` suffix on their ID and label,
    which is what the downstream stages use to decide who is fitted and who is
    only projected. Reference populations below `min_population_size` are removed
    and projected individuals assigned to them are relabelled "None".
    """

    started = time.perf_counter()
    source = load_eigenstrat_input(scenario)
    kept = set(source.kept_populations)
    output_dir = Path(data_root) / "02_preprocessed" / dictionary_name
    if timestamp is not None:
        output_dir /= timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_columns: list[int] = []
    marked_rows: list[tuple[str, str, str]] = []
    renamed_ids: list[tuple[str, str]] = []
    for index, (sample_id, sex, population) in enumerate(source.rows):
        # smartpca rejects IDs of 40+ characters and the pipeline appends
        # "_holdout" / "_bootNN", so long IDs are replaced (mapping is kept).
        if len(sample_id) > MAX_SAMPLE_ID_LENGTH:
            short_id = f"{'A' if index < source.projected_count else 'M'}{index + 1:05d}"
            renamed_ids.append((short_id, sample_id))
            sample_id = short_id
        if index < source.projected_count:
            label = population if population in kept else "None"
            marked_rows.append((f"{sample_id}_holdout", sex, f"{label}_holdout"))
        elif population in kept:
            marked_rows.append((sample_id, sex, population))
        else:
            continue
        selected_columns.append(index)

    geno_source = source.prefix.with_suffix(".geno")
    with geno_source.open("rb") as handle:
        packed = handle.read(4) == b"GENO"
    with (output_dir / "combined.geno").open("w") as combined_geno:
        if packed:
            site_count = unpack_packed_genotypes(geno_source, combined_geno, selected_columns)
        else:
            append_selected_genotypes(geno_source, combined_geno, selected_columns)
            site_count = _line_count(output_dir / "combined.geno")
    shutil.copyfile(source.prefix.with_suffix(".snp"), output_dir / "combined.snp")
    write_ind_file(marked_rows, output_dir / "combined.ind")
    write_pop_file(source.kept_populations, output_dir / "combined.pops")
    (output_dir / "id_map.tsv").write_text(
        "".join(f"{short_id}\t{original_id}\n" for short_id, original_id in renamed_ids)
    )
    dropped = {
        population: count
        for population, count in sorted(source.reference_counts.items())
        if population not in kept
    }
    (output_dir / "summary.txt").write_text(
        "\n".join(
            [
                f"scenario: {dictionary_name}",
                f"source: eigenstrat ({source.prefix})",
                f"individuals_reference: {sum(source.reference_counts[p] for p in kept)}",
                f"individuals_projected: {source.projected_count}",
                f"populations: {len(kept)}",
                f"min_population_size: {int(scenario.get('min_population_size', 0))}",
                f"dropped_populations: {dropped}",
                f"total_sites: {site_count}",
            ]
        )
        + "\n"
    )
    LOGGER.info(
        "EIGENSTRAT preprocessing complete in %.1fs; %d sites, %d populations, %d projected individuals",
        time.perf_counter() - started,
        site_count,
        len(kept),
        source.projected_count,
    )
    return output_dir


def _line_count(path: Path) -> int:
    with path.open() as handle:
        return sum(1 for line in handle if line.strip())


def preprocess_scenario(
    dictionary_name: str,
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    holdout_count: int | None = None,
    holdout_seed: int | None = None,
    timestamp: str | None = None,
) -> Path:
    """Convert simulations into reference and holdout EIGENSTRAT datasets."""

    started = time.perf_counter()
    scenario = get_scenario(dictionary_name, config_path)
    if is_eigenstrat_scenario(scenario):
        return preprocess_eigenstrat(
            dictionary_name,
            scenario,
            data_root=data_root,
            timestamp=timestamp,
        )
    simulation_directories = find_simulation_directories(dictionary_name, data_root, timestamp)
    output_dir = Path(data_root) / "02_preprocessed" / dictionary_name
    if timestamp is not None:
        output_dir /= timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = output_dir / "_tmp_vcf"
    temp_dir.mkdir(parents=True, exist_ok=True)
    true_vcf_dir = output_dir / "vcfs"
    true_vcf_dir.mkdir(parents=True, exist_ok=True)

    geno_path = output_dir / "combined.geno"
    snp_path = output_dir / "combined.snp"
    ind_path = output_dir / "combined.ind"
    pop_path = output_dir / "combined.pops"
    source_path = output_dir / "sources.txt"

    individual_rows = build_individual_rows(scenario)
    split_seed = int(holdout_seed if holdout_seed is not None else scenario.get("seed", 1))
    marked_rows, reference_indices, holdout_indices = split_rows_by_population(
        individual_rows,
        holdout_count=holdout_count,
        seed=split_seed,
    )
    populations = list(scenario["individuals"].keys())
    write_ind_file(marked_rows, ind_path)
    write_pop_file(populations, pop_path)
    source_path.write_text("\n".join(str(path) for path in simulation_directories) + "\n")

    total_written = 0
    total_multiallelic = 0
    per_simulation_stats: list[str] = []
    LOGGER.info(
        "Converting %d simulation(s) into EIGENSTRAT; output: %s",
        len(simulation_directories),
        output_dir,
    )
    with (
        geno_path.open("w") as combined_geno,
        snp_path.open("w") as combined_snp,
    ):
        for index, simulation_dir in enumerate(simulation_directories, start=1):
            run_label = simulation_dir.name
            vcf_path = export_tree_sequence_to_vcf(
                simulation_dir / "simulation.ts",
                temp_dir / f"{run_label}.vcf",
                scenario,
                individual_rows,
            )
            run_prefix = temp_dir / run_label
            run_snp, run_ind, run_geno, stats = vcf_to_eigenstrat(
                vcf_path,
                run_prefix,
                run_label=run_label,
            )

            true_vcf_copy = true_vcf_dir / f"{run_label}.vcf"
            true_vcf_copy.write_text(vcf_path.read_text())
            vcf_path.unlink(missing_ok=True)

            append_selected_genotypes(run_geno, combined_geno, list(range(len(individual_rows))))
            append_file(run_snp, combined_snp)
            total_written += stats.written_sites
            total_multiallelic += stats.multiallelic_sites
            per_simulation_stats.append(
                f"{run_label}: written_sites={stats.written_sites}, multiallelic_sites={stats.multiallelic_sites}, skipped_sites={stats.skipped_sites}"
            )

            # Keep the original VCF so the multiallelic simulation output remains visible.
            # Only the temporary EIGENSTRAT fragments are removed after concatenation.
            for temp_file in (run_snp, run_ind, run_geno):
                temp_file.unlink(missing_ok=True)

    temp_dir.rmdir()
    (output_dir / "summary.txt").write_text(
        "\n".join(
            [
                f"scenario: {dictionary_name}",
                f"simulations_merged: {len(simulation_directories)}",
                f"individuals_total: {len(individual_rows)}",
                f"individuals_reference: {len(reference_indices)}",
                f"individuals_holdout: {len(holdout_indices)}",
                "holdout_count_per_population: "
                + (
                    "one third (rounded down, minimum one)"
                    if holdout_count is None
                    else str(holdout_count)
                ),
                f"holdout_seed: {split_seed}",
                f"populations: {len(scenario['individuals'])}",
                f"total_sites: {total_written}",
                f"excluded_multiallelic_sites: {total_multiallelic}",
            ]
        )
        + "\n"
    )
    LOGGER.info(
        "Preprocessing complete in %.1fs; %d sites retained, %d multiallelic sites excluded",
        time.perf_counter() - started,
        total_written,
        total_multiallelic,
    )
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI so this stage mirrors the simulation stage."""

    parser = argparse.ArgumentParser(
        description="Convert stdpopsim tree sequences to merged EIGENSTRAT files via VCF."
    )
    parser.add_argument(
        "--scenario",
        required=True,
        help="Scenario name from conf/parameters/stdpopsim.yml",
    )
    parser.add_argument("--timestamp", help="Use the simulation and preprocessing run with this timestamp")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to the stdpopsim YAML config")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="Root directory containing stdpopsim outputs")
    parser.add_argument(
        "--holdout-count",
        type=int,
        default=None,
        help="Individuals held out per population; defaults to one third, rounded down (minimum one).",
    )
    parser.add_argument(
        "--holdout-seed",
        type=int,
        help="Seed for the preprocessing holdout split; defaults to the scenario seed",
    )
    add_logging_arguments(parser)
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    configure_stage_logging(
        "02_preprocess",
        args.scenario,
        Path(args.data_root) / "02_preprocessed",
        log_file=args.log_file,
        no_color=args.no_color,
    )
    output_dir = preprocess_scenario(
        args.scenario,
        config_path=args.config,
        data_root=args.data_root,
        holdout_count=args.holdout_count,
        holdout_seed=args.holdout_seed,
        timestamp=args.timestamp,
    )
    print(output_dir)


if __name__ == "__main__":
    main()
