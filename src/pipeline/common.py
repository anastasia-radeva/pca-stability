from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class IndividualRecord:
    """One row of an EIGENSTRAT .ind file."""

    sample_id: str
    sex: str
    population: str


@dataclass(frozen=True)
class PCAPaths:
    """All files needed to run and parse one smartpca analysis."""

    geno: Path
    snp: Path
    ind: Path
    evec: Path
    eval: Path
    log: Path
    poplist_path: Path
    populations: tuple[str, ...]


@dataclass(frozen=True)
class PCAResult:
    """Parsed smartpca output together with its file bundle."""

    eigenvalues: object
    eigenvectors: object
    ids: object
    populations: object
    paths: PCAPaths


@dataclass(frozen=True)
class ResampleResult:
    """Metadata describing how a derived dataset was created."""

    paths: PCAPaths
    retained_ids: tuple[str, ...]
    projected_ids: tuple[str, ...] = ()
    description: str = ""


def parse_pop_list(poplist_path: str | Path) -> list[str]:
    """Read one population label per line."""

    path = Path(poplist_path)
    return sorted(line.strip() for line in path.read_text().splitlines() if line.strip())


def build_data_paths(
    geno_file: str | Path,
    snp_file: str | Path,
    ind_file: str | Path,
    output_dir: str | Path,
    poplist_path: str | Path,
    *,
    label: str | None = None,
) -> PCAPaths:
    """Build the standard output paths for one PCA run."""

    populations = tuple(parse_pop_list(poplist_path))
    base_name = label or "_".join(populations)
    output_path = Path(output_dir)
    return PCAPaths(
        geno=Path(geno_file),
        snp=Path(snp_file),
        ind=Path(ind_file),
        evec=output_path / f"{base_name}.evec",
        eval=output_path / f"{base_name}.eval",
        log=output_path / f"{base_name}.log",
        poplist_path=Path(poplist_path),
        populations=populations,
    )


def clone_paths(paths: PCAPaths, **changes) -> PCAPaths:
    """Return a modified copy of a path bundle."""

    return replace(paths, **changes)


def read_individual_records(ind_path: str | Path) -> list[IndividualRecord]:
    """Parse a .ind file into structured rows."""

    records: list[IndividualRecord] = []
    for line in Path(ind_path).read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        sex = parts[1] if len(parts) > 1 else "U"
        population = parts[2] if len(parts) > 2 else "UNKNOWN"
        records.append(IndividualRecord(sample_id=parts[0], sex=sex, population=population))
    return records


def write_individual_records(records: Sequence[IndividualRecord], destination: str | Path) -> Path:
    """Write structured rows back to EIGENSTRAT .ind format."""

    destination_path = Path(destination)
    destination_path.write_text(
        "\n".join(f"{record.sample_id} {record.sex} {record.population}" for record in records) + "\n"
    )
    return destination_path


def write_population_file(populations: Sequence[str], destination: str | Path) -> Path:
    """Write one population label per line."""

    destination_path = Path(destination)
    destination_path.write_text("\n".join(populations) + "\n")
    return destination_path


def ensure_population_file(
    ind_path: str | Path,
    destination: str | Path,
    selected_populations: Sequence[str] | None = None,
) -> Path:
    """Create a poplist file from an .ind file when none is supplied."""

    if selected_populations is None:
        selected_populations = sorted({record.population for record in read_individual_records(ind_path)})
    return write_population_file(selected_populations, destination)
