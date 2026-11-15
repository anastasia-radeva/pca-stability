from __future__ import annotations

import argparse
from datetime import datetime
from dataclasses import dataclass, replace
import logging
import os
from pathlib import Path
import re
import sys
from fractions import Fraction
from typing import Sequence

import numpy as np
import pandas as pd


LOGGER = logging.getLogger("pca_stability")
DEFAULT_PGF_TEX_SYSTEM = os.environ.get("MPL_PGF_TEXSYSTEM", "pdflatex")


class ColorFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG: "\033[90m",
        logging.INFO: "\033[36m",
        logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m",
        logging.CRITICAL: "\033[1;31m",
    }

    def __init__(self, *, use_color: bool) -> None:
        super().__init__("%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        color = self.COLORS.get(record.levelno, "")
        return f"{color}{message}\033[0m" if self.use_color and color else message


def add_logging_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--log-file", help="Optional path for the stage log file")
    parser.add_argument("--no-color", action="store_true", help="Disable terminal log colors")


def add_pgf_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tex-system",
        choices=("pdflatex", "xelatex", "lualatex"),
        default=DEFAULT_PGF_TEX_SYSTEM,
        help=(
            "LaTeX engine used to measure PGF plot text; defaults to "
            "MPL_PGF_TEXSYSTEM or pdflatex."
        ),
    )


def save_pgf_figure(
    figure,
    path: str | Path,
    *,
    tex_system: str,
    reference_font_size: float,
) -> None:
    """Save a PGF fragment that inherits font settings from its LaTeX document."""

    import matplotlib.pyplot as plt

    with plt.rc_context(
        {
            "pgf.texsystem": tex_system,
            "pgf.rcfonts": False,
        }
    ):
        figure.savefig(path, bbox_inches="tight")
    pgf_path = Path(path)
    contents = pgf_path.read_text()
    contents = contents.replace(
        "\\begingroup%",
        "\\begingroup%\n\\providecommand{\\mathdefault}[1]{#1}%",
        1,
    )
    font_pattern = re.compile(r"\\fontsize\{([\d.]+)\}\{([\d.]+)\}\\selectfont")
    reference = Fraction(str(reference_font_size))

    def relative_font_size(match: re.Match[str]) -> str:
        font_size = Fraction(match.group(1)).limit_denominator(1000) / reference
        baseline_size = Fraction(match.group(2)).limit_denominator(1000) / reference
        return (
            r"\fontsize{\dimexpr\f@size pt*"
            f"{font_size.numerator}/{font_size.denominator}"
            r"\relax}{\dimexpr\f@size pt*"
            f"{baseline_size.numerator}/{baseline_size.denominator}"
            r"\relax}\selectfont"
        )

    pgf_path.write_text(font_pattern.sub(relative_font_size, contents))


def configure_stage_logging(
    stage: str,
    scenario: str,
    output_root: str | Path,
    *,
    log_file: str | Path | None = None,
    no_color: bool = False,
) -> Path:
    """Set up colored console logging and an uncolored file log for a stage CLI."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = Path(log_file) if log_file else Path(output_root) / "logs" / f"{scenario}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(
        ColorFormatter(
            use_color=sys.stderr.isatty() and not no_color and "NO_COLOR" not in os.environ
        )
    )
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logging.basicConfig(
        level=logging.INFO,
        handlers=[console_handler, file_handler],
        force=True,
    )
    LOGGER.info("Log file: %s", log_path)
    return log_path


def list_scenario_populations(scenario_name: str, config_path: str | Path) -> list[str]:
    """Return the fitted (reference) populations of a scenario.

    Imported lazily because ``pipeline.preprocess`` imports this module.
    """
    from pipeline import preprocess

    scenario = preprocess.get_scenario(scenario_name, str(config_path))
    return preprocess.list_reference_populations(scenario)


def _scenario_populations_main() -> None:
    parser = argparse.ArgumentParser(description="Print the fitted populations of a scenario.")
    parser.add_argument("--scenario", required=True)
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[2] / "conf" / "parameters" / "stdpopsim.yml"),
    )
    args = parser.parse_args()
    print(" ".join(list_scenario_populations(args.scenario, args.config)))


def parse_evec(evec_path: str | Path) -> tuple[np.ndarray, pd.DataFrame]:
    """Parse a smartpca .evec file into eigenvalues and labeled coordinates."""

    path = Path(evec_path)
    with path.open() as handle:
        eigenvalue_line = handle.readline().strip().split()[1:]
    eigenvalues = np.array([float(value) for value in eigenvalue_line], dtype=float)

    frame = pd.read_csv(path, sep=r"\s+", skiprows=1, header=None)
    pc_columns = [f"PC{i}" for i in range(1, frame.shape[1] - 1)]
    frame.columns = ["sample_id", *pc_columns, "population"]
    return eigenvalues, frame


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


if __name__ == "__main__":
    _scenario_populations_main()
