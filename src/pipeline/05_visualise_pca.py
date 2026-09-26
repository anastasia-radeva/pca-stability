from __future__ import annotations

import argparse
import os
import sys
import time
from itertools import cycle
from pathlib import Path

import pandas as pd

try:
    from .common import LOGGER, add_logging_arguments, configure_stage_logging
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline.common import LOGGER, add_logging_arguments, configure_stage_logging


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PCA_ROOT = PROJECT_ROOT / "data" / "05_pca"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "05_visualise_pca"

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

PLOT_COLOR = "#74A12E"
REFERENCE_COLOR = "#FB7A2A"
INTERVAL_COLOR = "#E9AEB2"
POPULATION_COLORS = [PLOT_COLOR, REFERENCE_COLOR, INTERVAL_COLOR]

FONT_PATH = Path("/Users/anastasia/Library/Fonts/LibreFranklin-Regular.otf")
TITLE_FONT_SIZE = 24
AXIS_LABEL_FONT_SIZE = 19
TICK_FONT_SIZE = 15
LEGEND_TITLE_FONT_SIZE = 16
LEGEND_FONT_SIZE = 15

if FONT_PATH.exists():
    font_manager.fontManager.addfont(FONT_PATH)
    FONT_NAME = font_manager.FontProperties(fname=FONT_PATH).get_name()
    plt.rcParams["font.family"] = FONT_NAME
    plt.rcParams["mathtext.default"] = "regular"


def parse_evec(evec_path: str | Path) -> tuple[list[float], pd.DataFrame]:
    """Parse a smartpca .evec file into eigenvalues and a table of coordinates."""

    evec_path = Path(evec_path)
    with evec_path.open() as handle:
        eigenvalue_line = handle.readline().strip().split()[1:]
    eigenvalues = [float(value) for value in eigenvalue_line]

    frame = pd.read_csv(evec_path, sep=r"\s+", skiprows=1, header=None)
    column_count = frame.shape[1]
    pc_columns = [f"PC{i}" for i in range(1, column_count - 1)]
    frame.columns = ["sample_id", *pc_columns, "population"]
    return eigenvalues, frame


def variance_percentages(eigenvalues: list[float]) -> list[float]:
    """Convert eigenvalues to explained-variance percentages."""

    total = sum(eigenvalues)
    if total == 0:
        return [0.0 for _ in eigenvalues]
    return [value / total * 100.0 for value in eigenvalues]


def discover_evec_files(input_root: str | Path) -> list[Path]:
    """Find all smartpca .evec files under one scenario input tree."""

    root = Path(input_root)
    if not root.exists():
        raise ValueError(f"Could not find PCA input directory {root}.")

    evec_files = sorted(root.rglob("combined.evec"))
    if not evec_files:
        raise ValueError(f"No smartpca outputs found under {root}.")
    return evec_files


def plot_single_pca(
    evec_path: str | Path,
    *,
    input_root: str | Path,
    output_root: str | Path,
) -> Path:
    """Create a PC1-vs-PC2 scatter plot for one smartpca result file."""

    evec_path = Path(evec_path)
    input_root = Path(input_root)
    output_root = Path(output_root)
    if not evec_path.exists():
        raise ValueError(f"Could not find PCA result file {evec_path}.")

    try:
        relative_dir = evec_path.parent.relative_to(input_root)
    except ValueError as exc:
        raise ValueError(f"{evec_path} is not under {input_root}.") from exc

    output_dir = output_root / relative_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_label = relative_dir.as_posix() if str(relative_dir) else evec_path.parent.name

    eigenvalues, frame = parse_evec(evec_path)
    explained = variance_percentages(eigenvalues)

    fig, ax = plt.subplots(figsize=(8, 6))
    color_by_population = {
        population: color
        for population, color in zip(sorted(frame["population"].unique()), cycle(POPULATION_COLORS))
    }
    for population, subset in frame.groupby("population"):
        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            s=20,
            alpha=0.8,
            color=color_by_population[population],
            label=population,
        )

    x_label = "PC1"
    y_label = "PC2"
    if len(explained) >= 2:
        x_label = f"PC1 ({explained[0]:.2f}% var.)"
        y_label = f"PC2 ({explained[1]:.2f}% var.)"

    ax.set_title(plot_label, fontsize=TITLE_FONT_SIZE, pad=14)
    ax.set_xlabel(x_label, fontsize=AXIS_LABEL_FONT_SIZE, labelpad=10)
    ax.set_ylabel(y_label, fontsize=AXIS_LABEL_FONT_SIZE, labelpad=10)
    ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE)
    ax.legend(
        title="Population",
        title_fontsize=LEGEND_TITLE_FONT_SIZE,
        fontsize=LEGEND_FONT_SIZE,
    )
    ax.grid(alpha=0.2)
    fig.tight_layout()

    output_path = output_dir / "pca_pc1_pc2.pdf"
    output_path_png = output_dir / "pca_pc1_pc2.png"
    fig.savefig(output_path)
    fig.savefig(output_path_png)
    plt.close(fig)
    return output_path


def plot_pca_tree(
    scenario: str,
    *,
    pca_root: str | Path = DEFAULT_PCA_ROOT,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> list[Path]:
    """Plot every smartpca output file found under one scenario tree."""

    scenario_root = Path(pca_root) / scenario
    output_scenario_root = Path(output_root) / scenario
    evec_files = discover_evec_files(scenario_root)
    outputs: list[Path] = []
    started = time.perf_counter()
    LOGGER.info("Plotting %d PCA result(s)", len(evec_files))
    for index, evec_path in enumerate(evec_files, start=1):
        LOGGER.info("Plot %d/%d: %s", index, len(evec_files), evec_path.parent)
        outputs.append(
            plot_single_pca(
                evec_path,
                input_root=scenario_root,
                output_root=output_scenario_root,
            )
        )
    LOGGER.info("Plotting complete in %.1fs", time.perf_counter() - started)
    return outputs


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI so the plotting stage mirrors the previous scripts."""

    parser = argparse.ArgumentParser(description="Visualise a smartpca result.")
    parser.add_argument(
        "--scenario",
        required=True,
        help="Scenario name shared with stdpopsim preprocessing",
    )
    parser.add_argument("--pca-root", default=str(DEFAULT_PCA_ROOT), help="Root directory containing smartpca outputs")
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Directory where the PCA plot should be written",
    )
    add_logging_arguments(parser)

    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    configure_stage_logging(
        "05_visualise_pca",
        args.scenario,
        args.output_root,
        log_file=args.log_file,
        no_color=args.no_color,
    )
    output_paths = plot_pca_tree(
        args.scenario,
        pca_root=args.pca_root,
        output_root=args.output_root,
    )
    for output_path in output_paths:
        print(output_path)


if __name__ == "__main__":
    main()
