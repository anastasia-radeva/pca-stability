from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
from itertools import cycle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

try:
    from .common import (
        DEFAULT_PGF_TEX_SYSTEM,
        LOGGER,
        add_logging_arguments,
        add_pgf_arguments,
        configure_stage_logging,
        save_pgf_figure,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline.common import (
        DEFAULT_PGF_TEX_SYSTEM,
        LOGGER,
        add_logging_arguments,
        add_pgf_arguments,
        configure_stage_logging,
        save_pgf_figure,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PCA_ROOT = PROJECT_ROOT / "data" / "05_pca"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "05_visualise_pca"
DEFAULT_SCENARIO_CONFIG = PROJECT_ROOT / "conf" / "parameters" / "stdpopsim.yml"

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PLOT_COLOR = "#74A12E"
REFERENCE_COLOR = "#5f64be"
INTERVAL_COLOR = "#E9AEB2"
POPULATION_COLORS = [PLOT_COLOR, REFERENCE_COLOR, INTERVAL_COLOR]
PROJECTION_PC_COUNT = 2
PLOT_PC_COUNT = 10
PERTURBATION_PATTERN = re.compile(r"^(random|nonrandom)_(.+)_(\d+(?:\.\d+)?)$")
REMOVAL_PATTERN = re.compile(r"^remove_population_(.+)$")
ASSIGNMENT_TITLES = {
    "mahalanobis": "Mahalanobis assignment (PC1-PC2)",
    "euclidean": "Euclidean assignment (PC1-PC2)",
    "weighted_euclidean": "Weighted Euclidean assignment (PC1-PC2)",
}
ASSIGNMENT_SUFFIXES = {
    "mahalanobis": "_mahalanobis",
    "euclidean": "_euclidean",
    "weighted_euclidean": "_weighted_euclidean",
}

TITLE_FONT_SIZE = 18
AXIS_LABEL_FONT_SIZE = 15
TICK_FONT_SIZE = 12
LEGEND_TITLE_FONT_SIZE = 12
LEGEND_FONT_SIZE = 11
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Palatino", "Palatino Linotype", "Book Antiqua", "DejaVu Serif"],
        "mathtext.default": "regular",
    }
)


def parse_evec(evec_path: str | Path) -> tuple[list[float], pd.DataFrame]:
    """Parse a smartpca .evec file into eigenvalues and a table of coordinates."""

    evec_path = Path(evec_path)
    with evec_path.open() as handle:
        eigenvalue_line = handle.readline().strip().split()[1:]
    eigenvalues = [float(value) for value in eigenvalue_line]

    frame = pd.read_csv(evec_path, sep=r"\s+", skiprows=1, header=None, keep_default_na=False)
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


def load_population_colors(
    scenario: str,
    config_path: str | Path = DEFAULT_SCENARIO_CONFIG,
) -> dict[str, str]:
    """Read population colors from the scenario configuration."""

    with Path(config_path).open() as handle:
        config = yaml.safe_load(handle)
    scenario_config = config.get(scenario, {}) if isinstance(config, dict) else {}
    colors = scenario_config.get("population_colors", {}) if isinstance(scenario_config, dict) else {}
    if not isinstance(colors, dict) or not all(
        isinstance(population, str) and isinstance(color, str)
        for population, color in colors.items()
    ):
        raise ValueError(f"Invalid population_colors mapping for scenario '{scenario}'.")
    invalid_colors = [
        population
        for population, color in colors.items()
        if not matplotlib.colors.is_color_like(color)
    ]
    if invalid_colors:
        raise ValueError(
            f"Invalid colors for populations in scenario '{scenario}': "
            f"{', '.join(invalid_colors)}."
        )
    return colors


def describe_perturbation(relative_dir: Path) -> str:
    """Human-readable perturbation, population and resample for a plot subtitle."""

    perturbation = relative_dir.parts[0]
    resample = relative_dir.parts[2] if len(relative_dir.parts) > 2 else None
    removal = REMOVAL_PATTERN.fullmatch(perturbation)
    perturbed = PERTURBATION_PATTERN.fullmatch(perturbation)
    if perturbation == "unperturbed":
        description = "Unperturbed"
    elif perturbed:
        kind, population, fraction = perturbed.groups()
        description = f"{kind.capitalize()} removal of {population}, fraction {fraction} removed"
    elif removal:
        description = f"Population {removal.group(1)} removed"
    else:
        description = perturbation
    return f"{description} ({resample})" if resample else description


def compute_assignments(
    reference: pd.DataFrame,
    projected: pd.DataFrame,
    pc_columns: list[str],
    eigenvalues: list[float],
) -> dict[str, dict[str, str]]:
    """Nearest reference population per projected sample, for each assignment method.

    Mahalanobis uses each population's covariance. Euclidean uses plain centroid
    distances; weighted Euclidean weights each PC by its share of the eigenvalue
    sum (as in 06_metrics.py). A method is omitted when a covariance is singular.
    """

    dimension = len(pc_columns)
    leading = np.asarray(eigenvalues[:dimension], dtype=float)
    weighted = np.diag(leading / leading.sum())
    centroids: dict[str, np.ndarray] = {}
    covariances: dict[str, np.ndarray] = {}
    for population, subset in reference.groupby("population"):
        values = subset[pc_columns].to_numpy(dtype=float)
        if len(values) >= 2:
            centered = values - values.mean(axis=0)
            centroids[str(population)] = values.mean(axis=0)
            covariances[str(population)] = centered.T @ centered / len(values)

    matrices: dict[str, dict[str, np.ndarray]] = {
        "euclidean": {population: np.eye(dimension) for population in centroids},
        "weighted_euclidean": {population: weighted for population in centroids},
    }
    try:
        matrices["mahalanobis"] = {
            population: np.linalg.inv(covariance) for population, covariance in covariances.items()
        }
    except np.linalg.LinAlgError:
        LOGGER.warning(
            "Skipping Mahalanobis assignment plot: a PC1-PC2 covariance matrix is singular."
        )

    samples = {
        str(row["sample_id"]): row[pc_columns].to_numpy(dtype=float)
        for _, row in projected.iterrows()
    }
    assignments: dict[str, dict[str, str]] = {}
    for method, matrix_by_population in matrices.items():
        if not matrix_by_population or not samples:
            continue
        nearest: dict[str, str] = {}
        for sample_id, sample_vector in samples.items():
            distances = {}
            for population, matrix in matrix_by_population.items():
                delta = sample_vector - centroids[population]
                distances[population] = float(np.sqrt(max(0.0, delta @ matrix @ delta)))
            nearest[sample_id] = min(distances, key=distances.get)
        assignments[method] = nearest
    return assignments


def plot_single_pca(
    evec_path: str | Path,
    *,
    input_root: str | Path,
    output_root: str | Path,
    population_colors: dict[str, str] | None = None,
    tex_system: str = DEFAULT_PGF_TEX_SYSTEM,
    assignment_plots: bool = False,
) -> list[Path]:
    """Plot PC1 against each available PC up to PC10 for one PCA result."""

    evec_path = Path(evec_path).resolve()
    input_root = Path(input_root).resolve()
    output_root = Path(output_root)
    if not evec_path.exists():
        raise ValueError(f"Could not find PCA result file {evec_path}.")

    try:
        relative_dir = evec_path.parent.relative_to(input_root)
    except ValueError as exc:
        raise ValueError(f"{evec_path} is not under {input_root}.") from exc

    output_dir = output_root / relative_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    eigenvalues, frame = parse_evec(evec_path)
    explained = variance_percentages(eigenvalues)

    holdout_mask = frame["population"].astype(str).str.endswith("_holdout")
    reference = frame.loc[~holdout_mask]
    projected = frame.loc[holdout_mask].copy()
    projected["source_population"] = projected["population"].str.removesuffix("_holdout")
    populations = sorted(set(reference["population"]) | set(projected["source_population"]))
    configured_colors = population_colors or {}
    fallback_colors = cycle(POPULATION_COLORS)
    color_by_population = {}
    for population in populations:
        color_by_population[population] = configured_colors.get(population) or next(
            fallback_colors
        )
    all_pc_columns = [
        column
        for column in frame.columns
        if column.startswith("PC") and column[2:].isdigit()
    ]
    if len(all_pc_columns) < PROJECTION_PC_COUNT:
        raise ValueError(f"{evec_path} does not contain PC1 and PC2 required for plotting.")
    if len(all_pc_columns) < PLOT_PC_COUNT:
        LOGGER.warning(
            "%s contains only %d PCs; plotting the available PC1 pairs.",
            evec_path, len(all_pc_columns),
        )
    plot_pc_columns = all_pc_columns[:PLOT_PC_COUNT]
    assignment_pc_columns = all_pc_columns[:PROJECTION_PC_COUNT]

    assignments: dict[str, dict[str, str]] = {}
    if assignment_plots and not projected.empty:
        assignments = compute_assignments(
            reference, projected, assignment_pc_columns, eigenvalues
        )
    perturbation_label = describe_perturbation(relative_dir)

    outputs: list[Path] = []
    plot_variants = [
        ("PC1", y_pc, method, nearest_map)
        for y_pc in plot_pc_columns[1:]
        for method, nearest_map in [(None, {}), *assignments.items()]
    ]

    for x_pc, y_pc, method, nearest_map in plot_variants:
        fig, ax = plt.subplots(figsize=(10, 7.5))
        for population, subset in reference.groupby("population"):
            ax.scatter(
                subset[x_pc],
                subset[y_pc],
                s=24,
                alpha=0.75,
                color=color_by_population[population],
            )
        if method is None:
            for source, subset in projected.groupby("source_population"):
                ax.scatter(
                    subset[x_pc],
                    subset[y_pc],
                    s=42,
                    marker="^",
                    facecolors="none",
                    edgecolors=color_by_population[source],
                    linewidths=1.1,
                    zorder=3,
                )
        else:
            projected_view = projected.assign(
                nearest_population=projected["sample_id"].map(nearest_map)
            )
            for (source, nearest), subset in projected_view.groupby(
                ["source_population", "nearest_population"], dropna=False
            ):
                if source != nearest:
                    ax.scatter(
                        subset[x_pc], subset[y_pc], s=58, alpha=0.95,
                        marker="x", color="#D62728", linewidths=1.5, zorder=3,
                    )
                    continue
                ax.scatter(
                    subset[x_pc], subset[y_pc], s=42, alpha=0.95,
                    marker="o", facecolors="none", edgecolors=color_by_population[source],
                    linewidths=1.5, zorder=3,
                )

        x_index = int(x_pc[2:]) - 1
        y_index = int(y_pc[2:]) - 1
        x_label = (
            f"{x_pc} ({explained[x_index]:.2f}% of reported variance)"
            if x_index < len(explained)
            else x_pc
        )
        y_label = (
            f"{y_pc} ({explained[y_index]:.2f}% of reported variance)"
            if y_index < len(explained)
            else y_pc
        )
        title = (
            ASSIGNMENT_TITLES[method]
            if method is not None
            else f"{x_pc} vs. {y_pc}"
        )
        ax.set_title(title, fontsize=TITLE_FONT_SIZE, pad=22)
        ax.text(
            0.5,
            1.01,
            perturbation_label,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=LEGEND_FONT_SIZE,
        )
        ax.set_xlabel(x_label, fontsize=AXIS_LABEL_FONT_SIZE, labelpad=8)
        ax.set_ylabel(y_label, fontsize=AXIS_LABEL_FONT_SIZE, labelpad=8)
        ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE)
        if method is None:
            handles = [
                Line2D([], [], marker="o", color="gray", linestyle="None", label="Reference (fitted)"),
                Line2D(
                    [], [], marker="^", color="gray", markerfacecolor="none",
                    linestyle="None", label="Holdout (projected)",
                ),
            ]
        else:
            handles = [
                Line2D([], [], marker="o", color="gray", linestyle="None", label="Reference (fitted)"),
                Line2D([], [], marker="o", color="gray", markerfacecolor="none",
                       linestyle="None", label="Correct assignment"),
                Line2D([], [], marker="x", color="#D62728", linestyle="None", label="Other assignment"),
            ]
        ax.legend(handles=handles, fontsize=LEGEND_FONT_SIZE, loc="lower left")
        fig.tight_layout()
        fig.legend(
            handles=[
                Line2D([], [], marker="o", color=color_by_population[population],
                       linestyle="None", label=population)
                for population in populations
            ],
            title="Population",
            title_fontsize=LEGEND_TITLE_FONT_SIZE,
            fontsize=LEGEND_FONT_SIZE,
            loc="upper left",
            bbox_to_anchor=(1.0, 0.97),
            ncol=max(1, math.ceil(len(populations) / 20)),
            frameon=False,
        )

        suffix = ASSIGNMENT_SUFFIXES.get(method, "")
        output_path = output_dir / f"pca_{x_pc.lower()}_{y_pc.lower()}{suffix}.pdf"
        fig.savefig(output_path, bbox_inches="tight", pad_inches=0.2)
        fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.2)
        save_pgf_figure(
            fig,
            output_path.with_suffix(".pgf"),
            tex_system=tex_system,
            reference_font_size=10,
        )
        plt.close(fig)
        outputs.append(output_path)
        outputs.append(output_path.with_suffix(".svg"))
        outputs.append(output_path.with_suffix(".pgf"))
    return outputs


def plot_pca_tree(
    scenario: str,
    *,
    pca_root: str | Path = DEFAULT_PCA_ROOT,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    evec_path: str | Path | None = None,
    timestamp: str | None = None,
    resample_name: str | None = None,
    config_path: str | Path = DEFAULT_SCENARIO_CONFIG,
    tex_system: str = DEFAULT_PGF_TEX_SYSTEM,
    assignment_plots: bool = False,
) -> list[Path]:
    """Plot selected smartpca outputs for one scenario."""

    scenario_root = Path(pca_root) / scenario
    output_scenario_root = Path(output_root) / scenario
    population_colors = load_population_colors(scenario, config_path)
    evec_files = (
        [Path(evec_path)]
        if evec_path is not None
        else discover_evec_files(scenario_root)
    )
    if resample_name and not timestamp:
        raise ValueError("--resample-name requires --timestamp.")
    if timestamp:
        selected_files = []
        unperturbed_dir = scenario_root / "unperturbed" / timestamp
        original_path = unperturbed_dir / "combined.evec"
        if resample_name:
            resample_original = unperturbed_dir / resample_name / "combined.evec"
            if resample_original.is_file():
                original_path = resample_original
        found_resample = False
        for path in evec_files:
            relative_parts = path.relative_to(scenario_root).parts
            if len(relative_parts) < 3 or relative_parts[1] != timestamp:
                continue
            if resample_name is None:
                selected_files.append(path)
                continue
            is_selected_resample = resample_name in relative_parts[2:-1]
            if path == original_path:
                selected_files.append(path)
            if is_selected_resample:
                selected_files.append(path)
                found_resample = True
        if resample_name and not original_path.is_file():
            raise FileNotFoundError(
                f"Original unperturbed PCA result is missing: {original_path}"
            )
        if resample_name and not found_resample:
            raise FileNotFoundError(
                f"No {resample_name} PCA results found under {scenario_root} for {timestamp}."
            )
        evec_files = selected_files
    nonempty_files = []
    for path in evec_files:
        if path.stat().st_size == 0:
            LOGGER.warning("Skipping empty PCA result: %s", path)
            continue
        nonempty_files.append(path)
    evec_files = nonempty_files
    if not evec_files:
        raise ValueError(
            f"No usable PCA outputs match the requested selection under {scenario_root}."
        )

    outputs: list[Path] = []
    started = time.perf_counter()
    LOGGER.info("Plotting %d PCA result(s)", len(evec_files))
    for index, evec_path in enumerate(evec_files, start=1):
        LOGGER.info("Plot %d/%d: %s", index, len(evec_files), evec_path.parent)
        outputs.extend(
            plot_single_pca(
                evec_path,
                input_root=scenario_root,
                output_root=output_scenario_root,
                population_colors=population_colors,
                tex_system=tex_system,
                assignment_plots=assignment_plots,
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
    parser.add_argument(
        "--pca-root",
        default=str(DEFAULT_PCA_ROOT),
        help="Root directory containing smartpca outputs",
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Directory where the PCA plot should be written",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_SCENARIO_CONFIG),
        help="Scenario configuration containing population colors.",
    )
    add_pgf_arguments(parser)
    parser.add_argument(
        "--evec",
        help="Plot only this .evec file instead of every PCA result under the scenario.",
    )
    parser.add_argument(
        "--timestamp",
        help="Only plot PCA results from this pipeline timestamp.",
    )
    parser.add_argument(
        "--resample-name",
        help=(
            "Only plot this resample from every perturbation, plus the original "
            "unperturbed PCA. Requires --timestamp."
        ),
    )
    parser.add_argument(
        "--assignment-plots",
        action="store_true",
        help="Also generate assignment-marked plots for each distance method.",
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
        evec_path=args.evec,
        timestamp=args.timestamp,
        resample_name=args.resample_name,
        config_path=args.config,
        tex_system=args.tex_system,
        assignment_plots=args.assignment_plots,
    )
    for output_path in output_paths:
        print(output_path)


if __name__ == "__main__":
    main()
