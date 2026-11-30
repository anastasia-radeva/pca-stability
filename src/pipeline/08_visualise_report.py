from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

try:
    from . import report as report_stage
    from . import metrics as metrics_stage
    from .common import (
        DEFAULT_PGF_TEX_SYSTEM,
        LOGGER,
        add_logging_arguments,
        add_pgf_arguments,
        configure_stage_logging,
        parse_evec,
        save_pgf_figure,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline import report as report_stage
    from pipeline import metrics as metrics_stage
    from pipeline.common import (
        DEFAULT_PGF_TEX_SYSTEM,
        LOGGER,
        add_logging_arguments,
        add_pgf_arguments,
        configure_stage_logging,
        parse_evec,
        save_pgf_figure,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_ROOT = PROJECT_ROOT / "data" / "07_report"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "08_visualise_report"
DEFAULT_PCA_ROOT = PROJECT_ROOT / "data" / "05_pca"
DEFAULT_SCENARIO_CONFIG = PROJECT_ROOT / "conf" / "parameters" / "stdpopsim.yml"
DEFAULT_SCENARIO = "OutOfAfrica_3G09_chr22"
PERTURBATION_PATTERN = re.compile(r"^(random|nonrandom)_(.+)_(\d+(?:\.\d+)?)$")
REMOVAL_PATTERN = re.compile(r"^remove_population_(.+)$")
PERTURBATION_KINDS = ("nonrandom", "random")
PLOT_FONT_SIZE = 16
PLOT_FONT_SCALE = PLOT_FONT_SIZE / 12
METRIC_PLOTS = {
    "PCs to explain variance threshold": ("PCs for 80% variance", "pcs-to-80pct-variance"),
    "Smallest principal angle": ("Smallest PC-space angle (radians)", "angle-smallest"),
    "Average principal angle": ("Average PC-space angle (radians)", "angle-average"),
    "Largest principal angle": ("Largest PC-space angle (radians)", "angle-largest"),
    "Distance of projection to pop centroids": (
        "Mean centroid separation in PC space",
        "centroid-distance",
    ),
    "Pairwise population difference scores": (
        "{feature} population difference score",
        "population-difference",
    ),
    "Pairwise population centroid Euclidean distance": (
        "{feature} centroid distance (Euclidean)",
        "centroid-pair-euclidean",
    ),
    "Pairwise population centroid weighted Euclidean distance": (
        "{feature} centroid distance (weighted Euclidean)",
        "centroid-pair-weighted-euclidean",
    ),
    "Pairwise population centroid Euclidean distance (PC1-PC2)": (
        "{feature} centroid distance (Euclidean; PC1-PC2)",
        "centroid-pair-euclidean-pc1-pc2",
    ),
    "Pairwise population centroid weighted Euclidean distance (PC1-PC2)": (
        "{feature} centroid distance (weighted Euclidean; PC1-PC2)",
        "centroid-pair-weighted-euclidean-pc1-pc2",
    ),
    "Projected-sample Mahalanobis distance (PC1-PC2)": (
        "{feature} projections:\n Mahalanobis distance to {feature} centroid",
        "projected-mahalanobis",
    ),
    "Projection source-population accuracy (PC1-PC2)": (
        "{feature} projections:\n Source-population assignment accuracy",
        "assignment-accuracy",
    ),
    "Projection Mahalanobis distance margin (PC1-PC2)": (
        "{feature} projections:\n Distance to {feature} centroid $-$ Distance to assigned centroid",
        "mahalanobis-margin",
    ),
    "Projected-sample Euclidean distance (PC1-PC2)": (
        "{feature} projections:\n Euclidean distance to {feature} centroid",
        "projected-euclidean",
    ),
    "Projection Euclidean source-population accuracy (PC1-PC2)": (
        "{feature} projections:\n Source-population assignment accuracy\n (Euclidean)",
        "assignment-accuracy-euclidean",
    ),
    "Projection Euclidean distance margin (PC1-PC2)": (
        "{feature} projections:\n Distance to {feature} centroid $-$ Distance to assigned centroid\n (Euclidean)",
        "euclidean-margin",
    ),
    "Projected-sample Weighted Euclidean distance (PC1-PC2)": (
        "{feature} projections:\n Weighted Euclidean distance to {feature} centroid",
        "projected-weighted-euclidean",
    ),
    "Projection Weighted Euclidean source-population accuracy (PC1-PC2)": (
        "{feature} projections:\n Source-population assignment accuracy\n (Weighted Euclidean)",
        "assignment-accuracy-weighted-euclidean",
    ),
    "Projection Weighted Euclidean distance margin (PC1-PC2)": (
        "{feature} projections:\n Distance to {feature} centroid $-$ Distance to assigned centroid\n (Weighted Euclidean)",
        "weighted-euclidean-margin",
    ),
    "Cumulative explained variance by first 10 PCs": (
        "Variance explained by first 10 PCs",
        "cumulative-variance-pc1-10",
    ),
}
CENTROID_PAIR_METRICS = (
    "Pairwise population centroid Euclidean distance",
    "Pairwise population centroid weighted Euclidean distance",
    "Pairwise population centroid Euclidean distance (PC1-PC2)",
    "Pairwise population centroid weighted Euclidean distance (PC1-PC2)",
)
ACCURACY_METRICS = (
    "Projection source-population accuracy (PC1-PC2)",
    "Projection Euclidean source-population accuracy (PC1-PC2)",
    "Projection Weighted Euclidean source-population accuracy (PC1-PC2)",
)
ACCURACY_Y_LIMITS = (-0.05, 1.6)
WEIGHTED_ACCURACY = ACCURACY_METRICS[2]
ANGLE_METRICS = (
    "Largest principal angle",
    "Average principal angle",
    "Smallest principal angle",
)
PCS_THRESHOLD_METRIC = "PCs to explain variance threshold"
ANGLE_PLAIN_Y_TICK_STEP = 0.5
# Taller rows keep the mean and variance lines of each accuracy/PCs-80% cell apart.
EFFECT_TABLE_ROW_HEIGHT = 0.7
# Table row order: modern, Papuan and Ghost first, then Neanderthal, then Denisovan.
PAPUAN_ROW_ORDER = (
    "YRI", "CEU", "CHB", "Papuan", "Ghost", "NeaA", "Nea1", "DenA", "Den1", "Den2",
)
ANCIENT_EUROPE_ROW_ORDER = (
    "OOA", "WA", "NE", "ANA", "CHG", "WHG", "EHG", "NEO", "YAM", "Bronze",
)
TABLE_ROW_ORDER = PAPUAN_ROW_ORDER + ANCIENT_EUROPE_ROW_ORDER
DEFAULT_TABLE_CHOICES = ("angle-largest", "angle-average", "angle-smallest", "accuracy", "pcs-to-80pct-variance")
TABLE_CHOICES = (*DEFAULT_TABLE_CHOICES, "assignments")
INCREASE_COLOR = "#e8c5c0"
DECREASE_COLOR = "#c4d6df"
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Palatino", "Palatino Linotype", "Book Antiqua", "DejaVu Serif"],
        "font.size": PLOT_FONT_SIZE,
        "axes.labelsize": 14 * PLOT_FONT_SCALE,
        "axes.titlesize": 16 * PLOT_FONT_SCALE,
        "xtick.labelsize": 12 * PLOT_FONT_SCALE,
        "ytick.labelsize": 12 * PLOT_FONT_SCALE,
        "legend.fontsize": 11 * PLOT_FONT_SCALE,
        "legend.title_fontsize": 11 * PLOT_FONT_SCALE,
    }
)
SUMMARY_COLUMNS = (
    "scenario",
    "baseline",
    "metric",
    "feature",
    "kind",
    "n_resamples",
    "mean",
    "sd",
    "median",
    "q025",
    "q975",
    "paired_n",
    "mean_difference_vs_baseline",
    "wilcoxon_statistic",
    "p_value",
)
TEST_COLUMNS = ("metric", "p_value", "feature")


@dataclass(frozen=True)
class ReportInput:
    label: str
    perturbation: str
    population: str
    fraction: float
    summary_path: Path
    test_path: Path


class NoAssignmentsAvailable(ValueError):
    """A pathway has no usable projected-sample assignment records."""


def discover_report_paths(
    scenario_root: str | Path,
    timestamp: str,
) -> tuple[list[str], list[ReportInput]]:
    """Find reports for each perturbation at the requested timestamp."""

    scenario_root = Path(scenario_root)
    if not scenario_root.is_dir():
        raise FileNotFoundError(f"Stage 07 report directory does not exist: {scenario_root}")

    populations: set[str] = set()
    reports: list[ReportInput] = []
    for label_dir in sorted(path for path in scenario_root.iterdir() if path.is_dir()):
        match = PERTURBATION_PATTERN.fullmatch(label_dir.name)
        removal_match = REMOVAL_PATTERN.fullmatch(label_dir.name)
        if match:
            kind, population, fraction_text = match.groups()
            fraction = float(fraction_text)
            if not 0 < fraction < 1:
                LOGGER.warning("Ignoring perturbation fraction outside (0, 1): %s", label_dir.name)
                continue
        elif removal_match:
            population = removal_match.group(1)
            kind = "remove_population"
            fraction = 1.0
        else:
            continue

        metric_summary_path = label_dir / timestamp / "metric_summary.tsv"
        if not metric_summary_path.is_file():
            continue
        populations.add(population)
        reports.append(
            ReportInput(
                label=label_dir.name,
                perturbation=kind,
                population=population,
                fraction=fraction,
                summary_path=metric_summary_path,
                test_path=label_dir / timestamp / "baseline_comparison.tsv",
            )
        )

    if not reports:
        raise FileNotFoundError(
            f"No stage 07 metric_summary.tsv files found for timestamp {timestamp!r} under {scenario_root}"
        )
    return sorted(populations), reports


def load_report_summaries(
    reports: list[ReportInput],
    *,
    metrics_root: str | Path = report_stage.DEFAULT_METRICS_ROOT,
) -> pd.DataFrame:
    """Read metric summaries and attach their test results."""

    frames: list[pd.DataFrame] = []
    baselines: dict[tuple[str, str], report_stage.ScenarioMetrics] = {}
    for report in reports:
        frame = pd.read_csv(report.summary_path, sep="\t")
        missing = set(SUMMARY_COLUMNS).difference(frame.columns)
        if missing:
            raise ValueError(
                f"Stage 07 table {report.summary_path} is missing columns: {sorted(missing)}"
            )
        frame = frame.copy()
        if "rank_biserial" not in frame:
            frame["rank_biserial"] = np.nan
        frame["feature"] = frame["feature"].fillna("all").astype(str)
        frame["_copy_index"] = frame.groupby(["metric", "feature"], sort=False).cumcount()
        if "condition" in frame:
            if not frame["condition"].isin(["baseline", "perturbed"]).all():
                raise ValueError(f"Invalid condition labels in stage-07 table {report.summary_path}.")
            frame["_condition"] = frame["condition"]
        else:
            first_metric = report_stage.METRIC_SPECS[0]["label"]
            is_first = frame["metric"].eq(first_metric)
            starts = np.flatnonzero((is_first & ~is_first.shift(fill_value=False)).to_numpy())
            if len(starts) == 2 and starts[0] == 0:
                frame["_condition"] = np.where(np.arange(len(frame)) < starts[1], "baseline", "perturbed")
            elif len(starts) <= 1 and (frame.groupby(["metric", "feature"])["metric"].transform("size") == 2).all():
                frame["_condition"] = np.where(frame["_copy_index"] == 0, "baseline", "perturbed")
            else:
                raise ValueError(
                    f"Cannot distinguish baseline and perturbed rows in {report.summary_path}; "
                    "regenerate the stage-07 report with condition labels."
                )
        frame["label"] = report.label
        frame["perturbation"] = report.perturbation
        frame["population"] = report.population
        frame["fraction"] = report.fraction
        numeric_columns = (
            "mean", "q025", "q975", "mean_difference_vs_baseline",
            "p_value", "rank_biserial", "n_resamples", "paired_n",
        )
        for column in numeric_columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if report.test_path.is_file():
            tests = pd.read_csv(report.test_path, sep="\t")
            missing_tests = set(TEST_COLUMNS).difference(tests.columns)
            if missing_tests:
                raise ValueError(
                    f"Stage 07 test table {report.test_path} is missing columns: "
                    f"{sorted(missing_tests)}"
                )
            tests["feature"] = tests["feature"].fillna("all").astype(str)
            tests["p_value"] = pd.to_numeric(tests["p_value"], errors="coerce")
            if "rank_biserial" not in tests:
                tests["rank_biserial"] = np.nan
            tests["rank_biserial"] = pd.to_numeric(tests["rank_biserial"], errors="coerce")
            tests = tests[["metric", "feature", "p_value", "rank_biserial"]].drop_duplicates(
                ["metric", "feature"]
            )
            frame = frame.merge(
                tests,
                on=["metric", "feature"],
                how="left",
                suffixes=("", "_test"),
            )
            frame["p_value"] = frame["p_value_test"].combine_first(frame["p_value"])
            frame["rank_biserial"] = frame["rank_biserial_test"].combine_first(frame["rank_biserial"])
            frame = frame.drop(columns=["p_value_test", "rank_biserial_test"])
        missing_effects = (
            (frame["_condition"] == "perturbed")
            & frame["kind"].isin(["scalar", "grouped_scalar"])
            & frame["p_value"].notna()
            & frame["rank_biserial"].isna()
        )
        if missing_effects.any():
            timestamp = report.summary_path.parent.name
            baseline_name = str(frame.loc[missing_effects, "baseline"].iloc[0])
            scenario_name = str(frame.loc[missing_effects, "scenario"].iloc[0])
            baseline_path = report_stage.resolve_aggregate_path(
                baseline_name, metrics_root=metrics_root, timestamp=timestamp,
            )
            scenario_path = report_stage.resolve_aggregate_path(
                scenario_name, metrics_root=metrics_root,
                perturbation=report.label, timestamp=timestamp,
            )
            if baseline_path.is_file() and scenario_path.is_file():
                key = (baseline_name, timestamp)
                if key not in baselines:
                    baselines[key] = report_stage.load_scenario_metrics(
                        baseline_name, metrics_root=metrics_root, timestamp=timestamp,
                    )
                scenario = report_stage.load_scenario_metrics(
                    scenario_name, metrics_root=metrics_root,
                    perturbation=report.label, timestamp=timestamp,
                )
                comparisons = report_stage.compare_to_baseline(baselines[key], [scenario])
                features = (
                    comparisons["feature"].fillna("all").astype(str)
                    if "feature" in comparisons
                    else pd.Series("all", index=comparisons.index)
                )
                for index in frame.index[missing_effects]:
                    row = frame.loc[index]
                    match = comparisons[
                        (comparisons["metric"] == row["metric"]) & (features == row["feature"])
                    ]
                    if not match.empty:
                        result = match.iloc[0]
                        if (
                            pd.notna(result["p_value"])
                            and np.isclose(result["p_value"], row["p_value"], rtol=1e-8, atol=0)
                            and (pd.isna(row["paired_n"]) or result["n_pairs"] == row["paired_n"])
                            and (
                                pd.isna(row["mean_difference_vs_baseline"])
                                or np.isclose(result["statistic"], row["mean_difference_vs_baseline"])
                            )
                            and (
                                pd.isna(row["wilcoxon_statistic"])
                                or np.isclose(result["test_statistic"], row["wilcoxon_statistic"])
                            )
                        ):
                            frame.at[index, "rank_biserial"] = result.get("rank_biserial")
            still_missing = missing_effects & frame["rank_biserial"].isna()
            if still_missing.any():
                LOGGER.warning(
                    "Could not recover rank-biserial effect sizes for %d results in %s; "
                    "matching stage-06 per-resample metrics are required.",
                    int(still_missing.sum()), report.summary_path,
                )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def build_plot_frame(frame: pd.DataFrame, populations: list[str]) -> pd.DataFrame:
    """Add baseline values at x=0 and removal results at x=1 to each pathway."""

    rows: list[pd.DataFrame] = []
    baseline = frame[frame["_condition"] == "baseline"].drop_duplicates(
        ["metric", "feature"], keep="first"
    )
    for population in populations:
        population_reports = frame[frame["population"] == population]
        for perturbation in PERTURBATION_KINDS:
            treatments = population_reports[
                (population_reports["perturbation"] == perturbation)
                & (population_reports["_condition"] == "perturbed")
            ].copy()
            removals = population_reports[
                (population_reports["perturbation"] == "remove_population")
                & (population_reports["_condition"] == "perturbed")
            ].copy()
            removals["perturbation"] = perturbation
            treatments = pd.concat([treatments, removals], ignore_index=True)
            if treatments.empty:
                continue
            baseline_rows = baseline.copy()
            baseline_rows["population"] = population
            baseline_rows["perturbation"] = perturbation
            baseline_rows["fraction"] = 0.0
            baseline_rows["label"] = "unperturbed"
            baseline_rows["_condition"] = "baseline"
            rows.extend([baseline_rows, treatments])
    if not rows:
        return frame.iloc[0:0].copy()
    combined = pd.concat(rows, ignore_index=True)
    combined = combined[combined["population"].isin(populations)]
    return _add_top_pc_cumulative_variance(combined)


def _format_variance(value: float) -> str:
    """Format a variance to 4 decimals, keeping exact zero as ``0``."""
    return "0" if value == 0 else f"{value:.4f}"


def _add_top_pc_cumulative_variance(frame: pd.DataFrame, pc_count: int = 10) -> pd.DataFrame:
    explained = frame[frame["metric"] == "Explained variance ratios"].copy()
    if explained.empty:
        return frame
    explained["pc_number"] = pd.to_numeric(explained["feature"], errors="coerce")
    explained = explained[explained["pc_number"].between(1, pc_count)]
    grouping = [
        "population",
        "perturbation",
        "fraction",
        "label",
        "_condition",
        "scenario",
        "baseline",
    ]
    rows: list[dict[str, object]] = []
    for keys, group in explained.groupby(grouping, dropna=False, sort=False):
        values = dict(zip(grouping, keys, strict=True))
        rows.append(
            {
                **values,
                "metric": f"Cumulative explained variance by first {pc_count} PCs",
                "feature": "all",
                "kind": "derived",
                "mean": float(group["mean"].sum()),
                "q025": np.nan,
                "q975": np.nan,
                "p_value": np.nan,
                "n_resamples": int(group["n_resamples"].min()),
                "mean_difference_vs_baseline": np.nan,
            }
        )
    return pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _metric_label(metric: str, feature: str) -> str:
    label = METRIC_PLOTS.get(metric, (metric, ""))[0]
    if metric == "Pairwise population difference scores":
        population_pair = "$-$".join(feature.split(" | "))
        return f"{population_pair} population difference score"
    return label.format(feature=feature)


def _metric_filename(metric: str, feature: str) -> str:
    short_name = METRIC_PLOTS.get(metric, (metric, _safe_name(metric)))[1]
    return f"{short_name}_{_safe_name(feature)}.png"


def _metric_scope(frame: pd.DataFrame) -> dict[str, str]:
    scope: dict[str, str] = {}
    for metric, subset in frame.groupby("metric", sort=False):
        if metric == "Explained variance ratios":
            continue
        scope[str(metric)] = "feature" if (subset["feature"] != "all").any() else "global"
    return scope


SHARED_SCALE_GROUPS = (
    CENTROID_PAIR_METRICS,
    ("Pairwise population difference scores",),
    (
        "Projected-sample Euclidean distance (PC1-PC2)",
        "Projected-sample Weighted Euclidean distance (PC1-PC2)",
    ),
    (
        "Projection Euclidean distance margin (PC1-PC2)",
        "Projection Weighted Euclidean distance margin (PC1-PC2)",
    ),
    ACCURACY_METRICS,
    (
        "Smallest principal angle",
        "Average principal angle",
        "Largest principal angle",
    ),
)


def _scale_group(metric: str) -> tuple[str, ...]:
    """Metric variants that must share one y-axis range across populations."""

    for group in SHARED_SCALE_GROUPS:
        if metric in group:
            return group
    return ()


def _shared_y_limits(frame: pd.DataFrame) -> dict[tuple[str, str], tuple[float, float]]:
    """Return common metric/feature limits across every population and mode.

    Metrics listed in SHARED_SCALE_GROUPS share one range across all
    target populations and modes so they are directly comparable.
    """

    values = frame[["mean", "q025", "q975"]].replace([np.inf, -np.inf], np.nan)
    ranges = frame[["metric", "feature"]].copy()
    ranges["low"] = values.min(axis=1)
    ranges["high"] = values.max(axis=1)
    feature_ranges = ranges.groupby(["metric", "feature"], sort=False, dropna=False).agg(
        low=("low", "min"), high=("high", "max")
    )
    shared_ranges = {}
    for group in SHARED_SCALE_GROUPS:
        selected = ranges[ranges["metric"].isin(group)]
        shared_ranges[group] = (selected["low"].min(), selected["high"].max())

    limits: dict[tuple[str, str], tuple[float, float]] = {}
    for (metric, feature), row in feature_ranges.iterrows():
        if metric in ACCURACY_METRICS:
            limits[(str(metric), str(feature))] = ACCURACY_Y_LIMITS
            continue
        shared = _scale_group(str(metric))
        low, high = shared_ranges[shared] if shared else (row["low"], row["high"])
        if pd.isna(low) or pd.isna(high):
            continue
        low, high = float(low), float(high)
        span = high - low
        padding = span * 0.08 if span > 0 else max(abs(low) * 0.08, 0.08)
        limits[(str(metric), str(feature))] = (low - padding, high + 3 * padding)
    return limits


def _scenario_config(config_path: str | Path, scenario: str) -> dict:
    with Path(config_path).open() as handle:
        config = yaml.safe_load(handle)
    scenario_config = config.get(scenario) if isinstance(config, dict) else None
    if not isinstance(scenario_config, dict):
        raise ValueError(f"Scenario '{scenario}' is missing from {config_path}.")
    return scenario_config


def _configured_populations(config_path: str | Path, scenario: str, frame: pd.DataFrame) -> list[str]:
    scenario_config = _scenario_config(config_path, scenario)
    individuals = scenario_config.get("individuals")
    scopes = scenario_config.get("perturbation_scope_colors") or {}
    if isinstance(individuals, dict) and individuals:
        return sorted(str(population) for population in individuals if population not in scopes)
    colors = scenario_config.get("population_colors")
    if isinstance(colors, dict) and colors:
        return sorted(str(population) for population in colors if population not in scopes and population != "None")
    features = frame.loc[frame["metric"] == WEIGHTED_ACCURACY, "feature"]
    return sorted(str(value) for value in features.dropna().unique() if value not in scopes and value not in ("all", "None"))


def _projected_sources(frame: pd.DataFrame) -> list[str]:
    selected = frame[
        (frame["metric"] == WEIGHTED_ACCURACY)
        & (frame["n_resamples"] > 0)
        & frame["mean"].notna()
    ]
    return sorted(
        str(value) for value in selected["feature"].dropna().unique()
        if value not in ("all", "None")
    )


def _wash(color: str, strength: float = 0.3) -> str:
    """Blend a colour towards white."""

    rgb = np.array(matplotlib.colors.to_rgb(color))
    return matplotlib.colors.to_hex((1 - strength) * np.ones(3) + strength * rgb)


def _strip_caption_elements(figure) -> None:
    """Remove titles, legends and notes; the LaTeX caption supplies them for PGF output."""

    for ax in figure.axes:
        ax.set_title("")
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    for legend in list(figure.legends):
        legend.remove()
    for text in list(figure.texts):
        text.remove()
    # Recompute the layout so space reserved for the removed legend is released.
    figure.canvas.draw()


def _write_table_pages(
    values: pd.DataFrame,
    colors: pd.DataFrame,
    output_path: Path,
    *,
    title: str,
    note: str,
    paginate: bool = True,
    formats: tuple[str, ...] = ("pdf", "png"),
    row_colors: dict[str, str] | None = None,
    column_colors: dict[str, str] | None = None,
    tex_system: str = DEFAULT_PGF_TEX_SYSTEM,
    row_label_width: float | str | None = None,
    row_height: float = 0.43,
    split_lines: bool = False,
) -> None:
    """Render a table as one figure or bounded pages.

    ``row_label_width`` sets the row-name column: ``"match"`` makes it as wide as the data columns,
    a float multiplies its automatic width. ``row_height`` is the figure height in inches per row.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    values.to_csv(output_path.with_suffix(".tsv"), sep="\t", index_label="population")
    row_chunks = (
        [values.iloc[start:start + 15] for start in range(0, len(values), 15)]
        if paginate else [values]
    )
    col_chunks = (
        [list(values.columns[start:start + 8]) for start in range(0, len(values.columns), 8)]
        if paginate else [list(values.columns)]
    )
    page_count = len(row_chunks) * len(col_chunks)
    page = 0
    for rows in row_chunks:
        for columns in col_chunks:
            page += 1
            subset = rows[columns]
            figure, ax = plt.subplots(figsize=(max(6, 2.7 + 1.15 * len(columns)), 2.0 + row_height * len(rows)))
            ax.axis("off")
            ax.set_title(f"{title}" + (f"  ({page}/{page_count})" if page_count > 1 else ""), fontsize=14, pad=12)
            table = ax.table(
                cellText=subset.to_numpy(),
                rowLabels=subset.index.tolist(),
                colLabels=[str(column) for column in columns],
                cellColours=colors.loc[subset.index, columns].to_numpy(),
                bbox=[0, 0.04, 1, 0.9],
                cellLoc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            if row_label_width is not None:
                # Measure the automatic widths once, then set the row-name column explicitly.
                figure.canvas.draw()
                auto_label_width = table[(1, -1)].get_width()
                data_width = table[(1, 0)].get_width()
                target = data_width if row_label_width == "match" else auto_label_width * row_label_width
                # Matplotlib re-fits auto-sized columns on every draw; keep the explicit width.
                table._autoColumns = [col for col in table._autoColumns if col != -1]
                for row in range(1, len(subset) + 1):
                    table[(row, -1)].set_width(target)
            for (row, column), cell in table.get_celld().items():
                cell.set_edgecolor("#d8ddd2")
                cell.set_linewidth(0.5)
                if row == 0 or column == -1:
                    cell.set_facecolor("#edf1e8")
                    cell.set_text_props(weight="bold")
                if column == -1:
                    cell.set_text_props(ha="center")
                # Centre each line of multi-line cells (mean and variance).
                cell.get_text().set_multialignment("center")
            if row_colors:
                for row_index, label in enumerate(subset.index, start=1):
                    if label in row_colors:
                        table[(row_index, -1)].set_facecolor(_wash(row_colors[label]))
            if column_colors:
                for column_index, label in enumerate(columns):
                    if label in column_colors:
                        table[(0, column_index)].set_facecolor(_wash(column_colors[label]))
            if split_lines:
                # Place mean (upper line) and variance (lower line) separately so the variance
                # sits lower and slightly left of the cell centre.
                for (row, column), cell in table.get_celld().items():
                    text = cell.get_text().get_text()
                    if row == 0 or column == -1 or "\n" not in text:
                        continue
                    mean_text, variance_text = text.split("\n", 1)
                    x0, y0 = cell.get_xy()
                    width, height = cell.get_width(), cell.get_height()
                    cell.get_text().set_text("")
                    center_x = x0 + width / 2
                    center_y = y0 + height / 2
                    ax.text(center_x, center_y + 0.14 * height, mean_text, transform=ax.transAxes,
                            ha="center", va="center", fontsize=9)
                    ax.text(center_x - 0.04 * width, center_y - 0.2 * height, variance_text,
                            transform=ax.transAxes, ha="center", va="center", fontsize=9)
            figure.text(0.5, 0.02, note, ha="center", va="bottom", fontsize=8, wrap=True)
            figure.tight_layout(rect=(0.12, 0.08, 0.99, 0.97))
            suffix = f"_p{page}" if page_count > 1 else ""
            # PGF last, because it strips the caption elements from the figure.
            for extension in sorted(formats, key=lambda item: item == "pgf"):
                target = output_path.with_name(output_path.name + suffix).with_suffix(f".{extension}")
                if extension == "pgf":
                    _strip_caption_elements(figure)
                    save_pgf_figure(figure, target, tex_system=tex_system)
                else:
                    figure.savefig(target, dpi=180, bbox_inches="tight")
            plt.close(figure)


def write_principal_angle_rankings(
    frame: pd.DataFrame, populations: list[str], output_dir: Path, *,
    population_colors: dict[str, str],
    metrics: tuple[str, ...] = ANGLE_METRICS,
    fractions: tuple[float, ...] = (0.1, 0.5, 1.0),
    tex_system: str = DEFAULT_PGF_TEX_SYSTEM,
) -> int:
    count = 0
    columns = [f"{fraction:.1f}" for fraction in fractions]
    for perturbation in PERTURBATION_KINDS:
        for metric in metrics:
            selected = frame[
                (frame["metric"] == metric)
                & (frame["perturbation"] == perturbation)
                & (frame["_condition"] == "perturbed")
                & frame["population"].isin(populations)
                & (frame["n_resamples"] > 0)
                & frame["fraction"].isin(fractions)
            ].copy()
            if selected.empty:
                continue
            if selected.duplicated(["population", "fraction"]).any():
                raise ValueError(f"Duplicate principal-angle results for {metric} and {perturbation}.")
            ranked = selected.sort_values(["fraction", "mean", "population"], ascending=[True, False, True])
            ranked["rank"] = ranked.groupby("fraction").cumcount() + 1
            row_labels = [str(rank) for rank in range(1, len(populations) + 1)]
            values = pd.DataFrame("--", index=row_labels, columns=columns)
            colors = pd.DataFrame("#ffffff", index=row_labels, columns=columns)
            for row in ranked.itertuples(index=False):
                label = str(int(row.rank))
                column = f"{row.fraction:.1f}"
                variance = _format_variance(row.sd ** 2) if row.n_resamples >= 2 else "--"
                values.loc[label, column] = f"{row.population}\nmean={row.mean:.4g}\nvar={variance}"
                colors.loc[label, column] = _wash(population_colors.get(row.population, "#ffffff"))
            name = METRIC_PLOTS[metric][1]
            _write_table_pages(
                values, colors, output_dir / "rankings" / perturbation / name,
                title=f"{metric}: {perturbation} removal",
                note=("Rank 1 = largest mean angle; ties broken by population name. "
                      "Cells: population, mean and variance across resamples."),
                paginate=False,
                formats=("png", "pgf"),
                tex_system=tex_system,
                row_label_width=2.0,
            )
            ranked[["rank", "population", "fraction", "mean", "sd", "n_resamples"]].to_csv(
                output_dir / "rankings" / perturbation / f"{name}_data.tsv", sep="\t", index=False
            )
            count += 1
    return count


def _order_table_rows(populations: list[str]) -> list[str]:
    """Known model populations in their configured table order; unknown ones follow alphabetically."""

    rank = {population: index for index, population in enumerate(TABLE_ROW_ORDER)}
    return sorted(populations, key=lambda population: (rank.get(population, len(rank)), population))


def write_accuracy_tables(
    frame: pd.DataFrame, populations: list[str], output_dir: Path, *,
    population_colors: dict[str, str],
    scopes: set[str] | None = None,
    tex_system: str = DEFAULT_PGF_TEX_SYSTEM,
) -> int:
    count = 0
    scopes = scopes or set()
    populations = _order_table_rows(populations)
    row_colors = {population: population_colors[population] for population in populations
                  if population in population_colors}
    selected = frame[frame["metric"] == WEIGHTED_ACCURACY]
    for (target, perturbation), group in selected.groupby(["population", "perturbation"], sort=True):
        had_perturbed = (group["_condition"] == "perturbed").any()
        group = group[group["feature"].isin(populations)].copy()
        usable = group[
            (group["_condition"] == "perturbed")
            & (group["n_resamples"] > 0)
            & group["mean"].notna()
        ]
        if usable.empty:
            if had_perturbed:
                LOGGER.warning("No perturbed weighted-Euclidean accuracy results for %s, %s.", target, perturbation)
            continue
        if group.duplicated(["feature", "fraction"]).any():
            raise ValueError(f"Duplicate accuracy results for {target}, {perturbation}.")
        if target in scopes:
            scope_match = re.fullmatch(r"ge(\d+)", str(target))
            if target == "all":
                description = "all populations"
            elif scope_match:
                description = f"populations with at least {scope_match.group(1)} individuals per resample"
            else:
                description = f"scope {target}"
            output = output_dir / "accuracy_scopes" / perturbation / _safe_name(str(target))
            title = f"Weighted Euclidean accuracy: {perturbation} removal across {description}"
        else:
            output = output_dir / "accuracy" / perturbation / _safe_name(str(target))
            title = f"Weighted Euclidean accuracy: {perturbation} removal of {target}"
        _write_effect_table(
            group, row_key="feature", row_labels=populations, output=output,
            title=title,
            note=("Mean and sample variance across resamples. Red: p <= 0.001, RBC >= 0.65; "
                  "blue: p <= 0.001, RBC <= -0.65."),
            row_colors=row_colors,
            tex_system=tex_system,
        )
        count += 1
    return count


def _write_effect_table(
    group: pd.DataFrame, *, row_key: str, row_labels: list[str], output: Path,
    title: str, note: str, row_colors: dict[str, str], tex_system: str,
) -> None:
    """Write mean/variance cells with significance colouring, one row per row_key."""

    fractions = sorted(group["fraction"].dropna().unique())
    columns = [f"{fraction:g}" for fraction in fractions]
    values = pd.DataFrame("--", index=row_labels, columns=columns)
    colors = pd.DataFrame("#ffffff", index=row_labels, columns=columns)
    group = group.assign(variance=np.where(group["n_resamples"] >= 2, group["sd"] ** 2, np.nan))
    for row in group.itertuples(index=False):
        if pd.isna(row.mean) or row.n_resamples < 1:
            continue
        label = getattr(row, row_key)
        column = f"{row.fraction:g}"
        variance = "--" if pd.isna(row.variance) else _format_variance(row.variance)
        missing_test = row.fraction != 0 and (pd.isna(row.p_value) or pd.isna(row.rank_biserial))
        values.loc[label, column] = f"{row.mean:.3f}{'?' if missing_test else ''}\nv={variance}"
        if row.fraction != 0 and pd.notna(row.p_value) and pd.notna(row.rank_biserial) and row.p_value <= 0.001:
            if row.rank_biserial >= 0.65:
                colors.loc[label, column] = INCREASE_COLOR
            elif row.rank_biserial <= -0.65:
                colors.loc[label, column] = DECREASE_COLOR
    _write_table_pages(
        values, colors, output,
        title=title,
        note=note,
        paginate=False,
        formats=("png", "pgf"),
        row_colors=row_colors,
        tex_system=tex_system,
        row_label_width="match",
        row_height=EFFECT_TABLE_ROW_HEIGHT,
        split_lines=True,
    )
    group[[row_key, "fraction", "mean", "variance", "n_resamples", "p_value", "rank_biserial"]].to_csv(
        output.with_name(output.name + "_data.tsv"), sep="\t", index=False
    )


def write_pcs_threshold_tables(
    frame: pd.DataFrame, populations: list[str], output_dir: Path, *,
    population_colors: dict[str, str],
    tex_system: str = DEFAULT_PGF_TEX_SYSTEM,
) -> int:
    """One table per perturbation: rows are perturbed populations, columns are fractions."""

    count = 0
    populations = _order_table_rows(populations)
    row_colors = {population: population_colors[population] for population in populations
                  if population in population_colors}
    for perturbation in PERTURBATION_KINDS:
        selected = frame[
            (frame["metric"] == PCS_THRESHOLD_METRIC)
            & (frame["perturbation"] == perturbation)
            & frame["_condition"].isin(["baseline", "perturbed"])
            & frame["population"].isin(populations)
            & (frame["n_resamples"] > 0)
            & frame["mean"].notna()
        ]
        if selected.empty or not (selected["fraction"] != 0).any():
            continue
        if selected.duplicated(["population", "fraction"]).any():
            raise ValueError(f"Duplicate PCs-threshold results for {perturbation}.")
        _write_effect_table(
            selected, row_key="population", row_labels=populations,
            output=output_dir / "pcs-to-80pct-variance" / perturbation / "pcs-to-80pct-variance",
            title=f"PCs for 80% variance: {perturbation} removal",
            note=("Mean and sample variance of the number of PCs across resamples. Red: p <= 0.001, RBC >= 0.65; "
                  "blue: p <= 0.001, RBC <= -0.65."),
            row_colors=row_colors,
            tex_system=tex_system,
        )
        count += 1
    return count


def load_weighted_assignments(
    report: ReportInput, scenario: str, *, metrics_root: str | Path, pca_root: str | Path
) -> pd.DataFrame:
    """Load one weighted-Euclidean nearest assignment per sample and resample."""

    timestamp = report.summary_path.parent.name
    aggregate = report_stage.resolve_aggregate_path(
        scenario, metrics_root=metrics_root, perturbation=report.label, timestamp=timestamp
    )
    if not aggregate.is_file():
        raise FileNotFoundError(f"Assignment tables require stage-06 aggregate metrics: {aggregate}")
    payload = report_stage.load_json(aggregate)
    replicates = payload.get("summary", {}).get("replicates", [])
    if not isinstance(replicates, list) or not replicates:
        raise ValueError(f"No resamples listed in {aggregate}.")
    frames = []
    empty_resamples = 0
    seen = set()
    for replicate in replicates:
        if not isinstance(replicate, dict):
            raise ValueError(f"Invalid resample entry in {aggregate}: {replicate!r}")
        name = replicate.get("replicate_name")
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError(f"Missing or duplicate resample name in {aggregate}: {name!r}")
        seen.add(name)
        metrics_path = Path(metrics_root) / scenario / report.label / timestamp / name / "metrics.json"
        recorded_path = replicate.get("metrics_path")
        if not metrics_path.is_file() and isinstance(recorded_path, str) and Path(recorded_path).is_file():
            metrics_path = Path(recorded_path)
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Missing stage-06 metrics for {name}: {metrics_path}")
        metrics = report_stage.load_json(metrics_path)
        records = report_stage.extract_nested(
            metrics, "single_result_metrics.projected_sample_distances_weighted_euclidean.assignments.records"
        )
        if records is None:
            pca_path = Path(pca_root) / scenario / report.label / timestamp / name / "combined.evec"
            recorded_pca = report_stage.extract_nested(metrics, "inputs.pca_dir")
            if not pca_path.is_file() and isinstance(recorded_pca, str):
                pca_path = Path(recorded_pca) / "combined.evec"
            if not pca_path.is_file() or pca_path.stat().st_size == 0:
                raise FileNotFoundError(
                    f"Weighted assignments are not stored in {metrics_path}; "
                    f"a nonempty saved PCA file is required: {pca_path}"
                )
            eigenvalues, coordinates = parse_evec(pca_path)
            distances = metrics_stage.compute_projected_sample_distances(
                coordinates, method="weighted_euclidean", eigenvalues=eigenvalues
            )
            records = (
                distances[["sample_id", "source_population", "nearest_population"]]
                .drop_duplicates("sample_id").to_dict(orient="records")
                if not distances.empty else []
            )
        if not isinstance(records, list):
            raise ValueError(f"Invalid weighted assignment records in {metrics_path}.")
        if not records:
            empty_resamples += 1
            continue
        assignments = pd.DataFrame(records)
        columns = ["sample_id", "source_population", "nearest_population"]
        if any(column not in assignments for column in columns):
            raise ValueError(f"Weighted assignment records in {metrics_path} lack required fields.")
        assignments = assignments[columns].drop_duplicates()
        invalid_labels = any(
            not isinstance(value, str) or not value.strip()
            for column in ("source_population", "nearest_population")
            for value in assignments[column]
        )
        if (
            assignments[columns].isna().any().any()
            or assignments["sample_id"].duplicated().any()
            or invalid_labels
            or assignments["sample_id"].astype(str).str.strip().eq("").any()
        ):
            raise ValueError(f"Missing or conflicting sample assignments in {metrics_path}.")
        assignments["replicate_name"] = name
        frames.append(assignments)
    if empty_resamples:
        LOGGER.warning(
            "%s: no weighted assignments in %d of %d resamples.", report.label, empty_resamples, len(replicates)
        )
    if not frames:
        raise NoAssignmentsAvailable(f"No weighted-Euclidean assignments available for {report.label} at {timestamp}.")
    return pd.concat(frames, ignore_index=True)


def _heat_color(value: float) -> str:
    """White-to-green heat colour for a proportion in [0, 1]."""

    return matplotlib.colors.to_hex(
        (1 - value) * np.ones(3) + value * np.array(matplotlib.colors.to_rgb("#9db17c"))
    )


def _assignment_means(assignments: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Mean within-resample share of each source population assigned to each destination."""

    group_keys = ["replicate_name", "source_population"]
    counts = assignments.groupby(group_keys + ["nearest_population"]).size().rename("count").reset_index()
    counts["proportion"] = counts["count"] / counts.groupby(group_keys)["count"].transform("sum")
    denominators = counts.groupby("source_population")["replicate_name"].nunique().rename("n_resamples")
    sources = sorted(counts["source_population"].unique())
    destinations = sorted(counts["nearest_population"].unique())
    totals = counts.groupby(["source_population", "nearest_population"])["proportion"].sum()
    means = totals.unstack(fill_value=0).reindex(index=sources, columns=destinations, fill_value=0)
    return means.div(denominators, axis=0), denominators


def write_removal_assignment_summary(
    removal_root: Path, output_dir: Path, *,
    population_colors: dict[str, str],
    tex_system: str = DEFAULT_PGF_TEX_SYSTEM,
) -> int:
    """Rows are removed populations; cells are where their projections get assigned.

    Reads the per-removal `assignments_data.tsv` files written by `write_assignment_details`.
    """

    rows: dict[str, pd.Series] = {}
    for data_path in sorted(removal_root.glob("remove_population_*/assignments_data.tsv")):
        removed = data_path.parent.name.removeprefix("remove_population_")
        detail = pd.read_csv(data_path, sep="\t")
        means = detail.pivot(index="source_population", columns="nearest_population", values="mean_proportion")
        if removed in means.index:
            rows[removed] = means.loc[removed]
    if not rows:
        return 0
    summary = pd.DataFrame(rows).T.fillna(0.0)
    summary = summary.loc[_order_table_rows(list(summary.index)), _order_table_rows(list(summary.columns))]
    output = output_dir / "assignments-summary" / "remove_population_summary"
    _write_table_pages(
        summary.map(lambda value: f"{value:.3f}"), summary.map(_heat_color), output,
        title="Weighted Euclidean assignments: removed population",
        note=("Rows: removed populations; columns: assigned populations. "
              "Values are mean within-resample proportions of each removed population's projections."),
        paginate=False,
        formats=("png", "pgf"),
        row_colors=population_colors,
        column_colors=population_colors,
        tex_system=tex_system,
    )
    detail = summary.rename_axis(index="removed_population", columns="assigned_population")
    detail.stack().rename("mean_proportion").reset_index().to_csv(
        output.with_name("remove_population_summary_data.tsv"), sep="\t", index=False
    )
    return 1


def write_assignment_details(
    reports: list[ReportInput], scenario: str, output_dir: Path, *,
    metrics_root: str | Path, pca_root: str | Path, scopes: set[str],
    skip_unavailable: bool = False,
) -> int:
    written = 0
    for report in reports:
        try:
            assignments = load_weighted_assignments(
                report, scenario, metrics_root=metrics_root, pca_root=pca_root
            )
        except (FileNotFoundError, NoAssignmentsAvailable) as error:
            if not skip_unavailable:
                raise
            LOGGER.warning("Cannot create assignment table for %s: %s", report.label, error)
            continue
        means, denominators = _assignment_means(assignments)
        values = means.map(lambda value: f"{value:.3f}")
        colors = means.map(_heat_color)
        category = "scopes" if report.population in scopes else "populations"
        output = output_dir / "assignments" / category / report.perturbation / report.label / "assignments"
        _write_table_pages(
            values, colors, output,
            title=f"Weighted Euclidean assignments: {report.label}",
            note=("Rows: projected populations; columns: assigned populations. "
                  "Values are mean within-resample proportions; only observed destinations are shown."),
            paginate=False,
        )
        detail = means.rename_axis(index="source_population", columns="nearest_population").stack().rename("mean_proportion").reset_index()
        detail = detail.merge(denominators, on="source_population", validate="many_to_one")
        detail.to_csv(output.with_name("assignments_data.tsv"), sep="\t", index=False)
        written += 1
    return written


def load_perturbation_scope_colors(
    scenario: str,
    config_path: str | Path = DEFAULT_SCENARIO_CONFIG,
) -> dict[str, str]:
    """Load optional colors for perturbation scopes such as `all` or `ge10`."""

    with Path(config_path).open() as handle:
        config = yaml.safe_load(handle)
    scenario_config = config.get(scenario) if isinstance(config, dict) else None
    if not isinstance(scenario_config, dict):
        raise ValueError(f"Scenario '{scenario}' is missing from {config_path}.")

    colors = scenario_config.get("perturbation_scope_colors") or {}
    if not isinstance(colors, dict):
        raise ValueError(f"Scenario '{scenario}' has an invalid perturbation_scope_colors mapping.")
    invalid = [
        scope
        for scope, color in colors.items()
        if not isinstance(color, str) or not matplotlib.colors.is_color_like(color)
    ]
    if invalid:
        raise ValueError(
            f"Scenario '{scenario}' has invalid perturbation scope colors: {', '.join(map(str, invalid))}."
        )
    return {str(scope): color for scope, color in colors.items()}


def load_population_colors(
    scenario: str,
    config_path: str | Path = DEFAULT_SCENARIO_CONFIG,
) -> dict[str, str]:
    """Load validated population colors for a scenario."""

    with Path(config_path).open() as handle:
        config = yaml.safe_load(handle)
    scenario_config = config.get(scenario) if isinstance(config, dict) else None
    if not isinstance(scenario_config, dict):
        raise ValueError(f"Scenario '{scenario}' is missing from {config_path}.")

    colors = scenario_config.get("population_colors")
    if not isinstance(colors, dict) or not colors:
        raise ValueError(
            f"Scenario '{scenario}' has no population_colors mapping in {config_path}."
        )
    invalid = [
        population
        for population, color in colors.items()
        if not isinstance(population, str)
        or not isinstance(color, str)
        or not matplotlib.colors.is_color_like(color)
    ]
    if invalid:
        raise ValueError(
            f"Scenario '{scenario}' has invalid population colors: {', '.join(map(str, invalid))}."
        )
    return colors


def _select_metric_rows(
    frame: pd.DataFrame,
    *,
    metric: str,
    feature: str,
    population: str,
    perturbation: str,
) -> pd.DataFrame:
    return frame[
        (frame["metric"] == metric)
        & (frame["feature"] == feature)
        & (frame["population"] == population)
        & (frame["perturbation"] == perturbation)
    ].sort_values("fraction")


def _draw_metric_axis(
    ax,
    selected: pd.DataFrame,
    *,
    metric: str,
    feature: str,
    population: str,
    population_color: str,
    perturbation: str,
    y_limits: tuple[float, float] | None,
    size_axis: int | None = None,
    scope_description: str | None = None,
    plain: bool = False,
) -> bool:
    """Draw one metric panel onto ``ax``; return whether significance results were annotated.

    With ``plain``, significance markers and effect sizes are omitted, the y-axis is
    tightened to the plotted range, and no title or y-label is drawn.
    """
    if size_axis is not None:
        selected = selected[selected["fraction"] < 1]
    x_values = selected["fraction"].to_numpy(dtype=float)
    if size_axis is not None:
        x_values = size_axis * (1 - x_values)
    means = selected["mean"].to_numpy(dtype=float)
    lower = selected["q025"].to_numpy(dtype=float)
    upper = selected["q975"].to_numpy(dtype=float)
    ax.plot(
        x_values,
        means,
        marker="o",
        linewidth=2.5,
        markersize=6,
        color=population_color,
        markerfacecolor=population_color,
        label="Mean across resamples",
    )
    baseline_values = selected.loc[selected["fraction"] == 0, "mean"]
    if not baseline_values.empty and np.isfinite(baseline_values.iloc[0]):
        ax.axhline(
            float(baseline_values.iloc[0]),
            color="#666666",
            linewidth=1.2,
            linestyle=(0, (4, 3)),
            label="Unperturbed baseline",
            zorder=0,
        )
    if np.isfinite(lower).any() and np.isfinite(upper).any():
        ax.fill_between(
            x_values,
            lower,
            upper,
            color=population_color,
            alpha=0.2,
            label="95% resample interval",
        )
    has_test_results = False
    annotation_points = () if plain else zip(
        x_values, means, selected["fraction"], selected["p_value"], selected["rank_biserial"], strict=True
    )
    for x, y, fraction, p_value, effect in annotation_points:
        if fraction == 0 or pd.isna(p_value) or not np.isfinite(y):
            continue
        has_test_results = True
        if p_value < 0.001:
            marker = "***"
        elif p_value < 0.01:
            marker = "**"
        elif p_value < 0.05:
            marker = "*"
        else:
            marker = "ns"
        ax.annotate(
            marker,
            (x, y),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11 * PLOT_FONT_SCALE,
            annotation_clip=False,
        )
        if pd.notna(effect):
            ax.annotate(
                f"r={effect:+.2f}",
                (x, y),
                xytext=(0, 36),
                textcoords="offset points",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=8 * PLOT_FONT_SCALE,
                annotation_clip=False,
            )
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    if metric in ACCURACY_METRICS:
        ax.set_yticks(np.linspace(0, 1, 6))
    elif plain and metric in ANGLE_METRICS:
        ax.set_yticks(np.arange(0, ax.get_ylim()[1], ANGLE_PLAIN_Y_TICK_STEP))
    if size_axis is None:
        ax.set_xlim(-0.04, 1.04)
        ticks = np.linspace(0, 1, 6)
        ax.set_xticks(ticks, [f"{value:.1f}" for value in ticks])
        ax.set_xlabel(
            "Fraction removed per population" if scope_description else f"Fraction of {population} removed",
            labelpad=10,
        )
    else:
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xticks(x_values, [f"{value:g}" for value in x_values], rotation=45)
        ax.minorticks_off()
        ax.set_xlabel(f"Number of {population} individuals (log scale)", labelpad=10)
    if plain and metric in ANGLE_METRICS:
        ax.xaxis.label.set_fontsize(24 * PLOT_FONT_SCALE)
    ax.tick_params(axis="y", pad=20 if plain else 8)
    if not plain:
        ax.set_ylabel(_metric_label(metric, feature), labelpad=12)
        ax.set_title(
            f"{perturbation.capitalize()} perturbation: {scope_description}"
            if scope_description else f"{perturbation.capitalize()} perturbation of {population}",
            pad=14,
        )
    ax.grid(axis="y", color="#D8DDD2", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return has_test_results


def _shared_angle_y_limits(
    frame: pd.DataFrame, *, feature: str, population: str, perturbation: str
) -> tuple[float, float] | None:
    """Return one padded y-range covering all principal-angle metrics for a panel group."""
    values = []
    for metric in ANGLE_METRICS:
        rows = _select_metric_rows(
            frame, metric=metric, feature=feature, population=population, perturbation=perturbation
        )
        for column in ("mean", "q025", "q975"):
            column_values = rows[column].to_numpy(dtype=float)
            values.append(column_values[np.isfinite(column_values)])
    values = np.concatenate(values)
    if values.size == 0:
        return None
    low, high = float(values.min()), float(values.max())
    padding = 0.08 * (high - low) if high > low else 0.05
    return low - padding, high + padding


def _plot_metric(
    frame: pd.DataFrame,
    *,
    metric: str,
    feature: str,
    population: str,
    population_color: str,
    perturbation: str,
    y_limits: tuple[float, float] | None,
    output_path: Path,
    tex_system: str = DEFAULT_PGF_TEX_SYSTEM,
    size_axis: int | None = None,
    scope_description: str | None = None,
) -> bool:
    selected = _select_metric_rows(
        frame, metric=metric, feature=feature, population=population, perturbation=perturbation
    )
    if selected.empty:
        return False

    plain = metric in ANGLE_METRICS
    if plain:
        y_limits = _shared_angle_y_limits(
            frame, feature=feature, population=population, perturbation=perturbation
        )
    fig, ax = plt.subplots(
        figsize=(9, 4.5) if plain else (9, 6),
        layout="constrained",
    )
    has_test_results = _draw_metric_axis(
        ax,
        selected,
        metric=metric,
        feature=feature,
        population=population,
        population_color=population_color,
        perturbation=perturbation,
        y_limits=y_limits,
        size_axis=size_axis,
        scope_description=scope_description,
        plain=plain,
    )
    legend_title = None
    if has_test_results:
        legend_title = (
            r"$^{\ast}p < 0.05;\quad ^{\ast\ast}p < 0.01;\quad "
            r"^{\ast\ast\ast}p < 0.001;\quad \mathrm{ns:\ not\ significant}$"
            "\n"
            r"$r$: paired rank-biserial correlation (perturbed $-$ baseline)"
        )
    fig.legend(
        loc="outside lower center",
        ncols=3,
        title=legend_title,
        fontsize=10 * PLOT_FONT_SCALE,
        title_fontsize=9 * PLOT_FONT_SCALE,
        borderpad=0.5,
        labelspacing=0.8,
        handlelength=2.6,
        handletextpad=1.0,
        columnspacing=1.0,
        frameon=True,
        framealpha=0.9,
        edgecolor="#D8DDD2",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.3)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.3)
    # PGF last, because it strips the title and legend; the LaTeX caption supplies them.
    _strip_caption_elements(fig)
    save_pgf_figure(
        fig,
        output_path.with_suffix(".pgf"),
        tex_system=tex_system,
    )
    plt.close(fig)
    return True


DISTANCE_MEASURE_ACCURACY_METRICS = (
    "Projection source-population accuracy (PC1-PC2)",
    "Projection Euclidean source-population accuracy (PC1-PC2)",
    "Projection Weighted Euclidean source-population accuracy (PC1-PC2)",
)


def _plot_distance_measure_panels(
    frame: pd.DataFrame,
    *,
    feature: str,
    population: str,
    population_color: str,
    perturbation: str,
    y_limits: tuple[float, float] | None,
    output_path: Path,
    tex_system: str = DEFAULT_PGF_TEX_SYSTEM,
) -> bool:
    """Draw the three distance-measure accuracy panels side by side, without titles, legends or axis labels."""
    selections = [
        _select_metric_rows(
            frame, metric=metric, feature=feature, population=population, perturbation=perturbation
        )
        for metric in DISTANCE_MEASURE_ACCURACY_METRICS
    ]
    if any(selected.empty for selected in selections):
        return False

    fig, axes = plt.subplots(
        1,
        len(DISTANCE_MEASURE_ACCURACY_METRICS),
        figsize=(5.9, 2.9),
        sharey=True,
        layout="constrained",
    )
    for ax, metric, selected in zip(axes, DISTANCE_MEASURE_ACCURACY_METRICS, selections, strict=True):
        _draw_metric_axis(
            ax,
            selected,
            metric=metric,
            feature=feature,
            population=population,
            population_color=population_color,
            perturbation=perturbation,
            y_limits=y_limits,
        )
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.1)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.1)
    _strip_caption_elements(fig)
    save_pgf_figure(fig, output_path.with_suffix(".pgf"), tex_system=tex_system)
    plt.close(fig)
    return True


def build_visualisation_report(
    *,
    scenario: str = DEFAULT_SCENARIO,
    timestamp: str,
    report_root: str | Path = DEFAULT_REPORT_ROOT,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    config_path: str | Path = DEFAULT_SCENARIO_CONFIG,
    metrics_root: str | Path = report_stage.DEFAULT_METRICS_ROOT,
    pca_root: str | Path = DEFAULT_PCA_ROOT,
    tex_system: str = DEFAULT_PGF_TEX_SYSTEM,
    size_axis: int | None = None,
    fine_grained: bool = False,
    centroid_distances_only: bool = False,
    tables_only: bool = False,
    plot_selection: list[str] | None = None,
    table_selection: list[str] | None = None,
    target_selection: list[str] | None = None,
    feature_selection: list[str] | None = None,
    perturbation_selection: list[str] | None = None,
) -> Path:
    """Create perturbation plots from stage-07 report tables.

    By default only the regular 0.1-step grid is plotted. With `fine_grained`,
    all available removal fractions (e.g. 0.6234, 0.95) are included and the
    plots go to a separate `<timestamp>_fine` directory.
    """

    started = time.perf_counter()
    if tables_only and (centroid_distances_only or plot_selection):
        raise ValueError("--tables-only cannot be combined with plot selection.")
    if centroid_distances_only and (plot_selection or table_selection):
        raise ValueError("--centroid-distances-only cannot be combined with --plot or --table.")
    plot_names = {short: name for name, (_, short) in METRIC_PLOTS.items()}
    if plot_selection and set(plot_selection).difference(plot_names):
        raise ValueError(f"Unknown plot selections: {sorted(set(plot_selection).difference(plot_names))}")
    if table_selection and set(table_selection).difference(TABLE_CHOICES):
        raise ValueError(f"Unknown table selections: {sorted(set(table_selection).difference(TABLE_CHOICES))}")
    if perturbation_selection and set(perturbation_selection).difference(PERTURBATION_KINDS):
        raise ValueError("Perturbation type must be random or nonrandom.")
    empirical = _scenario_config(config_path, scenario).get("source") == "eigenstrat"
    explicit_selection = bool(plot_selection or table_selection)
    selected_plots = (
        set(CENTROID_PAIR_METRICS) if centroid_distances_only else
        {plot_names[name] for name in plot_selection} if plot_selection else
        set() if tables_only or explicit_selection else None
    )
    selected_tables = (
        set() if centroid_distances_only else
        set(table_selection) if table_selection else
        set() if explicit_selection else set(DEFAULT_TABLE_CHOICES)
    )
    scenario_root = Path(report_root) / scenario
    populations, reports = discover_report_paths(scenario_root, timestamp)
    if not fine_grained and size_axis is None:
        reports = [
            report for report in reports if abs(report.fraction * 10 - round(report.fraction * 10)) < 1e-6
        ]
    if not reports:
        raise ValueError(f"No reports remain for timestamp {timestamp!r} after filtering fractions.")
    summary = load_report_summaries(reports, metrics_root=metrics_root)
    if centroid_distances_only:
        summary = summary[
            summary["metric"].isin(CENTROID_PAIR_METRICS) & (summary["n_resamples"] > 0)
        ].copy()
        if summary.empty or not (summary["_condition"] == "perturbed").any():
            raise ValueError(
                "No pairwise centroid distance results found. Regenerate stage-07 reports "
                "with the updated report script using the saved stage-06 metrics."
            )
    plot_input = summary
    if selected_plots is not None:
        needed_metrics = set(selected_plots)
        if "Cumulative explained variance by first 10 PCs" in needed_metrics:
            needed_metrics.add("Explained variance ratios")
        needed_metrics.update(
            metric for metric in ANGLE_METRICS if METRIC_PLOTS[metric][1] in selected_tables
        )
        if "accuracy" in selected_tables:
            needed_metrics.add(WEIGHTED_ACCURACY)
        if "pcs-to-80pct-variance" in selected_tables:
            needed_metrics.add(PCS_THRESHOLD_METRIC)
    plot_frame = build_plot_frame(plot_input, populations)
    y_limits = _shared_y_limits(plot_frame)
    if target_selection:
        missing_targets = set(target_selection).difference(populations)
        if missing_targets:
            raise ValueError(f"No reports found for perturbation targets: {sorted(missing_targets)}")
    target_populations = [population for population in populations if not target_selection or population in target_selection]
    scope_names = set(load_perturbation_scope_colors(scenario, config_path))
    if size_axis is not None and scope_names.intersection(target_populations):
        raise ValueError("--size-axis cannot be used for multi-population perturbation scopes.")
    plotting_frame = plot_frame[plot_frame["population"].isin(target_populations)]
    plotting_frame = plotting_frame[
        ~plotting_frame["metric"].isin(CENTROID_PAIR_METRICS[2:])
        | (plotting_frame["n_resamples"] > 0)
    ]
    if perturbation_selection:
        plotting_frame = plotting_frame[plotting_frame["perturbation"].isin(perturbation_selection)]
    if feature_selection:
        plotting_frame = plotting_frame[plotting_frame["feature"].isin(feature_selection)]
    if empirical:
        plotting_frame = plotting_frame[
            (plotting_frame["n_resamples"] > 0) & plotting_frame["mean"].notna()
        ]
    if selected_plots is not None:
        plotting_frame = plotting_frame[plotting_frame["metric"].isin(selected_plots)]
    if plot_selection:
        available = set(plotting_frame.loc[
            (plotting_frame["_condition"] == "perturbed") & (plotting_frame["n_resamples"] > 0), "metric"
        ])
        missing_plots = selected_plots - available
        if missing_plots:
            message = (
                f"No perturbed results for selected plots: {sorted(missing_plots)}. "
                "Check the filters and regenerate stage-07 reports if necessary."
            )
            if not empirical:
                raise ValueError(message)
            LOGGER.warning("%s These plots will not be generated.", message)
            selected_plots -= missing_plots
    if empirical and (selected_plots is None or selected_plots):
        plot_keys = plotting_frame[
            (plotting_frame["_condition"] == "perturbed")
            & (plotting_frame["metric"] != "Explained variance ratios")
        ][["metric", "feature", "population", "perturbation"]].drop_duplicates()
        if len(plot_keys) > 1000:
            LOGGER.warning(
                "The selected empirical data would produce approximately %d plots, each in multiple formats. "
                "Use --population and --feature to narrow the selection if needed.",
                len(plot_keys),
            )
    population_colors = {}
    if selected_plots is None or selected_plots or selected_tables:
        population_colors = {
            **load_population_colors(scenario, config_path),
            **load_perturbation_scope_colors(scenario, config_path),
        }
        missing_colors = sorted(set(target_populations).difference(population_colors))
        if missing_colors:
            raise ValueError(
                f"Missing configured colors for perturbation targets in '{scenario}': "
                f"{', '.join(missing_colors)}."
            )

    output_name = f"{timestamp}_size" if size_axis is not None else f"{timestamp}_fine" if fine_grained else timestamp
    if centroid_distances_only:
        output_name += "_centroid_distances"
    output_dir = Path(output_root) / scenario / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "stage07_metric_summary.tsv", sep="\t", index=False)
    plot_frame.to_csv(output_dir / "plot_data.tsv", sep="\t", index=False)

    ranking_count = accuracy_count = pcs_count = assignment_count = 0
    if selected_tables:
        table_frame = plot_frame
        if perturbation_selection:
            table_frame = table_frame[table_frame["perturbation"].isin(perturbation_selection)]
        model_populations = _configured_populations(config_path, scenario, table_frame)
        model_populations = [population for population in model_populations if population not in scope_names]
        projected_populations = _projected_sources(table_frame) if empirical else model_populations
        ranking_fractions = (0.1, 0.5, 1.0)
        if empirical:
            ranking_rows = table_frame[
                table_frame["metric"].isin(ANGLE_METRICS)
                & (table_frame["_condition"] == "perturbed")
                & table_frame["population"].isin(model_populations)
                & (table_frame["n_resamples"] > 0)
                & table_frame["mean"].notna()
            ]
            ranking_fractions = tuple(sorted(ranking_rows["fraction"].dropna().unique()))
        if table_selection:
            missing_tables = []
            for name in set(table_selection):
                if name == "assignments":
                    continue
                if name == "pcs-to-80pct-variance":
                    metric = PCS_THRESHOLD_METRIC
                else:
                    metric = WEIGHTED_ACCURACY if name == "accuracy" else next(
                        metric for metric in ANGLE_METRICS if METRIC_PLOTS[metric][1] == name
                    )
                candidates = table_frame[
                    (table_frame["metric"] == metric)
                    & (table_frame["_condition"] == "perturbed")
                    & (table_frame["n_resamples"] > 0)
                    & table_frame["mean"].notna()
                ]
                if name == "accuracy":
                    candidates = candidates[
                        candidates["population"].isin(target_populations)
                        & candidates["feature"].isin(projected_populations)
                    ]
                elif name == "pcs-to-80pct-variance":
                    candidates = candidates[candidates["population"].isin(model_populations)]
                else:
                    candidates = candidates[
                        candidates["population"].isin(model_populations)
                        & candidates["fraction"].isin(ranking_fractions)
                    ]
                if candidates.empty:
                    missing_tables.append(name)
            if missing_tables:
                message = f"No results available for selected tables: {sorted(missing_tables)}"
                if not empirical:
                    raise ValueError(message)
                LOGGER.warning("%s. These tables will not be generated.", message)
                selected_tables -= set(missing_tables)
        if not model_populations:
            LOGGER.warning("No model populations found for ranking or accuracy tables in %s.", scenario)
        else:
            angle_selection = tuple(
                metric for metric in ANGLE_METRICS if METRIC_PLOTS[metric][1] in selected_tables
            )
            if angle_selection:
                ranking_count = write_principal_angle_rankings(
                    table_frame, model_populations, output_dir / "tables", metrics=angle_selection,
                    fractions=ranking_fractions, population_colors=population_colors, tex_system=tex_system,
                )
            if "accuracy" in selected_tables:
                accuracy_count = write_accuracy_tables(
                    table_frame[table_frame["population"].isin(target_populations)],
                    projected_populations, output_dir / "tables", scopes=scope_names,
                    population_colors=population_colors, tex_system=tex_system,
                )
            if "pcs-to-80pct-variance" in selected_tables:
                pcs_count = write_pcs_threshold_tables(
                    table_frame, model_populations, output_dir / "tables",
                    population_colors=population_colors, tex_system=tex_system,
                )
            LOGGER.info(
                "Wrote %d principal-angle ranking tables, %d accuracy tables and %d PCs-threshold tables.",
                ranking_count, accuracy_count, pcs_count,
            )
            if angle_selection and not ranking_count:
                LOGGER.warning("No principal-angle results available for ranking tables.")
            if "accuracy" in selected_tables and not accuracy_count:
                LOGGER.warning("No weighted-Euclidean accuracy results available for accuracy tables.")
            if "pcs-to-80pct-variance" in selected_tables and not pcs_count:
                LOGGER.warning("No PCs-threshold results available for PCs tables.")
        if "assignments" in selected_tables:
            assignment_reports = [
                report for report in reports
                if report.population in target_populations
                and (
                    not perturbation_selection
                    or report.perturbation in perturbation_selection
                    or report.perturbation == "remove_population"
                )
            ]
            if not assignment_reports:
                raise ValueError("No matching pathways found for assignment tables.")
            if empirical:
                missing_reports = [
                    report for report in assignment_reports
                    if not report_stage.resolve_aggregate_path(
                        scenario, metrics_root=metrics_root,
                        perturbation=report.label, timestamp=timestamp,
                    ).is_file()
                ]
                if missing_reports:
                    LOGGER.warning(
                        "Cannot create assignment tables for %d pathways without stage-06 aggregate "
                        "metrics: %s. Restore the stage-06 data and nonempty stage-05 PCA outputs if needed.",
                        len(missing_reports), ", ".join(report.label for report in missing_reports),
                    )
                    missing_labels = {report.label for report in missing_reports}
                    assignment_reports = [report for report in assignment_reports if report.label not in missing_labels]
            if assignment_reports:
                assignment_count = write_assignment_details(
                    assignment_reports, scenario, output_dir / "tables",
                    metrics_root=metrics_root, pca_root=pca_root, scopes=scope_names,
                    skip_unavailable=empirical,
                )
                write_removal_assignment_summary(
                    output_dir / "tables" / "assignments" / "populations" / "remove_population",
                    output_dir / "tables",
                    population_colors=population_colors, tex_system=tex_system,
                )
            LOGGER.info("Wrote %d weighted-Euclidean assignment tables.", assignment_count)
        if selected_plots == set():
            if not (ranking_count or accuracy_count or pcs_count or assignment_count):
                raise ValueError("No selected tables could be generated.")
            return output_dir

    plots_written = 0
    for metric, scope in _metric_scope(plotting_frame).items():
        metric_frame = plotting_frame[plotting_frame["metric"] == metric]
        features = sorted(metric_frame["feature"].unique()) if scope == "feature" else ["all"]
        for population in target_populations:
            for feature in features:
                for perturbation in PERTURBATION_KINDS:
                    if (centroid_distances_only or explicit_selection or empirical) and not (
                        (metric_frame["feature"] == feature)
                        & (metric_frame["population"] == population)
                        & (metric_frame["perturbation"] == perturbation)
                        & (metric_frame["_condition"] == "perturbed")
                    ).any():
                        continue
                    plot_dir = output_dir / population / perturbation
                    if metric == "Cumulative explained variance by first 10 PCs":
                        for pattern in (
                            "Explained_variance_ratios_*.png",
                            "Cumulative_explained_variance*.png",
                        ):
                            for obsolete_path in plot_dir.glob(pattern):
                                obsolete_path.unlink()
                    output_path = plot_dir / _metric_filename(metric, feature)
                    previous_filename = f"{_safe_name(metric)}_{_safe_name(feature)}.png"
                    previous_path = plot_dir / previous_filename
                    if previous_path != output_path and previous_path.is_file():
                        previous_path.unlink()
                    plots_written += _plot_metric(
                        plotting_frame,
                        metric=metric,
                        feature=feature,
                        population=population,
                        population_color=population_colors[population],
                        perturbation=perturbation,
                        y_limits=y_limits.get((metric, feature)),
                        output_path=output_path,
                        tex_system=tex_system,
                        size_axis=size_axis,
                        scope_description=(
                            "all populations" if population == "all" and population in scope_names else
                            f"populations with at least {population[2:]} individuals"
                            if population in scope_names and re.fullmatch(r"ge\d+", population) else
                            f"scope {population}" if population in scope_names else None
                        ),
                    )

    for population in target_populations:
        for perturbation in PERTURBATION_KINDS:
            for feature in sorted(plotting_frame["feature"].unique()):
                if not all(
                    ((plotting_frame["metric"] == metric) & (plotting_frame["feature"] == feature)).any()
                    for metric in DISTANCE_MEASURE_ACCURACY_METRICS
                ):
                    continue
                if _plot_distance_measure_panels(
                    plotting_frame,
                    feature=feature,
                    population=population,
                    population_color=population_colors[population],
                    perturbation=perturbation,
                    y_limits=y_limits.get((DISTANCE_MEASURE_ACCURACY_METRICS[0], feature)),
                    output_path=output_dir / population / perturbation
                    / f"assignment-accuracy-distance-measures_{feature}.png",
                    tex_system=tex_system,
                ):
                    plots_written += 1

    if plots_written == 0:
        if ranking_count or accuracy_count or assignment_count:
            LOGGER.warning("No selected plots were generated; available tables were written to %s.", output_dir)
            return output_dir
        raise ValueError(
            f"No selected plots or tables could be generated from stage 07 reports under "
            f"{scenario_root}/{timestamp}"
        )
    LOGGER.info("Wrote %d plots from stage 07 reports to %s", plots_written, output_dir)
    LOGGER.info("Visualisation report complete in %.1fs", time.perf_counter() - started)
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot stage-07 PCA metric summaries across population perturbation levels."
    )
    parser.add_argument(
        "--scenario",
        default=DEFAULT_SCENARIO,
        help="Scenario directory under the 07_report root.",
    )
    parser.add_argument("--timestamp", required=True, help="Pipeline timestamp to visualize.")
    parser.add_argument(
        "--report-root",
        default=str(DEFAULT_REPORT_ROOT),
        help="Root directory containing stage-07 reports.",
    )
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument(
        "--metrics-root",
        default=str(report_stage.DEFAULT_METRICS_ROOT),
        help="Stage-06 metrics used to recover effect sizes from older reports.",
    )
    parser.add_argument(
        "--pca-root",
        default=str(DEFAULT_PCA_ROOT),
        help="Stage-05 PCA outputs used to recover older assignment details.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_SCENARIO_CONFIG),
        help="Scenario configuration containing population colors.",
    )
    parser.add_argument(
        "--fine-grained",
        action="store_true",
        help="Include all removal fractions found in the reports (e.g. 0.6234, 0.95) and write to <timestamp>_fine. "
        "Without it only the 0.1-step grid is plotted, into <timestamp>.",
    )
    parser.add_argument(
        "--size-axis",
        type=int,
        metavar="N",
        help="Plot against the remaining number of individuals (log scale) instead of the removed "
        "fraction, for a population that started with N individuals; writes to <timestamp>_size.",
    )
    parser.add_argument(
        "--centroid-distances-only",
        action="store_true",
        help="Plot only pairwise reference-population centroid distances in a separate output directory.",
    )
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="Generate principal-angle ranking and weighted-Euclidean accuracy tables without plots.",
    )
    parser.add_argument(
        "--plot", action="append", choices=sorted(short for _, short in METRIC_PLOTS.values()),
        help="Generate only the selected plot type; repeat for more. Use with --table to also select tables.",
    )
    parser.add_argument(
        "--table", action="append", choices=TABLE_CHOICES,
        help="Generate only the selected table type; repeat for more. Use with --plot to also select plots.",
    )
    parser.add_argument(
        "--population", action="append", dest="targets",
        help="Limit plots and accuracy tables to this perturbation target; repeat for more. Rankings remain scenario-wide.",
    )
    parser.add_argument(
        "--feature", action="append",
        help="Limit plots to this exact feature name (e.g. 'CEU | YRI'); repeat for more. Does not filter tables.",
    )
    parser.add_argument(
        "--perturbation-kind", action="append", choices=PERTURBATION_KINDS,
        help="Limit plots and tables to random or nonrandom perturbations; repeat for both.",
    )
    add_pgf_arguments(parser)
    add_logging_arguments(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_stage_logging(
        "08_visualise_report",
        args.scenario,
        args.output_root,
        log_file=args.log_file,
        no_color=args.no_color,
    )
    output_dir = build_visualisation_report(
        scenario=args.scenario,
        timestamp=args.timestamp,
        report_root=args.report_root,
        output_root=args.output_root,
        config_path=args.config,
        metrics_root=args.metrics_root,
        pca_root=args.pca_root,
        tex_system=args.tex_system,
        size_axis=args.size_axis,
        fine_grained=args.fine_grained,
        centroid_distances_only=args.centroid_distances_only,
        tables_only=args.tables_only,
        plot_selection=args.plot,
        table_selection=args.table,
        target_selection=args.targets,
        feature_selection=args.feature,
        perturbation_selection=args.perturbation_kind,
    )
    print(output_dir)


if __name__ == "__main__":
    main()
