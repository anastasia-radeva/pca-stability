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
    from pipeline import report as report_stage
    from pipeline.common import (
        DEFAULT_PGF_TEX_SYSTEM,
        LOGGER,
        add_logging_arguments,
        add_pgf_arguments,
        configure_stage_logging,
        save_pgf_figure,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_ROOT = PROJECT_ROOT / "data" / "07_report"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "08_visualise_report"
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
)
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
        frame["_condition"] = np.where(frame["_copy_index"] == 0, "baseline", "perturbed")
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
    (
        "Projected-sample Euclidean distance (PC1-PC2)",
        "Projected-sample Weighted Euclidean distance (PC1-PC2)",
    ),
    (
        "Projection Euclidean distance margin (PC1-PC2)",
        "Projection Weighted Euclidean distance margin (PC1-PC2)",
    ),
    (
        "Projection source-population accuracy (PC1-PC2)",
        "Projection Euclidean source-population accuracy (PC1-PC2)",
        "Projection Weighted Euclidean source-population accuracy (PC1-PC2)",
    ),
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

    limits: dict[tuple[str, str], tuple[float, float]] = {}
    keys = frame[["metric", "feature"]].drop_duplicates().itertuples(index=False)
    for metric, feature in keys:
        shared = _scale_group(str(metric))
        if shared:
            group = frame[frame["metric"].isin(shared)]
            if metric in CENTROID_PAIR_METRICS:
                group = group[group["feature"] == feature]
        else:
            group = frame[(frame["metric"] == metric) & (frame["feature"] == feature)]
        values = group[["mean", "q025", "q975"]].to_numpy(dtype=float).ravel()
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        low, high = float(values.min()), float(values.max())
        span = high - low
        padding = span * 0.08 if span > 0 else max(abs(low) * 0.08, 0.08)
        limits[(str(metric), str(feature))] = (low - padding, high + 3 * padding)
    return limits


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
    vertical_markers: bool = False,
) -> bool:
    selected = frame[
        (frame["metric"] == metric)
        & (frame["feature"] == feature)
        & (frame["population"] == population)
        & (frame["perturbation"] == perturbation)
    ].sort_values("fraction")
    if selected.empty:
        return False

    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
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
    for x, y, fraction, p_value, effect in zip(
        x_values, means, selected["fraction"], selected["p_value"], selected["rank_biserial"], strict=True
    ):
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
            rotation=90 if vertical_markers else 0,
            fontsize=11 * PLOT_FONT_SCALE,
        )
        if pd.notna(effect):
            ax.annotate(
                f"r={effect:+.2f}",
                (x, y),
                xytext=(0, 36 if vertical_markers else 23),
                textcoords="offset points",
                ha="center",
                va="bottom",
                rotation=90 if vertical_markers else 0,
                fontsize=8 * PLOT_FONT_SCALE,
            )
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    if size_axis is None:
        ax.set_xlim(-0.04, 1.04)
        ticks = np.linspace(0, 1, 6)
        ax.set_xticks(ticks, [f"{value:.1f}" for value in ticks])
        ax.set_xlabel(f"Fraction of {population} removed", labelpad=10)
    else:
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xticks(x_values, [f"{value:g}" for value in x_values], rotation=45)
        ax.minorticks_off()
        ax.set_xlabel(f"Number of {population} individuals (log scale)", labelpad=10)
    ax.tick_params(axis="y", pad=8)
    ax.set_ylabel(_metric_label(metric, feature), labelpad=12)
    ax.set_title(f"{perturbation.capitalize()} perturbation of {population}", pad=14)
    ax.grid(axis="y", color="#D8DDD2", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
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
    save_pgf_figure(
        fig,
        output_path.with_suffix(".pgf"),
        tex_system=tex_system,
        reference_font_size=PLOT_FONT_SIZE,
    )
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
    tex_system: str = DEFAULT_PGF_TEX_SYSTEM,
    size_axis: int | None = None,
    fine_grained: bool = False,
    centroid_distances_only: bool = False,
) -> Path:
    """Create perturbation plots from stage-07 report tables.

    By default only the regular 0.1-step grid is plotted. With `fine_grained`,
    all available removal fractions (e.g. 0.6234, 0.95) are included and the
    plots go to a separate `<timestamp>_fine` directory.
    """

    started = time.perf_counter()
    scenario_root = Path(report_root) / scenario
    populations, reports = discover_report_paths(scenario_root, timestamp)
    if not fine_grained and size_axis is None:
        reports = [
            report for report in reports if abs(report.fraction * 10 - round(report.fraction * 10)) < 1e-6
        ]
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
    plot_frame = build_plot_frame(summary, populations)
    y_limits = _shared_y_limits(plot_frame)
    population_colors = {
        **load_population_colors(scenario, config_path),
        **load_perturbation_scope_colors(scenario, config_path),
    }
    missing_colors = sorted(set(populations).difference(population_colors))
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

    plots_written = 0
    for metric, scope in _metric_scope(plot_frame).items():
        metric_frame = plot_frame[plot_frame["metric"] == metric]
        features = sorted(metric_frame["feature"].unique()) if scope == "feature" else ["all"]
        for population in populations:
            for feature in features:
                for perturbation in PERTURBATION_KINDS:
                    if centroid_distances_only and not (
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
                        plot_frame,
                        metric=metric,
                        feature=feature,
                        population=population,
                        population_color=population_colors[population],
                        perturbation=perturbation,
                        y_limits=y_limits.get((metric, feature)),
                        output_path=output_path,
                        tex_system=tex_system,
                        size_axis=size_axis,
                        vertical_markers=fine_grained,
                    )

    if plots_written == 0:
        raise ValueError(
            f"No plots could be generated from stage 07 reports under "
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
        tex_system=args.tex_system,
        size_axis=args.size_axis,
        fine_grained=args.fine_grained,
        centroid_distances_only=args.centroid_distances_only,
    )
    print(output_dir)


if __name__ == "__main__":
    main()
