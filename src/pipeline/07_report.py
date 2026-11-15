from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    from .common import LOGGER, add_logging_arguments, configure_stage_logging
    from . import metrics as metrics_stage
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline import metrics as metrics_stage
    from common import LOGGER, add_logging_arguments, configure_stage_logging
from scipy.stats import ks_2samp, rankdata, wilcoxon


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METRICS_ROOT = PROJECT_ROOT / "data" / "06_metrics"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "07_report"

METRIC_SPECS = (
    {
        "name": "explained_variance_ratios",
        "label": "Explained variance ratios",
        "kind": "multivariate",
        "source": "single_result_metrics.explained_variance.records",
        "value_column": "explained_variance_ratio",
        "group_column": "pc",
    },
    {
        "name": "pcs_to_explain",
        "label": "PCs to explain variance threshold",
        "kind": "scalar",
        "source": "single_result_metrics.eigenvalues.pcs_to_explain",
    },
    {
        "name": "principal_angle_smallest",
        "label": "Smallest principal angle",
        "kind": "scalar",
        "source": "comparison_metrics.principal_angles.records",
        "value_column": "angle_radians",
        "reducer": "min",
    },
    {
        "name": "principal_angle_average",
        "label": "Average principal angle",
        "kind": "scalar",
        "source": "comparison_metrics.principal_angles.records",
        "value_column": "angle_radians",
        "reducer": "mean",
    },
    {
        "name": "principal_angle_largest",
        "label": "Largest principal angle",
        "kind": "scalar",
        "source": "comparison_metrics.principal_angles.records",
        "value_column": "angle_radians",
        "reducer": "max",
    },
    {
        "name": "centroid_distances",
        "label": "Distance of projection to pop centroids",
        "kind": "scalar",
        "source": "single_result_metrics.centroid_distances.records",
        "value_column": "distance",
    },
    {
        "name": "pairwise_centroid_euclidean",
        "label": "Pairwise population centroid Euclidean distance",
        "kind": "grouped_scalar",
        "source": "single_result_metrics.reference_centroid_distances.records",
        "value_column": "euclidean",
        "group_column": ("pop1", "pop2"),
    },
    {
        "name": "pairwise_centroid_weighted_euclidean",
        "label": "Pairwise population centroid weighted Euclidean distance",
        "kind": "grouped_scalar",
        "source": "single_result_metrics.reference_centroid_distances.records",
        "value_column": "weighted_euclidean",
        "group_column": ("pop1", "pop2"),
    },
    {
        "name": "pairwise_centroid_euclidean_pc2",
        "label": "Pairwise population centroid Euclidean distance (PC1-PC2)",
        "kind": "grouped_scalar",
        "source": "single_result_metrics.reference_centroid_distances_pc2.records",
        "value_column": "euclidean",
        "group_column": ("pop1", "pop2"),
    },
    {
        "name": "pairwise_centroid_weighted_euclidean_pc2",
        "label": "Pairwise population centroid weighted Euclidean distance (PC1-PC2)",
        "kind": "grouped_scalar",
        "source": "single_result_metrics.reference_centroid_distances_pc2.records",
        "value_column": "weighted_euclidean",
        "group_column": ("pop1", "pop2"),
    },
    {
        "name": "population_difference_scores",
        "label": "Pairwise population difference scores",
        "kind": "grouped_scalar",
        "source": "single_result_metrics.popdifference.records",
        "value_column": "chisq",
        "group_column": ("pop1", "pop2"),
    },
    {
        "name": "projected_mahalanobis_distance",
        "label": "Projected-sample Mahalanobis distance (PC1-PC2)",
        "kind": "grouped_scalar",
        "source": "single_result_metrics.projected_sample_distances.population_summary.records",
        "value_column": "mean_mahalanobis_distance",
        "group_column": "population",
    },
    {
        "name": "projection_assignment_accuracy",
        "label": "Projection source-population accuracy (PC1-PC2)",
        "kind": "grouped_scalar",
        "source": "single_result_metrics.projected_sample_distances.population_summary.records",
        "value_column": "source_population_nearest_accuracy",
        "group_column": "population",
    },
    {
        "name": "projection_distance_margin",
        "label": "Projection Mahalanobis distance margin (PC1-PC2)",
        "kind": "grouped_scalar",
        "source": "single_result_metrics.projected_sample_distances.population_summary.records",
        "value_column": "mean_distance_margin",
        "group_column": "population",
    },
    {
        "name": "projected_euclidean_distance",
        "label": "Projected-sample Euclidean distance (PC1-PC2)",
        "kind": "grouped_scalar",
        "source": "single_result_metrics.projected_sample_distances_euclidean.population_summary.records",
        "value_column": "mean_euclidean_distance",
        "group_column": "population",
    },
    {
        "name": "projection_euclidean_assignment_accuracy",
        "label": "Projection Euclidean source-population accuracy (PC1-PC2)",
        "kind": "grouped_scalar",
        "source": "single_result_metrics.projected_sample_distances_euclidean.population_summary.records",
        "value_column": "source_population_nearest_accuracy",
        "group_column": "population",
    },
    {
        "name": "projection_euclidean_distance_margin",
        "label": "Projection Euclidean distance margin (PC1-PC2)",
        "kind": "grouped_scalar",
        "source": "single_result_metrics.projected_sample_distances_euclidean.population_summary.records",
        "value_column": "mean_distance_margin",
        "group_column": "population",
    },
    {
        "name": "projected_weighted_euclidean_distance",
        "label": "Projected-sample Weighted Euclidean distance (PC1-PC2)",
        "kind": "grouped_scalar",
        "source": "single_result_metrics.projected_sample_distances_weighted_euclidean.population_summary.records",
        "value_column": "mean_weighted_euclidean_distance",
        "group_column": "population",
    },
    {
        "name": "projection_weighted_euclidean_assignment_accuracy",
        "label": "Projection Weighted Euclidean source-population accuracy (PC1-PC2)",
        "kind": "grouped_scalar",
        "source": "single_result_metrics.projected_sample_distances_weighted_euclidean.population_summary.records",
        "value_column": "source_population_nearest_accuracy",
        "group_column": "population",
    },
    {
        "name": "projection_weighted_euclidean_distance_margin",
        "label": "Projection Weighted Euclidean distance margin (PC1-PC2)",
        "kind": "grouped_scalar",
        "source": "single_result_metrics.projected_sample_distances_weighted_euclidean.population_summary.records",
        "value_column": "mean_distance_margin",
        "group_column": "population",
    },
)


@dataclass(frozen=True)
class ScenarioMetrics:
    scenario: str
    replicate_frames: dict[str, pd.DataFrame]
    original_frames: dict[str, pd.DataFrame] = field(default_factory=dict)


def load_json(path: str | Path) -> dict:
    text = Path(path).read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Corrupt or empty JSON file ({len(text)} bytes), delete it and rerun the metrics stage: {path}"
        ) from error


def resolve_aggregate_path(
    scenario: str,
    *,
    metrics_root: str | Path = DEFAULT_METRICS_ROOT,
    perturbation: str = "unperturbed",
    timestamp: str | None = None,
) -> Path:
    path = Path(metrics_root) / scenario / perturbation
    if timestamp:
        path /= timestamp
    return path / "aggregate_metrics.json"


def discover_scenarios(metrics_root: str | Path, timestamp: str | None = None) -> list[str]:
    root = Path(metrics_root)
    if not root.exists():
        return []
    scenarios = []
    for scenario_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        aggregate_path = scenario_dir / "unperturbed"
        if timestamp:
            aggregate_path /= timestamp
        aggregate_path /= "aggregate_metrics.json"
        if aggregate_path.exists():
            scenarios.append(scenario_dir.name)
    return scenarios


def extract_nested(source: dict, path: str) -> object | None:
    value: object = source
    for part in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def metric_source(metrics: dict, spec: dict) -> object | None:
    source = extract_nested(metrics, spec["source"])
    sources = {
        "single_result_metrics.reference_centroid_distances.records": "reference_centroid_distances",
        "single_result_metrics.reference_centroid_distances_pc2.records": "reference_centroid_distances_pc2",
    }
    key = sources.get(spec["source"])
    if source is not None or key is None:
        return source
    centroids = extract_nested(metrics, "single_result_metrics.population_centroids.records")
    if not isinstance(centroids, list) or not centroids:
        return None
    eigenvalues = extract_nested(metrics, "single_result_metrics.eigenvalues.reported_eigenvalues")
    if not isinstance(eigenvalues, list):
        raise ValueError("Saved centroid records require eigenvalues to recover pairwise distances.")
    frame = pd.DataFrame(centroids)
    if key == "reference_centroid_distances_pc2":
        if not {"PC1", "PC2"}.issubset(frame.columns) or len(eigenvalues) < 2:
            LOGGER.warning("Cannot recover PC1-PC2 centroid distances: saved coordinates or eigenvalues are missing.")
            metrics["single_result_metrics"][key] = {"records": []}
            return []
        frame = frame[["population", "PC1", "PC2"]]
        pc_count = 2
    else:
        pc_count = extract_nested(metrics, "parameters.pc_count")
        if not isinstance(pc_count, int):
            pc_count = len([column for column in frame.columns if column.startswith("PC")])
    records = metrics_stage.dataframe_records(
        metrics_stage.compute_reference_centroid_distances(frame, eigenvalues, pc_count)
    )
    metrics["single_result_metrics"][key] = {"records": records}
    return records


def aggregate_record_frames(records: list[dict], *, value_column: str, group_column) -> pd.DataFrame:
    frame = pd.DataFrame(records)
    if frame.empty or value_column not in frame:
        return pd.DataFrame(columns=["feature", "value"])

    frame = frame.copy()
    frame[value_column] = pd.to_numeric(frame[value_column], errors="coerce")
    if isinstance(group_column, tuple):
        if any(column not in frame for column in group_column):
            return pd.DataFrame(columns=["feature", "value"])
        frame["feature"] = frame.loc[:, list(group_column)].astype(str).agg(" | ".join, axis=1)
    else:
        if group_column not in frame:
            return pd.DataFrame(columns=["feature", "value"])
        frame["feature"] = frame[group_column].astype(str)

    frame = frame.dropna(subset=[value_column, "feature"])
    return frame[["feature", value_column]].rename(columns={value_column: "value"})


def _load_replicate_metrics(path: str | Path, cache: dict[Path, dict] | None) -> dict:
    path = Path(path)
    if cache is None:
        return load_json(path)
    if path not in cache:
        cache[path] = load_json(path)
    return cache[path]


def extract_metric_frame(payload: dict, spec: dict, cache: dict[Path, dict] | None = None) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for replicate in payload.get("summary", {}).get("replicates", []):
        metrics_path = replicate.get("metrics_path")
        if not metrics_path or not Path(metrics_path).exists():
            continue
        metrics = _load_replicate_metrics(metrics_path, cache)
        source = metric_source(metrics, spec)
        if isinstance(source, dict) and "records" in source:
            source = source["records"]
        if not isinstance(source, list):
            continue
        frame = aggregate_record_frames(
            source,
            value_column=spec["value_column"],
            group_column=spec["group_column"],
        )
        if frame.empty:
            continue
        frame["replicate_name"] = replicate.get("replicate_name")
        rows.append(frame)

    if not rows:
        return pd.DataFrame(columns=["replicate_name", "feature", "value"])
    return pd.concat(rows, ignore_index=True)


def extract_scalar_frame(payload: dict, spec: dict, cache: dict[Path, dict] | None = None) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for replicate in payload.get("summary", {}).get("replicates", []):
        metrics_path = replicate.get("metrics_path")
        if not metrics_path or not Path(metrics_path).exists():
            continue
        metrics = _load_replicate_metrics(metrics_path, cache)
        value = extract_nested(metrics, spec["source"])
        if isinstance(value, list) and spec.get("value_column"):
            values = pd.to_numeric(
                pd.DataFrame(value).get(spec["value_column"]),
                errors="coerce",
            ).dropna()
            if values.empty:
                continue
            reducer = spec.get("reducer", "mean")
            value = float(getattr(values, reducer)())
        if value is None:
            continue
        numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.isna(numeric):
            continue
        rows.append({"replicate_name": replicate.get("replicate_name"), "value": float(numeric)})

    if not rows:
        return pd.DataFrame(columns=["replicate_name", "value"])
    return pd.DataFrame(rows)


def extract_grouped_scalar_frame(payload: dict, spec: dict, cache: dict[Path, dict] | None = None) -> pd.DataFrame:
    """Extract one grouped scalar summary per resample."""

    rows: list[dict[str, object]] = []
    for replicate in payload.get("summary", {}).get("replicates", []):
        metrics_path = replicate.get("metrics_path")
        if not metrics_path or not Path(metrics_path).exists():
            continue
        metrics = _load_replicate_metrics(metrics_path, cache)
        source = metric_source(metrics, spec)
        if isinstance(source, dict) and "records" in source:
            source = source["records"]
        if not isinstance(source, list):
            continue
        frame = pd.DataFrame(source)
        group_column = spec["group_column"]
        value_column = spec["value_column"]
        group_columns = group_column if isinstance(group_column, tuple) else (group_column,)
        if frame.empty or any(column not in frame for column in group_columns) or value_column not in frame:
            continue
        frame[value_column] = pd.to_numeric(frame[value_column], errors="coerce")
        frame = frame.dropna(subset=[value_column, *group_columns])
        rows.extend(
            {
                "replicate_name": replicate.get("replicate_name"),
                "feature": " | ".join(sorted(str(row[column]) for column in group_columns)),
                "value": float(row[value_column]),
            }
            for _, row in frame.iterrows()
        )
    return pd.DataFrame(rows, columns=["replicate_name", "feature", "value"])


def load_scenario_metrics(
    scenario: str,
    *,
    metrics_root: str | Path = DEFAULT_METRICS_ROOT,
    perturbation: str = "unperturbed",
    timestamp: str | None = None,
) -> ScenarioMetrics:
    aggregate_path = resolve_aggregate_path(
        scenario,
        metrics_root=metrics_root,
        perturbation=perturbation,
        timestamp=timestamp,
    )
    if not aggregate_path.exists():
        raise ValueError(f"Missing aggregate metrics for scenario '{scenario}': {aggregate_path}")
    payload = load_json(aggregate_path)
    cache: dict[Path, dict] = {}
    replicate_frames = {
        spec["name"]: (
            extract_scalar_frame(payload, spec, cache)
            if spec["kind"] == "scalar"
            else extract_grouped_scalar_frame(payload, spec, cache)
            if spec["kind"] == "grouped_scalar"
            else extract_metric_frame(payload, spec, cache)
        )
        for spec in METRIC_SPECS
    }
    original_frames: dict[str, pd.DataFrame] = {}
    original_path = payload.get("original_metrics_path") or payload.get("summary", {}).get("original_metrics_path")
    original_metrics = load_json(original_path) if original_path and Path(original_path).exists() else payload.get("original_metrics")
    if isinstance(original_metrics, dict):
        for spec in METRIC_SPECS:
            source = metric_source(original_metrics, spec)
            if isinstance(source, dict) and "records" in source:
                source = source["records"]
            if not isinstance(source, list):
                continue
            if spec["kind"] == "scalar":
                column = spec.get("value_column")
                values = pd.to_numeric(
                    pd.DataFrame(source).get(column) if column else pd.Series(dtype=float),
                    errors="coerce",
                ).dropna()
                if not values.empty:
                    reducer = spec.get("reducer", "mean")
                    original_frames[spec["name"]] = pd.DataFrame(
                        {
                            "replicate_name": ["__original__"],
                            "value": [float(getattr(values, reducer)())],
                        }
                    )
            else:
                frame = aggregate_record_frames(
                    source,
                    value_column=spec["value_column"],
                    group_column=spec["group_column"],
                )
                if not frame.empty:
                    original_frames[spec["name"]] = frame
    return ScenarioMetrics(
        scenario=scenario,
        replicate_frames=replicate_frames,
        original_frames=original_frames,
    )


def summarize_distribution(frame: pd.DataFrame) -> dict[str, float | int | None]:
    values = pd.to_numeric(frame.get("value"), errors="coerce").dropna() if not frame.empty else pd.Series(dtype=float)
    if values.empty:
        return {"n": 0, "mean": None, "sd": None, "median": None, "q025": None, "q975": None}
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "median": float(values.median()),
        "q025": float(values.quantile(0.025)),
        "q975": float(values.quantile(0.975)),
    }


def scalar_empirical_comparison(scenario_values: np.ndarray, baseline_values: np.ndarray, *, n_boot: int = 5000, rng: np.random.Generator) -> dict[str, float | int | None]:
    """Compare values from matching resamples with a signed-rank test.

    The arrays are expected to be in replicate order.  Keeping the pairing is
    important here: bootstrap variation shared by both runs is removed by the
    per-replicate difference.
    """

    size = min(scenario_values.size, baseline_values.size)
    if size == 0:
        return {
            "statistic": None,
            "p_value": None,
            "rank_biserial": None,
            "ci_low": None,
            "ci_high": None,
            "n_scenario": int(scenario_values.size),
            "n_baseline": int(baseline_values.size),
            "n_pairs": 0,
        }

    differences = scenario_values[:size] - baseline_values[:size]
    observed = float(np.mean(differences))
    nonzero = differences[differences != 0.0]
    if nonzero.size == 0:
        statistic, p_value = 0.0, 1.0
        rank_biserial = 0.0
    else:
        result = wilcoxon(differences, alternative="two-sided", method="auto")
        statistic, p_value = float(result.statistic), float(result.pvalue)
        ranks = rankdata(np.abs(nonzero))
        rank_biserial = float(np.sum(ranks * np.sign(nonzero)) / np.sum(ranks))
    return {
        "statistic": observed,
        "p_value": p_value,
        "rank_biserial": rank_biserial,
        "ci_low": None,
        "ci_high": None,
        "n_scenario": int(scenario_values.size),
        "n_baseline": int(baseline_values.size),
        "n_pairs": int(size),
        "test_statistic": statistic,
    }


def _paired_frames(
    scenario_frame: pd.DataFrame,
    baseline_frame: pd.DataFrame,
    *,
    feature: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return values aligned by bootstrap replicate (and optionally feature)."""

    left = scenario_frame
    right = baseline_frame
    if feature is not None:
        left = left[left["feature"] == feature]
        right = right[right["feature"] == feature]
    left = left[["replicate_name", "value"]].rename(columns={"value": "scenario"})
    right = right[["replicate_name", "value"]].rename(columns={"value": "baseline"})
    paired = left.merge(right, on="replicate_name", how="inner").dropna()
    return (
        paired["scenario"].to_numpy(dtype=float),
        paired["baseline"].to_numpy(dtype=float),
    )


def distribution_empirical_comparison(
    scenario_frame: pd.DataFrame,
    baseline_frame: pd.DataFrame,
    original_frame: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Compare distributions within each resample, then compare those scores.

    Each resample contributes a KS statistic for the perturbed/unperturbed
    pair.  The null baseline is formed by comparing every unperturbed resample
    to the original sample distribution, when it is available.
    """

    scores: list[float] = []
    baseline_scores: list[float] = []
    shared_replicates = sorted(set(scenario_frame["replicate_name"]) & set(baseline_frame["replicate_name"]))
    for replicate in shared_replicates:
        scenario_values = scenario_frame.loc[scenario_frame["replicate_name"] == replicate, "value"].to_numpy(dtype=float)
        baseline_values = baseline_frame.loc[baseline_frame["replicate_name"] == replicate, "value"].to_numpy(dtype=float)
        if scenario_values.size and baseline_values.size:
            scores.append(float(ks_2samp(scenario_values, baseline_values).statistic))
    if original_frame is not None and not original_frame.empty:
        original_values = original_frame["value"].to_numpy(dtype=float)
        for replicate in shared_replicates:
            values = baseline_frame.loc[baseline_frame["replicate_name"] == replicate, "value"].to_numpy(dtype=float)
            if values.size and original_values.size:
                baseline_scores.append(float(ks_2samp(values, original_values).statistic))

    if not scores or not baseline_scores:
        return {
            "statistic": None,
            "p_value": None,
            "n_pairs": 0,
            "comparison_scores": scores,
            "baseline_scores": baseline_scores,
        }

    result = scalar_empirical_comparison(
        np.asarray(scores),
        np.asarray(baseline_scores),
        rng=np.random.default_rng(0),
    )
    return {**result, "comparison_scores": scores, "baseline_scores": baseline_scores}


def multivariate_empirical_comparison(
    scenario_frame: pd.DataFrame,
    baseline_frame: pd.DataFrame,
    *,
    n_boot: int = 5000,
    rng: np.random.Generator,
) -> dict[str, object]:
    scenario_pivot = scenario_frame.pivot_table(index="replicate_name", columns="feature", values="value", aggfunc="mean")
    baseline_pivot = baseline_frame.pivot_table(index="replicate_name", columns="feature", values="value", aggfunc="mean")
    shared_features = [feature for feature in baseline_pivot.columns if feature in scenario_pivot.columns]
    if not shared_features:
        return {
            "statistic": None,
            "p_value": None,
            "ci_low": None,
            "ci_high": None,
            "n_scenario": int(scenario_pivot.shape[0]),
            "n_baseline": int(baseline_pivot.shape[0]),
        }

    scenario_mat = scenario_pivot.reindex(columns=shared_features).dropna(axis=0, how="any").to_numpy(dtype=float)
    baseline_mat = baseline_pivot.reindex(columns=shared_features).dropna(axis=0, how="any").to_numpy(dtype=float)
    if scenario_mat.size == 0 or baseline_mat.size == 0:
        return {
            "statistic": None,
            "p_value": None,
            "ci_low": None,
            "ci_high": None,
            "n_scenario": int(scenario_mat.shape[0]),
            "n_baseline": int(baseline_mat.shape[0]),
        }

    observed = scenario_mat.mean(axis=0) - baseline_mat.mean(axis=0)
    observed_norm = float(np.linalg.norm(observed))
    boot_norms = np.empty(n_boot, dtype=float)
    boot_means = np.empty((n_boot, observed.shape[0]), dtype=float)
    for i in range(n_boot):
        s_idx = rng.choice(scenario_mat.shape[0], size=scenario_mat.shape[0], replace=True)
        b_idx = rng.choice(baseline_mat.shape[0], size=baseline_mat.shape[0], replace=True)
        diff = scenario_mat[s_idx].mean(axis=0) - baseline_mat[b_idx].mean(axis=0)
        boot_means[i] = diff
        boot_norms[i] = np.linalg.norm(diff)

    p_value = float((boot_norms >= observed_norm).mean())
    norms_ci = np.quantile(boot_norms, [0.025, 0.975])
    mean_ci_low = np.quantile(boot_means, 0.025, axis=0)
    mean_ci_high = np.quantile(boot_means, 0.975, axis=0)
    return {
        "statistic": observed_norm,
        "p_value": p_value,
        "ci_low": float(norms_ci[0]),
        "ci_high": float(norms_ci[1]),
        "mean_diff": observed.tolist(),
        "mean_ci_low": mean_ci_low.tolist(),
        "mean_ci_high": mean_ci_high.tolist(),
        "n_scenario": int(scenario_mat.shape[0]),
        "n_baseline": int(baseline_mat.shape[0]),
        "feature_count": int(len(shared_features)),
    }


def build_distribution_table(scenarios: Iterable[ScenarioMetrics]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for scenario in scenarios:
        for spec in METRIC_SPECS:
            summary = summarize_distribution(scenario.replicate_frames[spec["name"]])
            rows.append(
                {
                    "scenario": scenario.scenario,
                    "metric": spec["label"],
                    "kind": spec["kind"],
                    **summary,
                }
            )
    return pd.DataFrame(rows)


def compare_to_baseline(
    baseline: ScenarioMetrics,
    scenarios: Iterable[ScenarioMetrics],
    *,
    seed: int = 1,
    n_boot: int = 5000,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(seed)
    for scenario in scenarios:
        if scenario is baseline:
            continue
        for spec in METRIC_SPECS:
            baseline_frame = baseline.replicate_frames[spec["name"]]
            scenario_frame = scenario.replicate_frames[spec["name"]]
            if spec["kind"] == "scalar":
                scenario_values, baseline_values = _paired_frames(scenario_frame, baseline_frame)
                result = scalar_empirical_comparison(scenario_values, baseline_values, n_boot=n_boot, rng=rng)
                rows.append(
                    {
                        "scenario": scenario.scenario,
                        "baseline": baseline.scenario,
                        "metric": spec["label"],
                        "kind": spec["kind"],
                        "test": "paired Wilcoxon signed-rank test",
                        **result,
                    }
                )
            elif spec["kind"] == "grouped_scalar":
                features = sorted(
                    set(scenario_frame["feature"]) & set(baseline_frame["feature"])
                )
                for feature in features:
                    scenario_values, baseline_values = _paired_frames(
                        scenario_frame,
                        baseline_frame,
                        feature=feature,
                    )
                    result = scalar_empirical_comparison(
                        scenario_values,
                        baseline_values,
                        n_boot=n_boot,
                        rng=rng,
                    )
                    rows.append(
                        {
                            "scenario": scenario.scenario,
                            "baseline": baseline.scenario,
                            "metric": spec["label"],
                            "kind": spec["kind"],
                            "feature": feature,
                            "test": "paired Wilcoxon signed-rank test",
                            **result,
                        }
                    )
            else:
                original_frame = scenario.original_frames.get(spec["name"])
                if original_frame is None:
                    original_frame = baseline.original_frames.get(spec["name"])
                result = distribution_empirical_comparison(
                    scenario_frame,
                    baseline_frame,
                    original_frame,
                )
                rows.append(
                    {
                        "scenario": scenario.scenario,
                        "baseline": baseline.scenario,
                        "metric": spec["label"],
                        "kind": spec["kind"],
                        "test": "paired per-resample KS statistic with Wilcoxon signed-rank test",
                        **result,
                    }
                )
    return pd.DataFrame(rows)


def build_population_projection_table(
    baseline: ScenarioMetrics,
    scenarios: Iterable[ScenarioMetrics],
    comparison_table: pd.DataFrame,
) -> pd.DataFrame:
    """Build a compact table of population-level projection results."""

    projection_names = {
        "projected_mahalanobis_distance",
        "projection_assignment_accuracy",
        "projection_distance_margin",
        "projected_euclidean_distance",
        "projection_euclidean_assignment_accuracy",
        "projection_euclidean_distance_margin",
        "projected_weighted_euclidean_distance",
        "projection_weighted_euclidean_assignment_accuracy",
        "projection_weighted_euclidean_distance_margin",
    }
    rows: list[dict[str, object]] = []
    for scenario in scenarios:
        if scenario is baseline:
            continue
        for spec in METRIC_SPECS:
            if spec["name"] not in projection_names:
                continue
            scenario_frame = scenario.replicate_frames[spec["name"]]
            baseline_frame = baseline.replicate_frames[spec["name"]]
            for population in sorted(
                set(scenario_frame["feature"]) & set(baseline_frame["feature"])
            ):
                scenario_values, baseline_values = _paired_frames(
                    scenario_frame,
                    baseline_frame,
                    feature=population,
                )
                if comparison_table.empty or "feature" not in comparison_table:
                    match = pd.DataFrame()
                else:
                    match = comparison_table[
                        (comparison_table["scenario"] == scenario.scenario)
                        & (comparison_table["metric"] == spec["label"])
                        & (comparison_table["feature"] == population)
                    ]
                result = match.iloc[0].to_dict() if not match.empty else {}
                rows.append(
                    {
                        "scenario": scenario.scenario,
                        "baseline": baseline.scenario,
                        "population": population,
                        "metric": spec["label"],
                        "n_pairs": int(min(scenario_values.size, baseline_values.size)),
                        "baseline_mean": float(np.mean(baseline_values)) if baseline_values.size else None,
                        "scenario_mean": float(np.mean(scenario_values)) if scenario_values.size else None,
                        "mean_difference": result.get("statistic"),
                        "wilcoxon_statistic": result.get("test_statistic"),
                        "p_value": result.get("p_value"),
                        "rank_biserial": result.get("rank_biserial"),
                    }
                )
    return pd.DataFrame(rows)


def build_metric_summary_table(
    scenarios: Iterable[ScenarioMetrics],
    baseline: ScenarioMetrics,
    comparison_table: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize every configured metric at its natural feature resolution."""

    comparison_lookup: dict[tuple[str, str, str | None], dict[str, object]] = {}
    if not comparison_table.empty:
        for row in comparison_table.to_dict(orient="records"):
            feature = row.get("feature")
            comparison_lookup[
                (str(row["scenario"]), str(row["metric"]), None if pd.isna(feature) else feature)
            ] = row

    rows: list[dict[str, object]] = []
    for scenario in scenarios:
        for spec in METRIC_SPECS:
            frame = scenario.replicate_frames[spec["name"]]
            has_features = "feature" in frame.columns
            groups = (
                sorted(frame["feature"].dropna().unique())
                if has_features
                else [None]
            )
            if not groups:
                groups = [None]
            for feature in groups:
                values = (
                    frame.loc[frame["feature"] == feature, "value"]
                    if feature is not None
                    else frame["value"]
                )
                values = pd.to_numeric(values, errors="coerce").dropna()
                comparison = (
                    comparison_lookup.get((scenario.scenario, spec["label"], feature), {})
                    if scenario is not baseline else {}
                )
                rows.append(
                    {
                        "scenario": scenario.scenario,
                        "baseline": baseline.scenario,
                        "condition": "baseline" if scenario is baseline else "perturbed",
                        "metric": spec["label"],
                        "feature": feature,
                        "kind": spec["kind"],
                        "n_resamples": int(values.size),
                        "mean": float(values.mean()) if not values.empty else None,
                        "sd": float(values.std(ddof=1)) if values.size > 1 else (
                            0.0 if values.size == 1 else None
                        ),
                        "median": float(values.median()) if not values.empty else None,
                        "q025": float(values.quantile(0.025)) if not values.empty else None,
                        "q975": float(values.quantile(0.975)) if not values.empty else None,
                        "paired_n": comparison.get("n_pairs"),
                        "mean_difference_vs_baseline": comparison.get("statistic"),
                        "wilcoxon_statistic": comparison.get("test_statistic"),
                        "p_value": comparison.get("p_value"),
                        "rank_biserial": comparison.get("rank_biserial"),
                    }
                )
    return pd.DataFrame(rows)


def write_table(frame: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False)
    return path


def build_report(
    *,
    baseline_scenario: str,
    scenarios: list[str] | None = None,
    metrics_root: str | Path = DEFAULT_METRICS_ROOT,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    perturbation: str = "unperturbed",
    n_boot: int = 5000,
    timestamp: str | None = None,
) -> Path:
    started = time.perf_counter()
    LOGGER.info("Building report for %s (%s)", baseline_scenario, perturbation)
    if scenarios is None:
        scenarios = discover_scenarios(metrics_root, timestamp=timestamp)
    if baseline_scenario not in scenarios:
        scenarios = [baseline_scenario, *[scenario for scenario in scenarios if scenario != baseline_scenario]]

    baseline = load_scenario_metrics(
        baseline_scenario,
        metrics_root=metrics_root,
        perturbation="unperturbed",
        timestamp=timestamp,
    )
    LOGGER.info("Loaded baseline metrics; loading comparison metrics")
    loaded = [baseline]
    loaded.extend(
        load_scenario_metrics(
            scenario,
            metrics_root=metrics_root,
            perturbation=perturbation,
            timestamp=timestamp,
        )
        for scenario in scenarios
        if scenario != baseline_scenario or perturbation != "unperturbed"
    )

    output_dir = Path(output_root) / baseline_scenario / perturbation
    if timestamp:
        output_dir /= timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    distribution_table = build_distribution_table(loaded)
    LOGGER.info("Comparing replicate metrics against baseline")
    comparison_table = compare_to_baseline(baseline, loaded, n_boot=n_boot)
    LOGGER.info("Summarizing population projections and metric results")
    projection_table = build_population_projection_table(
        baseline,
        loaded,
        comparison_table,
    )
    metric_summary_table = build_metric_summary_table(
        loaded,
        baseline,
        comparison_table,
    )
    payload = {
        "baseline_scenario": baseline_scenario,
        "scenarios": scenarios,
        "n_boot": n_boot,
        "distribution_table": distribution_table.to_dict(orient="records"),
        "comparison_table": comparison_table.to_dict(orient="records"),
        "population_projection_table": projection_table.to_dict(orient="records"),
        "metric_summary_table": metric_summary_table.to_dict(orient="records"),
    }

    (output_dir / "report.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_table(distribution_table, output_dir / "distribution_summary.tsv")
    write_table(comparison_table, output_dir / "baseline_comparison.tsv")
    write_table(projection_table, output_dir / "population_projection_summary.tsv")
    write_table(metric_summary_table, output_dir / "metric_summary.tsv")
    LOGGER.info("Report complete in %.1fs: %s", time.perf_counter() - started, output_dir)
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate replicate metrics and compare scenarios against a baseline with bootstrap inference."
    )
    parser.add_argument("--baseline-scenario", required=True, help="Scenario name used as the baseline reference.")
    parser.add_argument(
        "--scenario",
        action="append",
        dest="scenarios",
        help="Scenario to include in the report. Repeat to compare multiple scenarios. Omit to scan the resample root.",
    )
    parser.add_argument("--metrics-root", default=str(DEFAULT_METRICS_ROOT), help="Root directory containing 06_metrics outputs.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Directory where report tables should be written.")
    parser.add_argument("--perturbation", default="unperturbed", help="Perturbation directory to read.")
    parser.add_argument("--n-boot", type=int, default=5000, help="Bootstrap replicates used for comparisons.")
    parser.add_argument("--timestamp", help="Run timestamp used for metrics and report output")
    add_logging_arguments(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_stage_logging(
        "07_report",
        args.baseline_scenario,
        args.output_root,
        log_file=args.log_file,
        no_color=args.no_color,
    )
    output_dir = build_report(
        baseline_scenario=args.baseline_scenario,
        scenarios=args.scenarios,
        metrics_root=args.metrics_root,
        output_root=args.output_root,
        perturbation=args.perturbation,
        n_boot=args.n_boot,
        timestamp=args.timestamp,
    )
    print(output_dir)


if __name__ == "__main__":
    main()
