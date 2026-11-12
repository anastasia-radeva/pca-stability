from __future__ import annotations

import argparse
import json
import re
import random
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

try:
    from .common import LOGGER, add_logging_arguments, configure_stage_logging, parse_evec
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline.common import LOGGER, add_logging_arguments, configure_stage_logging, parse_evec


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PCA_ROOT = PROJECT_ROOT / "data" / "05_pca"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "06_metrics"
PROJECTED_SUFFIX = "_holdout"
PROJECTION_PC_COUNT = 2
ALTERNATIVE_DISTANCE_METHODS = ("euclidean", "weighted_euclidean")

# helper
def dataframe_records(frame: pd.DataFrame) -> list[dict]:
    """Convert a DataFrame into plain JSON-serializable records."""

    if frame.empty:
        return []
    return json.loads(frame.to_json(orient="records"))

def parse_tracy_widom(log_path: str | Path, alpha: float = 0.05) -> pd.DataFrame:
    """Extract Patterson-style Tracy-Widom statistics from the smartpca log."""

    rows: list[dict[str, float | int | str | bool]] = []
    in_section = False
    pattern = re.compile(
        r"^\s*(\d+)\s+([0-9Ee+\-.]+)\s+(\S+)\s+([0-9Ee+\-.]+|NA)\s+([0-9Ee+\-.]+|NA)\s+([0-9Ee+\-.]+|NA)"
    )

    for line in Path(log_path).read_text().splitlines():
        if line.startswith("## Tracy-Widom statistics"):
            in_section = True
            continue
        if not in_section or line.strip().startswith("#N"):
            continue
        if not line.strip():
            break

        match = pattern.match(line)
        if not match:
            if rows:
                break
            continue

        index, eigenvalue, difference, twstat, pvalue, effect_n = match.groups()

        def maybe_float(value: str):
            return None if value == "NA" else float(value)

        pvalue_float = maybe_float(pvalue)
        rows.append(
            {
                "pc": int(index),
                "eigenvalue": float(eigenvalue),
                "difference": maybe_float(difference),
                "twstat": maybe_float(twstat),
                "p_value": pvalue_float,
                "effective_n": maybe_float(effect_n),
                "significant": pvalue_float is not None and pvalue_float <= alpha,
            }
        )

    return pd.DataFrame(rows)


def parse_popdifference(log_path: str | Path) -> pd.DataFrame:
    """Extract smartpca popdifference statistics from the log."""

    rows: list[dict[str, float | int | str]] = []
    pattern = re.compile(
        r"^popdifference:\s+(\S+)\s+(\S+)\s+([0-9Ee+\-.]+)\s+([0-9Ee+\-.]+)\s+(\d+)\s+(\d+)"
    )

    for line in Path(log_path).read_text().splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        pop1, pop2, chisq, pvalue, size1, size2 = match.groups()
        rows.append(
            {
                "pop1": pop1,
                "pop2": pop2,
                "chisq": float(chisq),
                "p_value": float(pvalue),
                "n_pop1": int(size1),
                "n_pop2": int(size2),
            }
        )

    return pd.DataFrame(rows)


# helper
def pc_columns(frame: pd.DataFrame, pc_count: int) -> list[str]:
    """Return the leading PC column names present in a PCA table."""

    available = [column for column in frame.columns if column.startswith("PC")]
    return available[:pc_count]


# helper
def compute_population_centroids(frame: pd.DataFrame, pc_count: int) -> pd.DataFrame:
    """Compute one centroid per population in PCA space."""

    pc_cols = pc_columns(frame, pc_count)
    if not pc_cols:
        return pd.DataFrame(columns=["population", "sample_count", *pc_cols])

    rows: list[dict[str, float | int | str]] = []
    for population, group in frame.groupby("population", sort=True):
        coordinates = group[pc_cols].to_numpy(dtype=float)
        centroid = coordinates.mean(axis=0)
        row: dict[str, float | int | str] = {
            "population": str(population),
            "sample_count": int(len(group)),
        }
        for index, column in enumerate(pc_cols):
            row[column] = float(centroid[index])
        rows.append(row)
    return pd.DataFrame(rows)


def compute_centroid_distances (centroids: pd.DataFrame, pc_count: int) -> pd.DataFrame:
    """Compute pairwise Euclidean distances between population centroids."""

    pc_cols = pc_columns(centroids, pc_count)
    rows: list[dict[str, float | str]] = []
    for left_index, right_index in combinations(range(len(centroids)), 2):
        left = centroids.iloc[left_index]
        right = centroids.iloc[right_index]
        left_vector = left[pc_cols].to_numpy(dtype=float)
        right_vector = right[pc_cols].to_numpy(dtype=float)
        rows.append(
            {
                "pop1": str(left["population"]),
                "pop2": str(right["population"]),
                "distance": float(np.linalg.norm(left_vector - right_vector)),
            }
        )

    return pd.DataFrame(rows, columns=["pop1", "pop2", "distance"])


def compute_reference_centroid_distances(
    centroids: pd.DataFrame, eigenvalues: list[float] | np.ndarray, pc_count: int
) -> pd.DataFrame:
    """Compute Euclidean and variance-weighted distances between fitted populations."""

    columns = ["pop1", "pop2", "euclidean", "weighted_euclidean"]
    if centroids.empty:
        return pd.DataFrame(columns=columns)
    if "population" not in centroids:
        raise ValueError("Population centroid records must contain population labels.")
    reference = centroids[
        ~centroids["population"].astype(str).map(lambda value: split_projected_population(value)[1])
    ]
    if len(reference) < 2:
        return pd.DataFrame(columns=columns)
    pc_cols = pc_columns(reference, pc_count)
    if not pc_cols:
        raise ValueError("Population centroids do not contain PC coordinates.")
    leading = np.asarray(eigenvalues[:len(pc_cols)], dtype=float)
    if len(leading) != len(pc_cols) or not np.isfinite(leading).all() or (leading < 0).any() or leading.sum() <= 0:
        raise ValueError("Valid non-negative eigenvalues with positive sum are required for centroid distances.")
    weights = leading / leading.sum()
    coordinates = reference[pc_cols].to_numpy(dtype=float)
    if not np.isfinite(coordinates).all():
        raise ValueError("Population centroid coordinates must be finite.")
    left, right = np.triu_indices(len(reference), k=1)
    delta = coordinates[left] - coordinates[right]
    populations = reference["population"].astype(str).to_numpy()
    return pd.DataFrame({
        "pop1": populations[left],
        "pop2": populations[right],
        "euclidean": np.linalg.norm(delta, axis=1),
        "weighted_euclidean": np.sqrt(np.sum(weights * delta ** 2, axis=1)),
    }, columns=columns)

# helper
def split_projected_population(population: str, suffix: str = PROJECTED_SUFFIX) -> tuple[str, bool]:
    """Return the original population name and whether the row is projected."""

    if population.endswith(suffix):
        return population[: -len(suffix)], True
    if suffix != "_projected" and population.endswith("_projected"):
        return population[: -len("_projected")], True
    return population, False


def compute_projected_sample_distances(
    frame: pd.DataFrame,
    *,
    suffix: str = PROJECTED_SUFFIX,
    method: str = "mahalanobis",
    eigenvalues: np.ndarray | None = None,
) -> pd.DataFrame:
    """Measure projected samples with distances in PC1-PC2.

    `method` is "mahalanobis" (per-population covariance), "euclidean", or
    "weighted_euclidean" (squared PC differences weighted by each PC's share of
    the variance explained by the PCs used, which needs `eigenvalues`).

    smartpca projects samples whose population labels are absent from the poplist.
    The covariance for each centroid is estimated from non-held-out samples only.
    The empirical covariance uses only non-held-out reference samples.
    """

    pc_cols = [f"PC{index}" for index in range(1, PROJECTION_PC_COUNT + 1)]
    if any(column not in frame.columns for column in pc_cols):
        return pd.DataFrame()

    annotated = frame.copy()
    split = annotated["population"].astype(str).map(lambda value: split_projected_population(value, suffix=suffix))
    annotated["source_population"] = [item[0] for item in split]
    annotated["is_projected"] = [item[1] for item in split]

    reference = annotated.loc[~annotated["is_projected"]].copy()
    projected = annotated.loc[annotated["is_projected"]].copy()
    if reference.empty or projected.empty:
        return pd.DataFrame()

    reference_groups = {
        str(population): group[pc_cols].to_numpy(dtype=float)
        for population, group in reference.groupby("population", sort=True)
    }
    if method == "weighted_euclidean":
        if eigenvalues is None or len(eigenvalues) < PROJECTION_PC_COUNT:
            raise ValueError("weighted_euclidean distances require the eigenvalues.")
        leading = np.asarray(eigenvalues[:PROJECTION_PC_COUNT], dtype=float)
        weights = np.diag(leading / leading.sum())
    elif method == "euclidean":
        weights = np.eye(PROJECTION_PC_COUNT)
    elif method != "mahalanobis":
        raise ValueError(f"Unknown distance method '{method}'.")

    fitted_populations = {}
    for population, values in reference_groups.items():
        if len(values) < 2:
            continue
        if method != "mahalanobis":
            fitted_populations[population] = (values.mean(axis=0), weights)
            continue
        centered = values - values.mean(axis=0)
        covariance = centered.T @ centered / len(values)
        try:
            if np.linalg.matrix_rank(covariance) < covariance.shape[0]:
                raise np.linalg.LinAlgError("rank-deficient covariance")
            precision = np.linalg.inv(covariance)
        except np.linalg.LinAlgError:
            # Happens when a small, bootstrapped reference set has duplicated or collinear
            # points. The Mahalanobis distance is undefined for this resample; downstream
            # stages skip resamples without a value.
            LOGGER.warning(
                "Skipping Mahalanobis distances: the empirical PC1-PC2 covariance of "
                "population '%s' is singular (%d reference samples).",
                population,
                len(values),
            )
            return pd.DataFrame()
        fitted_populations[population] = (values.mean(axis=0), precision)
    if not fitted_populations:
        return pd.DataFrame()

    rows: list[dict[str, float | int | str | bool | None]] = []
    for _, sample in projected.iterrows():
        sample_vector = sample[pc_cols].to_numpy(dtype=float)
        source_population = str(sample["source_population"])
        nearest_population = None
        nearest_distance = None

        distances: list[tuple[str, float]] = []
        for target_population, (centroid_vector, precision) in fitted_populations.items():
            delta = sample_vector - centroid_vector
            distance = float(np.sqrt(max(0.0, delta @ precision @ delta)))
            distances.append((target_population, distance))
            if nearest_distance is None or distance < nearest_distance:
                nearest_population = target_population
                nearest_distance = distance

        for target_population, distance in distances:
            rows.append(
                {
                    "sample_id": str(sample["sample_id"]),
                    "source_population": source_population,
                    "projected_population": str(sample["population"]),
                    "target_population": target_population,
                    "distance_type": "own_population" if target_population == source_population else "reference_population",
                    "distance": distance,
                    "nearest_population": nearest_population,
                    "nearest_distance": nearest_distance,
                    "nearest_is_expected_population": nearest_population == source_population,
                    "distance_margin": (
                        float(
                            next(
                                distance
                                for population, distance in distances
                                if population == source_population
                            )
                            - nearest_distance
                        )
                        if source_population in fitted_populations and nearest_distance is not None
                        else None
                    ),
                    "is_expected_population": target_population == source_population,
                }
            )

    return pd.DataFrame(rows)


def summarise_projected_distances(table: pd.DataFrame, method: str) -> pd.DataFrame:
    """Aggregate projected-sample distances per source population."""

    if table.empty:
        return pd.DataFrame()
    return (
        table.drop_duplicates(["sample_id", "target_population"])
        .loc[lambda frame: frame["target_population"] == frame["source_population"]]
        .groupby("source_population", sort=True)
        .agg(
            projected_sample_count=("sample_id", "nunique"),
            **{
                f"mean_{method}_distance": ("distance", "mean"),
                f"median_{method}_distance": ("distance", "median"),
            },
            source_population_nearest_accuracy=("nearest_is_expected_population", "mean"),
            mean_distance_margin=("distance_margin", "mean"),
        )
        .reset_index()
        .rename(columns={"source_population": "population"})
    )


def require_projection_available(population: str, available: int, requested: int) -> None:
    """Fail early when a projection design asks for more samples than exist."""

    if requested > available:
        raise ValueError(
            f"Population '{population}' has {available} individuals, "
            f"but the projection design requested {requested}."
        )

# helper
def selected_projection_sample_from_index(
    selection_type,
    records: list,
    source_index: int,
    *,
    source: str = "combined",
    sample_id: str | None = None,
    population: str | None = None,
):
    """Build a SelectedSample-compatible projected sample row."""

    record = records[source_index]
    return selection_type(
        source=source,
        source_index=source_index,
        record=record,
        sample_id=sample_id or record.sample_id,
        population=population or record.population,
        original_sample_id=record.sample_id,
    )


def build_same_population_projection_selection(
    grouped_indices: dict[str, list[int]],
    records: list,
    rng: random.Random,
    *,
    selection_type,
    train_count: int = 100,
    projection_count: int = 50,
    projected_suffix: str = "_holdout",
) -> tuple[list, list[str]]:
    """Fit on reference samples and project preprocessing holdout samples."""

    fit_populations = sorted(grouped_indices)
    selections: list = []

    for population in fit_populations:
        indices = list(grouped_indices[population])
        require_projection_available(population, len(indices), train_count)
        for source_index in sorted(rng.sample(indices, k=train_count)):
            record = records[source_index]
            selections.append(
                selection_type(
                    source="combined",
                    source_index=source_index,
                    record=record,
                    sample_id=record.sample_id,
                    population=record.population,
                    original_sample_id=record.sample_id,
                )
            )

    for population in fit_populations:
        projected_indices = [
            index
            for index, record in enumerate(records)
            if split_projected_population(record.population)[1]
            and split_projected_population(record.population)[0] == population
        ]
        require_projection_available(population, len(projected_indices), projection_count)
        for source_index in sorted(rng.sample(projected_indices, k=projection_count)):
            record = records[source_index]
            selections.append(
                selected_projection_sample_from_index(
                    selection_type,
                    records,
                    source_index,
                    sample_id=f"{record.sample_id}{projected_suffix}",
                    population=f"{record.population}{projected_suffix}",
                )
            )

    return selections, fit_populations


def build_distant_population_projection_selection(
    grouped_indices: dict[str, list[int]],
    records: list,
    rng: random.Random,
    *,
    selection_type,
    replicate_index: int,
    train_count: int = 100,
    projection_count: int = 100,
    projected_population: str | None = None,
    projected_suffix: str = "_holdout",
) -> tuple[list, list[str]]:
    """Fit on all but one population and project samples from the held-out population."""

    populations = sorted(grouped_indices)
    if len(populations) < 2:
        raise ValueError("Distant population projection requires at least two populations.")

    if projected_population is None:
        projected_population = populations[(replicate_index - 1) % len(populations)]
    if projected_population not in grouped_indices:
        available = ", ".join(populations)
        raise ValueError(f"Unknown projected_population '{projected_population}'. Available: {available}")

    fit_populations = [population for population in populations if population != projected_population]
    selections: list = []

    for population in fit_populations:
        indices = list(grouped_indices[population])
        require_projection_available(population, len(indices), train_count)
        for source_index in sorted(rng.sample(indices, k=train_count)):
            record = records[source_index]
            selections.append(
                selection_type(
                    source="combined",
                    source_index=source_index,
                    record=record,
                    sample_id=record.sample_id,
                    population=record.population,
                    original_sample_id=record.sample_id,
                )
            )

    heldout_indices = [
        index
        for index, record in enumerate(records)
        if split_projected_population(record.population)[1]
        and split_projected_population(record.population)[0] == projected_population
    ]
    require_projection_available(projected_population, len(heldout_indices), projection_count)
    for source_index in sorted(rng.sample(heldout_indices, k=projection_count)):
        record = records[source_index]
        selections.append(
            selected_projection_sample_from_index(
                selection_type,
                records,
                source_index,
                sample_id=f"{record.sample_id}{projected_suffix}",
                population=f"{record.population}{projected_suffix}",
            )
        )

    return selections, fit_populations

def compute_explained_variance(eigenvalues: np.ndarray, max_pcs: int) -> pd.DataFrame:
    """Compute per-PC explained variance ratios and their cumulative sum."""

    rows: list[dict[str, float | int]] = []
    total_variance = float(eigenvalues.sum()) if eigenvalues.size else 0.0
    cumulative = 0.0
    for pc_index, eigenvalue in enumerate(eigenvalues[:max_pcs], start=1):
        explained_variance_ratio = float(eigenvalue / total_variance) if total_variance > 0 else np.nan
        cumulative += explained_variance_ratio if not np.isnan(explained_variance_ratio) else 0.0
        rows.append(
            {
                "pc": int(pc_index),
                "eigenvalue": float(eigenvalue),
                "explained_variance_ratio": explained_variance_ratio,
                "cumulative_variance_explained": cumulative,
            }
        )
    return pd.DataFrame(rows)


# helper
def cumulative_variance_at_k(explained_variance_frame: pd.DataFrame, k: int) -> float | None:
    """Return cumulative variance explained by the first k PCs."""

    if explained_variance_frame.empty:
        return None
    match = explained_variance_frame.loc[explained_variance_frame["pc"] == k, "cumulative_variance_explained"]
    if match.empty:
        return None
    return float(match.iloc[0])


def pcs_to_explain_count(eigenvalues: np.ndarray, threshold: float = 0.8) -> int:
    """Return the number of leading PCs required to reach `threshold` fraction of total variance.

    - eigenvalues: 1D array of leading eigenvalues (not ratios)
    - threshold: fraction in (0,1]
    """

    if eigenvalues.size == 0:
        return 0
    total = float(eigenvalues.sum())
    if total <= 0:
        return 0
    cumulative = np.cumsum(eigenvalues) / total
    # searchsorted returns the index where threshold should be inserted to maintain order
    idx = int(np.searchsorted(cumulative, threshold, side="left"))
    return idx + 1



def compute_principal_angles(reference_evec: str | Path, comparison_evec: str | Path, pc_count: int) -> pd.DataFrame:
    """Compute principal angles between two PCA subspaces on shared samples.

    smartpca writes sample coordinates rather than SNP loadings, so the cleanest
    comparison available from the output is to restrict to samples present in both
    runs and compare the PC subspaces in that common sample space.
    """

    _, reference_frame = parse_evec(reference_evec)
    _, comparison_frame = parse_evec(comparison_evec)
    merged = reference_frame.merge(
        comparison_frame,
        on="sample_id",
        suffixes=("_reference", "_comparison"),
    )
    if merged.empty:
        raise ValueError("Cannot compute principal angles because the two PCA results share no sample IDs.")

    reference_columns = [f"PC{i}_reference" for i in range(1, pc_count + 1)]
    comparison_columns = [f"PC{i}_comparison" for i in range(1, pc_count + 1)]
    ref_scores = merged[reference_columns].to_numpy(dtype=float)
    cmp_scores = merged[comparison_columns].to_numpy(dtype=float)
    angles = subspace_angles(ref_scores, cmp_scores)
    return pd.DataFrame(
        {
            "pc_index": list(range(1, len(angles) + 1)),
            "angle_radians": angles,
            "angle_degrees": np.degrees(angles),
        }
    )


def summarise_single_result(
    dictionary_name: str,
    *,
    pca_root: str | Path = DEFAULT_PCA_ROOT,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    tw_alpha: float = 0.05,
    pc_count: int = 120,
    comparison_dir: str | Path | None = None,
    write_tsv: bool = True,
    variance_threshold: float = 0.8,
) -> Path:
    """Compute metrics for one PCA result and optionally compare it to another.

    `variance_threshold` to compute the number of PCs needed to explain that
    fraction of total variance.
    """

    started = time.perf_counter()
    pca_dir = Path(pca_root) / dictionary_name
    evec_path = pca_dir / "combined.evec"
    log_path = pca_dir / "smartpca.log"
    if not evec_path.exists() or not log_path.exists():
        raise ValueError(f"Missing PCA outputs for '{dictionary_name}' in {pca_dir}.")

    output_dir = Path(output_root) / dictionary_name
    output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Reading PCA outputs for metrics: %s", pca_dir)
    eigenvalues, frame = parse_evec(evec_path)
    tw_table = parse_tracy_widom(log_path, alpha=tw_alpha)
    popdifference_table = parse_popdifference(log_path)
    explained_variance_table = compute_explained_variance(eigenvalues, max_pcs=pc_count)
    population_centroids = compute_population_centroids(frame, pc_count=pc_count)
    centroid_distance_table = compute_centroid_distances(population_centroids, pc_count=pc_count)
    reference_centroid_distances = compute_reference_centroid_distances(
        population_centroids, eigenvalues, pc_count
    )
    centroid_pc2 = pd.DataFrame()
    if {"PC1", "PC2"}.issubset(population_centroids.columns) and len(eigenvalues) >= 2:
        centroid_pc2 = compute_reference_centroid_distances(
            population_centroids[["population", "PC1", "PC2"]], eigenvalues, 2
        )
    LOGGER.info("Computing projected-sample distances")
    projected_distance_table = compute_projected_sample_distances(frame)
    projected_population_summary = summarise_projected_distances(projected_distance_table, "mahalanobis")
    alternative_distance_tables: dict[str, pd.DataFrame] = {}
    alternative_distance_summaries: dict[str, pd.DataFrame] = {}
    for method in ALTERNATIVE_DISTANCE_METHODS:
        table = compute_projected_sample_distances(frame, method=method, eigenvalues=eigenvalues)
        alternative_distance_tables[method] = table
        alternative_distance_summaries[method] = summarise_projected_distances(table, method)

    # compute pcs-to-explain
    pcs_needed = pcs_to_explain_count(eigenvalues, threshold=variance_threshold)

    # compute population difference score from smartpca popdifference output
    if not popdifference_table.empty:
        popdiff_score = float(popdifference_table["chisq"].mean())
    else:
        popdiff_score = None

    # prepare optional principal_angle_table variable
    principal_angle_table = None

    metrics: dict[str, object] = {
        "scenario": dictionary_name,
        "inputs": {
            "pca_dir": str(pca_dir),
            "evec_path": str(evec_path),
            "log_path": str(log_path),
            "comparison_dir": str(comparison_dir) if comparison_dir is not None else None,
        },
        "parameters": {
            "tw_alpha": tw_alpha,
            "pc_count": pc_count,
            "projection_distance_pc_count": PROJECTION_PC_COUNT,
            "projection_distance_covariance": "empirical (unregularized)",
            "variance_threshold": variance_threshold,
        },
        "single_result_metrics": {
            "eigenvalues": {
                "reported_eigenvalues": eigenvalues.tolist(),
                "tracy_widom": {
                    "significant_pc_count": int(tw_table["significant"].sum()) if not tw_table.empty else 0,
                    "records": dataframe_records(tw_table),
                },
                "pcs_to_explain": int(pcs_needed),
            },
            "popdifference": {
                "pair_count": int(len(popdifference_table)),
                "records": dataframe_records(popdifference_table),
                "population_difference_score": popdiff_score,
            },
            "population_centroids": {
                "population_count": int(len(population_centroids)),
                "records": dataframe_records(population_centroids),
            },
            "centroid_distances": {
                "pair_count": int(len(centroid_distance_table)),
                "records": dataframe_records(centroid_distance_table),
            },
            "reference_centroid_distances": {
                "pair_count": int(len(reference_centroid_distances)),
                "records": dataframe_records(reference_centroid_distances),
            },
            "reference_centroid_distances_pc2": {
                "pair_count": int(len(centroid_pc2)),
                "records": dataframe_records(centroid_pc2),
            },
            "explained_variance": {
                "records": dataframe_records(explained_variance_table),
            },
            "population_projection": {
                "summary": {
                    "population_count": int(len(population_centroids)),
                },
                "records": dataframe_records(population_centroids),
            },
            "projected_sample_distances": {
                "summary": {
                    "projected_sample_count": int(projected_distance_table["sample_id"].nunique())
                    if not projected_distance_table.empty
                    else 0,
                    "record_count": int(len(projected_distance_table)),
                    "mean_distance": float(projected_distance_table["distance"].mean())
                    if not projected_distance_table.empty
                    else None,
                    "mean_nearest_distance": float(
                        projected_distance_table.drop_duplicates("sample_id")["nearest_distance"].mean()
                    )
                    if not projected_distance_table.empty
                    else None,
                },
                "records": dataframe_records(projected_distance_table),
                "population_summary": {
                    "records": dataframe_records(projected_population_summary),
                },
            },
        },
        "comparison_metrics": {},
    }
    for method in ALTERNATIVE_DISTANCE_METHODS:
        table = alternative_distance_tables[method]
        metrics["single_result_metrics"][f"projected_sample_distances_{method}"] = {
            "summary": {
                "projected_sample_count": int(table["sample_id"].nunique()) if not table.empty else 0,
            },
            "population_summary": {"records": dataframe_records(alternative_distance_summaries[method])},
            "assignments": {
                "records": dataframe_records(
                    table[["sample_id", "source_population", "nearest_population"]].drop_duplicates("sample_id")
                    if not table.empty else pd.DataFrame()
                ),
            },
        }

    if comparison_dir is not None:
        comparison_path = Path(comparison_dir) / "combined.evec"
        if not comparison_path.exists():
            raise ValueError(f"Comparison PCA result not found: {comparison_path}")
        principal_angle_table = compute_principal_angles(evec_path, comparison_path, pc_count=pc_count)
        metrics["comparison_metrics"] = {
            "principal_angles": {
                "comparison_evec_path": str(comparison_path),
                "sum_radians": float(principal_angle_table["angle_radians"].sum()),
                "mean_radians": float(principal_angle_table["angle_radians"].mean()),
                "max_radians": float(principal_angle_table["angle_radians"].max()),
                "records": dataframe_records(principal_angle_table),
            }
        }

    if write_tsv:
        tw_table.to_csv(output_dir / "significant_eigenvalues.tsv", sep="\t", index=False)
        popdifference_table.to_csv(output_dir / "popdifference.tsv", sep="\t", index=False)
        explained_variance_table.to_csv(output_dir / "explained_variance.tsv", sep="\t", index=False)
        population_centroids.to_csv(output_dir / "population_centroids.tsv", sep="\t", index=False)
        centroid_distance_table.to_csv(output_dir / "centroid_distances.tsv", sep="\t", index=False)
        projected_distance_table.to_csv(output_dir / "projected_sample_distances.tsv", sep="\t", index=False)
        projected_population_summary.to_csv(
            output_dir / "projected_population_summary.tsv",
            sep="\t",
            index=False,
        )
        for method in ALTERNATIVE_DISTANCE_METHODS:
            alternative_distance_tables[method].to_csv(
                output_dir / f"projected_sample_distances_{method}.tsv", sep="\t", index=False
            )
        if comparison_dir is not None and principal_angle_table is not None:
            principal_angle_table.to_csv(output_dir / "principal_angles.tsv", sep="\t", index=False)

    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    LOGGER.info("Metrics complete in %.1fs: %s", time.perf_counter() - started, output_dir)
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    """Create a CLI consistent with the earlier pipeline stages."""

    parser = argparse.ArgumentParser(description="Compute PCA metrics for one scenario.")
    parser.add_argument(
        "--scenario",
        required=True,
        help="Scenario name shared with the PCA stage",
    )
    parser.add_argument("--pca-root", default=str(DEFAULT_PCA_ROOT), help="Root directory containing PCA outputs")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Directory where metric files should be written")
    parser.add_argument("--tw-alpha", type=float, default=0.05, help="P-value threshold for significant Tracy-Widom eigenvalues")
    parser.add_argument("--pc-count", type=int, default=2, help="Number of leading PCs to use for centroid and angle metrics")
    parser.add_argument(
        "--comparison-dictionary",
        help="Optional second scenario name under the same PCA root to compare against the reference result",
    )
    parser.add_argument(
        "--comparison-dir",
        help="Optional directory containing another PCA result to compare against the reference eigenspace",
    )
    parser.add_argument(
        "--write-tsv",
        action="store_true",
        help="Also export detailed metric tables as TSV files alongside metrics.json",
    )
    parser.add_argument(
        "--variance-threshold",
        type=float,
        default=0.8,
        help="Fraction of variance to explain when computing the PCs-to-explain scalar (default: 0.8)",
    )
    add_logging_arguments(parser)
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    configure_stage_logging(
        "06_metrics",
        args.scenario,
        args.output_root,
        log_file=args.log_file,
        no_color=args.no_color,
    )
    comparison_dir = args.comparison_dir
    if args.comparison_dictionary:
        comparison_dir = str(Path(args.pca_root) / args.comparison_dictionary)

    output_dir = summarise_single_result(
        args.scenario,
        pca_root=args.pca_root,
        output_root=args.output_root,
        tw_alpha=args.tw_alpha,
        pc_count=args.pc_count,
        comparison_dir=comparison_dir,
        write_tsv=args.write_tsv,
        variance_threshold=args.variance_threshold,
    )
    print(output_dir)


if __name__ == "__main__":
    main()
