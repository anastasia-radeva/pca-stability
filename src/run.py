from __future__ import annotations

import argparse
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import logging
import multiprocessing
import os
from logging.handlers import QueueHandler, QueueListener
import subprocess
import time
from pathlib import Path

import numpy as np

from pipeline import preprocess, pca, report, simulate
from pipeline import resample as resample_stage
from pipeline import metrics as metrics_stage
from pipeline import perturb as perturb_stage
from pipeline.common import LOGGER, add_logging_arguments, configure_stage_logging


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_STDPOPSIM_CONFIG = PROJECT_ROOT / "conf" / "parameters" / "stdpopsim.yml"
DEFAULT_PCA_CONFIG = PROJECT_ROOT / "conf" / "parameters" / "pca.yml"


def _configure_worker_logging(log_queue) -> None:
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(QueueHandler(log_queue))
    root_logger.setLevel(logging.INFO)


def _write_aggregate_metrics(
    scenario: str,
    perturbation: str,
    replicate_metrics: list[tuple[str, Path]],
    metrics_root: Path,
    timestamp: str,
) -> Path:
    aggregate_path = metrics_root / scenario / perturbation / timestamp / "aggregate_metrics.json"
    aggregate_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "scenario": scenario,
        "perturbation": perturbation,
        "summary": {
            "replicates": [
                {
                    "replicate_name": replicate_name,
                    "metrics_path": str(metrics_path.resolve()),
                }
                for replicate_name, metrics_path in replicate_metrics
            ]
        },
    }
    # Write to a temporary file first so an interrupted run never leaves a truncated aggregate behind.
    tmp_path = aggregate_path.with_name(aggregate_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp_path, aggregate_path)
    return aggregate_path


@contextmanager
def _exclusive_file_lock(lock_path: Path):
    # flock fails with EIO on this NFS mount, so use an atomic O_EXCL lock file instead.
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    stale_after_seconds = 3600
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                if time.time() - lock_path.stat().st_mtime > stale_after_seconds:
                    lock_path.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            time.sleep(0.2)
    try:
        os.close(fd)
        yield
    finally:
        lock_path.unlink(missing_ok=True)


def _write_aggregate_metrics_once(
    scenario: str,
    perturbation: str,
    replicate_metrics: list[tuple[str, Path]],
    metrics_root: Path,
    timestamp: str,
) -> Path:
    aggregate_path = metrics_root / scenario / perturbation / timestamp / "aggregate_metrics.json"
    with _exclusive_file_lock(aggregate_path.parent / ".aggregate_metrics.lock"):
        # A prior interrupted run may have written an aggregate for only a
        # subset of resamples. Rebuild it from the healthy per-resample files.
        return _write_aggregate_metrics(
            scenario,
            perturbation,
            replicate_metrics,
            metrics_root,
            timestamp,
        )


def _remove_perturbation_inputs(perturbed_dir: Path) -> None:
    for name in ("combined.geno", "combined.snp", "combined.ind", "combined.pops", "stage.txt"):
        (perturbed_dir / name).unlink(missing_ok=True)


def _resample_is_healthy(resample_dir: Path) -> bool:
    required_files = (
        "combined.geno",
        "combined.snp",
        "combined.ind",
        "combined.pops",
        "stage.txt",
        "seed.txt",
        "bootstrap_indices.txt",
        "bootstrap_counts.txt",
    )
    return all(
        (resample_dir / name).is_file() and (resample_dir / name).stat().st_size > 0
        for name in required_files
    ) and (resample_dir / "stage.txt").read_text().strip() == "03_resampled"


def _line_count(path: Path) -> int:
    with path.open() as handle:
        return sum(1 for line in handle if line.strip())


def _pca_is_healthy(
    pca_dir: Path,
    required_pc_count: int,
    expected_sample_count: int | None = None,
) -> bool:
    evec_path = pca_dir / "combined.evec"
    eval_path = pca_dir / "combined.eval"
    log_path = pca_dir / "smartpca.log"
    if not all(path.is_file() and path.stat().st_size > 0 for path in (evec_path, eval_path, log_path)):
        return False
    try:
        eigenvalues, scores, sample_ids, _ = pca.load_evec_file(evec_path)
        eval_values = np.loadtxt(eval_path, dtype=float, ndmin=1)
    except (OSError, ValueError, IndexError):
        return False
    return (
        eigenvalues.size >= required_pc_count
        and scores.ndim == 2
        and scores.shape[0] > 0
        and (expected_sample_count is None or scores.shape[0] == expected_sample_count)
        and scores.shape[1] >= required_pc_count
        and len(sample_ids) == scores.shape[0]
        and np.isfinite(eigenvalues).all()
        and np.isfinite(scores).all()
        and eval_values.size >= required_pc_count
        and np.isfinite(eval_values).all()
    )


def _metrics_are_healthy(
    metrics_path: Path,
    *,
    pc_count: int,
    tw_alpha: float,
    variance_threshold: float,
    has_comparison: bool,
) -> bool:
    if not metrics_path.is_file() or metrics_path.stat().st_size == 0:
        return False
    try:
        metrics = json.loads(metrics_path.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(metrics, dict):
        return False
    parameters = metrics.get("parameters", {})
    comparison_metrics = metrics.get("comparison_metrics", {})
    single_result_metrics = metrics.get("single_result_metrics")
    required_metric_names = {
        "eigenvalues",
        "popdifference",
        "population_centroids",
        "centroid_distances",
        "explained_variance",
        "population_projection",
        "projected_sample_distances",
        "projected_sample_distances_euclidean",
        "projected_sample_distances_weighted_euclidean",
    }
    return (
        isinstance(single_result_metrics, dict)
        and required_metric_names.issubset(single_result_metrics)
        and isinstance(parameters, dict)
        and parameters.get("pc_count") == pc_count
        and parameters.get("tw_alpha") == tw_alpha
        and parameters.get("variance_threshold") == variance_threshold
        and (
            not has_comparison
            or (
                isinstance(comparison_metrics, dict)
                and isinstance(comparison_metrics.get("principal_angles"), dict)
            )
        )
    )


def _run_pca_with_retry(
    scenario: str,
    *,
    pca_config_path: str | Path,
    input_root: Path,
    output_root: Path,
    perturbation: str,
    input_dir: Path,
    timestamp: str,
    resample_name: str,
    required_pc_count: int,
    expected_sample_count: int | None,
    dry_run: bool,
) -> Path:
    if dry_run:
        return pca.run_pca_stage(
            scenario,
            pca_config_path=pca_config_path,
            input_root=input_root,
            output_root=output_root,
            perturbation=perturbation,
            input_dir=input_dir,
            timestamp=timestamp,
            resample_name=resample_name,
            dry_run=True,
        )
    pca_dir = output_root / scenario / perturbation / timestamp / resample_name
    last_error: Exception | None = None
    for attempt in (1, 2):
        (pca_dir / "combined.evec").unlink(missing_ok=True)
        (pca_dir / "combined.eval").unlink(missing_ok=True)
        try:
            result_dir = pca.run_pca_stage(
                scenario,
                pca_config_path=pca_config_path,
                input_root=input_root,
                output_root=output_root,
                perturbation=perturbation,
                input_dir=input_dir,
                timestamp=timestamp,
                resample_name=resample_name,
                dry_run=dry_run,
            )
            if _pca_is_healthy(result_dir, required_pc_count, expected_sample_count):
                return result_dir
            last_error = ValueError(f"PCA outputs are incomplete or unreadable in {result_dir}.")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            last_error = exc
        if attempt == 1:
            LOGGER.warning(
                "[%s] PCA attempt failed validation; retrying once: %s",
                resample_name,
                last_error,
            )
        else:
            raise RuntimeError(
                f"PCA failed or produced unhealthy outputs twice for {resample_name}: {last_error}"
            ) from last_error
    raise AssertionError("PCA retry loop exited unexpectedly.")


def _perturbation_inputs_are_healthy(perturbed_dir: Path) -> bool:
    required_files = (
        "combined.geno",
        "combined.snp",
        "combined.ind",
        "combined.pops",
        "stage.txt",
    )
    return all(
        (perturbed_dir / name).is_file() and (perturbed_dir / name).stat().st_size > 0
        for name in required_files
    ) and (perturbed_dir / "stage.txt").read_text().strip() == "04_perturbed"


def _run_resample(
    args: argparse.Namespace,
    resample_dir: Path,
    resample_index: int,
    *,
    pca_only: bool = False,
) -> tuple[list[Path], tuple[str, Path], tuple[str, Path]]:
    """Run the independent unperturbed/perturbed workflow for one resample."""

    data_root = Path(args.data_root)
    replicate_name = resample_dir.name
    perturbation_label = args.perturbation_label or args.perturbation
    required_pc_count = max(2, args.pc_count)
    resume_existing = args.reuse_inputs and not args.dry_run
    outputs: list[Path] = []

    expected_baseline_samples = _line_count(resample_dir / "combined.ind")
    unperturbed_pca = (
        data_root / "05_pca" / args.scenario / "unperturbed" / args.timestamp / replicate_name
    )
    baseline_pca_recomputed = not (
        resume_existing
        and _pca_is_healthy(unperturbed_pca, required_pc_count, expected_baseline_samples)
    )
    if baseline_pca_recomputed:
        LOGGER.info("[%s] PCA: fitting/recovering baseline on unperturbed data", replicate_name)
        unperturbed_pca = _run_pca_with_retry(
            args.scenario,
            pca_config_path=args.pca_config,
            input_root=data_root / "03_resampled",
            output_root=data_root / "05_pca",
            perturbation="unperturbed",
            input_dir=resample_dir,
            timestamp=args.timestamp,
            resample_name=replicate_name,
            required_pc_count=required_pc_count,
            expected_sample_count=expected_baseline_samples,
            dry_run=args.dry_run,
        )
        outputs.append(unperturbed_pca)
    else:
        LOGGER.info("[%s] Reusing healthy baseline PCA: %s", replicate_name, unperturbed_pca)

    perturbed_pca = unperturbed_pca
    perturbed_pca_recomputed = False
    if args.perturbation != "unperturbed":
        perturbed_pca = (
            data_root / "05_pca" / args.scenario / perturbation_label / args.timestamp / replicate_name
        )
        perturbed_metric_path = (
            data_root / "06_metrics" / args.scenario / perturbation_label
            / args.timestamp / replicate_name / "metrics.json"
        )
        perturbed_dir = (
            data_root / "04_perturbed" / args.scenario / perturbation_label
            / args.timestamp / replicate_name
        )
        if _perturbation_inputs_are_healthy(perturbed_dir):
            expected_perturbed_samples = _line_count(perturbed_dir / "combined.ind")
        else:
            removed_path = perturbed_dir / "removed.ind"
            expected_perturbed_samples = (
                expected_baseline_samples - _line_count(removed_path)
                if removed_path.is_file()
                else None
            )
        perturbed_pca_healthy = _pca_is_healthy(
            perturbed_pca,
            required_pc_count,
            expected_perturbed_samples,
        )
        metrics_healthy = _metrics_are_healthy(
            perturbed_metric_path,
            pc_count=args.pc_count,
            tw_alpha=args.tw_alpha,
            variance_threshold=args.variance_threshold,
            has_comparison=True,
        )

        if resume_existing and perturbed_pca_healthy and metrics_healthy and not pca_only:
            LOGGER.info("[%s] Reusing healthy perturbation PCA and metrics", replicate_name)
            _remove_perturbation_inputs(
                data_root / "04_perturbed" / args.scenario / perturbation_label
                / args.timestamp / replicate_name
            )
        else:
            if not perturbed_pca_healthy or pca_only:
                if not (
                    (resume_existing or pca_only)
                    and _perturbation_inputs_are_healthy(perturbed_dir)
                ):
                    LOGGER.info("[%s] Creating/recreating %s perturbation inputs", replicate_name, perturbation_label)
                    perturbed = perturb_stage.perturb_dataset(
                        args.scenario,
                        resampled_root=data_root / "03_resampled",
                        output_root=data_root / "04_perturbed",
                        baseline_pca_root=data_root / "05_pca",
                        perturbation=args.perturbation,
                        output_perturbation=perturbation_label,
                        keep_fractions=parse_keep_fractions(args.keep_fractions),
                        population=args.population,
                        removal_fraction=args.removal_fraction,
                        min_population_size=args.min_population_size,
                        seed=args.seed + resample_index,
                        resample_name=replicate_name,
                        timestamp=args.timestamp,
                        dry_run=args.dry_run,
                    )
                    perturbed_dir = perturbed.dataset_dir
                    outputs.append(perturbed_dir)
                else:
                    LOGGER.info("[%s] Reusing saved perturbation inputs", replicate_name)

                LOGGER.info("[%s] PCA: fitting/recovering %s", replicate_name, perturbation_label)
                perturbed_pca = _run_pca_with_retry(
                    args.scenario,
                    pca_config_path=args.pca_config,
                    input_root=data_root / "04_perturbed",
                    output_root=data_root / "05_pca",
                    perturbation=perturbation_label,
                    input_dir=perturbed_dir,
                    timestamp=args.timestamp,
                    resample_name=replicate_name,
                    required_pc_count=required_pc_count,
                    expected_sample_count=_line_count(perturbed_dir / "combined.ind"),
                    dry_run=args.dry_run,
                )
                outputs.append(perturbed_pca)
                perturbed_pca_recomputed = True
                if not args.dry_run:
                    _remove_perturbation_inputs(perturbed_dir)
                    LOGGER.info(
                        "[%s] Removed temporary perturbation inputs; kept removed.ind",
                        replicate_name,
                    )
            else:
                LOGGER.info("[%s] Reusing healthy perturbation PCA; metrics need (re)computation", replicate_name)
                _remove_perturbation_inputs(
                    data_root / "04_perturbed" / args.scenario / perturbation_label
                    / args.timestamp / replicate_name
                )

    metric_root = data_root / "06_metrics"
    perturbed_metric_path = (
        metric_root / args.scenario / perturbation_label / args.timestamp
        / replicate_name / "metrics.json"
    )
    if (
        resume_existing
        and not pca_only
        and not baseline_pca_recomputed
        and not perturbed_pca_recomputed
        and _metrics_are_healthy(
            perturbed_metric_path,
            pc_count=args.pc_count,
            tw_alpha=args.tw_alpha,
            variance_threshold=args.variance_threshold,
            has_comparison=args.perturbation != "unperturbed",
        )
    ):
        perturbed_metric = perturbed_metric_path.parent
        LOGGER.info("[%s] Reusing healthy metrics: %s", replicate_name, perturbed_metric)
    else:
        LOGGER.info("[%s] Metrics: summarizing %s PCA", replicate_name, perturbation_label)
        perturbed_metric = metrics_stage.summarise_single_result(
            f"{args.scenario}/{perturbation_label}/{args.timestamp}/{replicate_name}",
            pca_root=data_root / "05_pca",
            output_root=metric_root,
            comparison_dir=unperturbed_pca,
            tw_alpha=args.tw_alpha,
            pc_count=args.pc_count,
            write_tsv=args.write_tsv,
            variance_threshold=args.variance_threshold,
        )

    if args.perturbation == "unperturbed":
        perturbed_pca = unperturbed_pca
        unperturbed_metric = perturbed_metric
    else:
        baseline_metric_dir = (
            metric_root / args.scenario / "unperturbed" / args.timestamp / replicate_name
        )
        with _exclusive_file_lock(baseline_metric_dir / ".metrics.lock"):
            baseline_metrics_path = baseline_metric_dir / "metrics.json"
            if (
                not baseline_pca_recomputed
                and _metrics_are_healthy(
                    baseline_metrics_path,
                    pc_count=args.pc_count,
                    tw_alpha=args.tw_alpha,
                    variance_threshold=args.variance_threshold,
                    has_comparison=True,
                )
            ):
                LOGGER.info("[%s] Reusing existing unperturbed baseline metrics", replicate_name)
                unperturbed_metric = baseline_metric_dir
            else:
                LOGGER.info("[%s] Metrics: summarizing unperturbed baseline PCA once", replicate_name)
                unperturbed_metric = metrics_stage.summarise_single_result(
                    f"{args.scenario}/unperturbed/{args.timestamp}/{replicate_name}",
                    pca_root=data_root / "05_pca",
                    output_root=metric_root,
                    comparison_dir=unperturbed_pca,
                    tw_alpha=args.tw_alpha,
                    pc_count=args.pc_count,
                    write_tsv=args.write_tsv,
                    variance_threshold=args.variance_threshold,
                )
    LOGGER.info(
        "[%s] Metrics ready",
        replicate_name,
    )
    return (
        outputs,
        (replicate_name, unperturbed_metric / "metrics.json"),
        (replicate_name, perturbed_metric / "metrics.json"),
    )


def parse_keep_fractions(value: str | None):
    if value in {None, ""}:
        return None
    parsed = json.loads(value)
    if not isinstance(parsed, (dict, list)):
        raise argparse.ArgumentTypeError("--keep-fractions must be a JSON object or JSON array.")
    return parsed


def _scenario_settings(args: argparse.Namespace) -> dict:
    """Optional per-scenario overrides (`bootstrap_sizes`, `holdout_count`) from the config."""

    scenario = simulate.get_scenario(args.scenario, args.stdpopsim_config)
    return {
        "bootstrap_sizes": scenario.get("bootstrap_sizes"),
        "holdout_count": scenario.get("holdout_count"),
        "proportional": scenario.get("bootstrap_mode") == "proportional",
        "external_data": preprocess.is_eigenstrat_scenario(scenario),
    }


def run_pipeline(args: argparse.Namespace) -> list[Path]:
    if not args.timestamp:
        args.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if Path(args.timestamp).name != args.timestamp or args.timestamp in {".", ".."}:
        raise ValueError("--timestamp must be a single directory name.")
    outputs: list[Path] = []
    data_root = Path(args.data_root)
    settings = _scenario_settings(args)
    if args.holdout_count is None:
        args.holdout_count = settings["holdout_count"]
    LOGGER.info(
        "Run started | scenario=%s | perturbation=%s | timestamp=%s",
        args.scenario,
        args.perturbation,
        args.timestamp,
    )
    if args.pca_only:
        resample_root = data_root / "03_resampled" / args.scenario / args.timestamp
        resample_dirs = sorted(
            path for path in resample_root.glob("resample_*") if path.is_dir()
        )
        if not resample_dirs:
            raise ValueError(f"No saved resamples found for timestamp '{args.timestamp}': {resample_root}")
        LOGGER.info("Using %d saved resamples", len(resample_dirs))
    elif args.reuse_inputs:
        resample_root = data_root / "03_resampled" / args.scenario / args.timestamp
        if not resample_root.is_dir():
            raise ValueError(f"No saved resamples found for timestamp '{args.timestamp}': {resample_root}")
        resample_dirs = []
        for index in range(1, args.resample_count + 1):
            resample_dir = resample_root / f"resample_{index:04d}"
            if not _resample_is_healthy(resample_dir):
                LOGGER.warning(
                    "%s is missing or incomplete; recreating it from the saved preprocessed dataset",
                    resample_dir,
                )
                result = resample_stage.write_resampled_dataset(
                    args.scenario,
                    preprocessed_root=data_root / "02_preprocessed",
                    output_root=data_root / "03_resampled",
                    seed=args.seed + index - 1,
                    timestamp=args.timestamp,
                    resample_index=index,
                    population_sizes=settings["bootstrap_sizes"],
                    proportional=settings["proportional"],
                )
                if not _resample_is_healthy(result.dataset_dir):
                    raise ValueError(f"Recreated resample is still incomplete: {result.dataset_dir}")
                outputs.append(result.dataset_dir)
            resample_dirs.append(resample_dir)
        LOGGER.info("Reusing %d healthy resamples from %s", len(resample_dirs), resample_root)
    else:
        if settings["external_data"]:
            LOGGER.info("[1/7] Skipping simulation: scenario uses external EIGENSTRAT data")
        else:
            LOGGER.info("[1/7] Simulating scenario")
            outputs.append(
                simulate.run_scenario(
                    args.scenario,
                    config_path=args.stdpopsim_config,
                    output_root=data_root / "01_simulated",
                    seed=args.seed,
                    cache_dir=args.cache_dir,
                    dry_run=args.dry_run,
                    timestamp=args.timestamp,
                )
            )
        LOGGER.info("[2/7] Preprocessing simulation data")
        outputs.append(
            preprocess.preprocess_scenario(
                args.scenario,
                config_path=args.stdpopsim_config,
                data_root=data_root,
                holdout_count=args.holdout_count,
                holdout_seed=args.holdout_seed,
                timestamp=args.timestamp,
            )
        )
        LOGGER.info("[2/7] Preprocessing complete")
        LOGGER.info("[3/7] Creating %d bootstrap resamples", args.resample_count)
        resampled_results = resample_stage.write_resampled_datasets(
            args.scenario,
            count=args.resample_count,
            preprocessed_root=data_root / "02_preprocessed",
            output_root=data_root / "03_resampled",
            seed=args.seed,
            dry_run=args.dry_run,
            timestamp=args.timestamp,
            population_sizes=settings["bootstrap_sizes"],
            proportional=settings["proportional"],
        )
        resample_dirs = [result.dataset_dir for result in resampled_results]
        outputs.extend(resample_dirs)

    jobs = [(args, resample_dir, index) for index, resample_dir in enumerate(resample_dirs)]
    LOGGER.info("[4-6/7] Processing %d resamples with %d worker(s)", len(jobs), args.workers)
    if args.workers > 1:
        LOGGER.info("Worker progress is forwarded to this run's log file")
    if args.workers == 1:
        results = []
        for index, job in enumerate(jobs, start=1):
            LOGGER.info("Resample %d/%d started: %s", index, len(jobs), job[1].name)
            results.append(_run_resample(*job, pca_only=args.pca_only))
            LOGGER.info("Resample %d/%d complete: %s", index, len(jobs), job[1].name)
    else:
        log_queue = multiprocessing.Queue()
        listener = QueueListener(
            log_queue,
            *logging.getLogger().handlers,
            respect_handler_level=True,
        )
        listener.start()
        try:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_configure_worker_logging,
                initargs=(log_queue,),
            ) as executor:
                futures = {
                    executor.submit(_run_resample, *job, pca_only=args.pca_only): job
                    for job in jobs
                }
                results = []
                for future in as_completed(futures):
                    job = futures[future]
                    results.append(future.result())
                    LOGGER.info(
                        "Resample %d/%d complete: %s",
                        len(results),
                        len(jobs),
                        job[1].name,
                    )
        finally:
            listener.stop()
            log_queue.close()
            log_queue.join_thread()

    unperturbed_metrics = [result[1] for result in results]
    perturbed_metrics = [result[2] for result in results]
    for result in results:
        outputs.extend(result[0])

    stage_started = time.perf_counter()
    LOGGER.info("[7/7] Aggregating per-resample metrics")
    perturbation_label = args.perturbation_label or args.perturbation
    _write_aggregate_metrics_once(
        args.scenario,
        "unperturbed",
        unperturbed_metrics,
        data_root / "06_metrics",
        args.timestamp,
    )
    _write_aggregate_metrics(
        args.scenario,
        perturbation_label,
        perturbed_metrics,
        data_root / "06_metrics",
        args.timestamp,
    )
    LOGGER.info("[7/7] Aggregate metrics written")
    LOGGER.info("[7/7] Creating statistical report")
    outputs.append(
        report.build_report(
            baseline_scenario=args.scenario,
            scenarios=[args.scenario],
            metrics_root=data_root / "06_metrics",
            output_root=data_root / "07_report",
            perturbation=args.perturbation_label or args.perturbation,
            n_boot=args.n_boot,
            timestamp=args.timestamp,
        )
    )
    LOGGER.info(
        "[7/7] Report created in %.1fs: %s",
        time.perf_counter() - stage_started,
        outputs[-1],
    )
    LOGGER.info("Run complete")
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the PCA stability pipeline in stage order.")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--stdpopsim-config", default=str(DEFAULT_STDPOPSIM_CONFIG))
    parser.add_argument("--pca-config", default=str(DEFAULT_PCA_CONFIG))
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / ".cache" / "stdpopsim"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resample-count", type=int, default=1)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of resamples to process concurrently; 1 disables parallelism.",
    )
    parser.add_argument(
        "--holdout-count",
        type=int,
        default=None,
        help="Individuals held out per population; defaults to one third, rounded down (minimum one).",
    )
    parser.add_argument("--holdout-seed", type=int)
    parser.add_argument("--perturbation", default="unperturbed")
    parser.add_argument(
        "--perturbation-label",
        help="Distinct output label for this pathway, such as random_YRI_0.1.",
    )
    parser.add_argument("--population")
    parser.add_argument("--keep-fractions")
    parser.add_argument("--removal-fraction", type=float)
    parser.add_argument(
        "--min-population-size",
        type=int,
        help="random_multi only: thin every population with at least this many individuals (0 = all).",
    )
    parser.add_argument("--pc-count", type=int, default=2)
    parser.add_argument("--tw-alpha", type=float, default=0.05)
    parser.add_argument("--variance-threshold", type=float, default=0.8)
    parser.add_argument("--write-tsv", action="store_true")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timestamp", help="Run identifier; defaults to a newly generated timestamp")
    parser.add_argument(
        "--pca-only",
        action="store_true",
        help="Rerun PCA and downstream metrics/reporting from saved resampled and perturbed inputs; requires --timestamp.",
    )
    parser.add_argument(
        "--reuse-inputs",
        action="store_true",
        help="Resume --timestamp: reuse healthy saved inputs, PCA outputs, and metrics; repair incomplete resamples/PCA outputs.",
    )
    add_logging_arguments(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1.")
    if args.pca_only and not args.timestamp:
        raise SystemExit("--pca-only requires --timestamp.")
    if args.reuse_inputs and not args.timestamp:
        raise SystemExit("--reuse-inputs requires --timestamp.")
    if not args.timestamp:
        args.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    default_log_file = (
        Path(args.data_root)
        / "logs"
        / f"{args.scenario}_{args.timestamp}_{args.perturbation}.log"
    )
    configure_stage_logging(
        "pipeline",
        args.scenario,
        args.data_root,
        log_file=args.log_file or default_log_file,
        no_color=args.no_color,
    )
    try:
        outputs = run_pipeline(args)
    except Exception:
        LOGGER.exception("Pipeline failed")
        raise
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
