from __future__ import annotations

import argparse
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
import json
import logging
import multiprocessing
from logging.handlers import QueueHandler, QueueListener
import time
from pathlib import Path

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
    aggregate_path.write_text(json.dumps(payload, indent=2) + "\n")
    return aggregate_path


@contextmanager
def _exclusive_file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _write_aggregate_metrics_once(
    scenario: str,
    perturbation: str,
    replicate_metrics: list[tuple[str, Path]],
    metrics_root: Path,
    timestamp: str,
) -> Path:
    aggregate_path = metrics_root / scenario / perturbation / timestamp / "aggregate_metrics.json"
    with _exclusive_file_lock(aggregate_path.parent / ".aggregate_metrics.lock"):
        if aggregate_path.exists():
            LOGGER.info("Reusing existing aggregate metrics: %s", aggregate_path)
            return aggregate_path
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
    outputs: list[Path] = []

    stage_started = time.perf_counter()
    LOGGER.info("[%s] PCA: fitting baseline on unperturbed data", replicate_name)
    unperturbed_pca = (
        data_root / "05_pca" / args.scenario / "unperturbed" / args.timestamp / replicate_name
    )
    if not args.reuse_inputs or not (unperturbed_pca / "combined.evec").exists():
        unperturbed_pca = pca.run_pca_stage(
            args.scenario,
            pca_config_path=args.pca_config,
            input_root=data_root / "03_resampled",
            output_root=data_root / "05_pca",
            perturbation="unperturbed",
            input_dir=resample_dir,
            timestamp=args.timestamp,
            resample_name=replicate_name,
            dry_run=args.dry_run,
        )
        outputs.append(unperturbed_pca)
    else:
        LOGGER.info("%s: reusing baseline PCA", replicate_name)
    LOGGER.info(
        "[%s] Baseline PCA ready (%.1fs): %s",
        replicate_name,
        time.perf_counter() - stage_started,
        unperturbed_pca,
    )

    if args.prepare_baseline_only or pca_only or args.perturbation == "unperturbed":
        if args.perturbation == "unperturbed":
            perturbed_dir = resample_dir
        else:
            perturbed_dir = (
                data_root
                / "04_perturbed"
                / args.scenario
                / perturbation_label
                / args.timestamp
                / replicate_name
            )
        if (
            pca_only
            and args.perturbation != "unperturbed"
            and any(
                not (perturbed_dir / name).is_file()
                for name in ("combined.geno", "combined.snp", "combined.ind", "combined.pops")
            )
        ):
            LOGGER.info(
                "[%s] Recreating temporary perturbation inputs for PCA rerun",
                replicate_name,
            )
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
                seed=args.seed + resample_index,
                resample_name=replicate_name,
                timestamp=args.timestamp,
                dry_run=args.dry_run,
            )
            perturbed_dir = perturbed.dataset_dir
            outputs.append(perturbed_dir)
    else:
        stage_started = time.perf_counter()
        LOGGER.info("[%s] Perturbation: applying %s", replicate_name, perturbation_label)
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
            seed=args.seed + resample_index,
            resample_name=replicate_name,
            timestamp=args.timestamp,
            dry_run=args.dry_run,
        )
        perturbed_dir = perturbed.dataset_dir
        outputs.append(perturbed_dir)
        LOGGER.info(
            "[%s] Perturbation complete (%.1fs): %s",
            replicate_name,
            time.perf_counter() - stage_started,
            perturbed_dir,
        )

    stage_started = time.perf_counter()
    if args.prepare_baseline_only:
        perturbed_pca = unperturbed_pca
    else:
        LOGGER.info("[%s] PCA: fitting %s data", replicate_name, perturbation_label)
        perturbed_pca = pca.run_pca_stage(
            args.scenario,
            pca_config_path=args.pca_config,
            input_root=data_root / "04_perturbed",
            output_root=data_root / "05_pca",
            perturbation=perturbation_label,
            input_dir=perturbed_dir,
            timestamp=args.timestamp,
            resample_name=replicate_name,
            dry_run=args.dry_run,
        )
        outputs.append(perturbed_pca)
    LOGGER.info(
        "[%s] Perturbed PCA complete (%.1fs): %s",
        replicate_name,
        time.perf_counter() - stage_started,
        perturbed_pca,
    )
    if args.perturbation != "unperturbed" and not args.dry_run:
        _remove_perturbation_inputs(perturbed_dir)
        LOGGER.info(
            "[%s] Removed temporary perturbation inputs; kept removed.ind",
            replicate_name,
        )

    metric_root = data_root / "06_metrics"
    stage_started = time.perf_counter()
    LOGGER.info("[%s] Metrics: summarizing perturbed PCA", replicate_name)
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
        unperturbed_metric = perturbed_metric
    else:
        baseline_metric_dir = (
            metric_root / args.scenario / "unperturbed" / args.timestamp / replicate_name
        )
        with _exclusive_file_lock(baseline_metric_dir / ".metrics.lock"):
            if (baseline_metric_dir / "metrics.json").exists():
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
        "[%s] Metrics complete (%.1fs)",
        replicate_name,
        time.perf_counter() - stage_started,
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


def run_pipeline(args: argparse.Namespace) -> list[Path]:
    if not args.timestamp:
        args.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if Path(args.timestamp).name != args.timestamp or args.timestamp in {".", ".."}:
        raise ValueError("--timestamp must be a single directory name.")
    outputs: list[Path] = []
    data_root = Path(args.data_root)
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
        resample_dirs = sorted(
            path for path in resample_root.glob("resample_*") if path.is_dir()
        )
        if not resample_dirs:
            raise ValueError(f"No saved resamples found for timestamp '{args.timestamp}': {resample_root}")
        LOGGER.info("Reusing %d saved resamples from %s", len(resample_dirs), resample_root)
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
        help="Reuse simulation, preprocessing, resamples, and existing baseline PCA from --timestamp.",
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
