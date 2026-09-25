from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import shutil
from pathlib import Path

from pipeline import preprocess, pca, report, simulate
from pipeline import resample as resample_stage
from pipeline import metrics as metrics_stage
from pipeline import perturb as perturb_stage


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_STDPOPSIM_CONFIG = PROJECT_ROOT / "conf" / "parameters" / "stdpopsim.yml"
DEFAULT_PCA_CONFIG = PROJECT_ROOT / "conf" / "parameters" / "pca.yml"


def _copy_dataset(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for filename in ("combined.geno", "combined.snp", "combined.ind", "combined.pops"):
        shutil.copyfile(source / filename, destination / filename)


def _write_aggregate_metrics(
    scenario: str,
    perturbation: str,
    replicate_metrics: list[tuple[str, Path]],
    metrics_root: Path,
) -> Path:
    aggregate_path = metrics_root / scenario / perturbation / "aggregate_metrics.json"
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


def _run_resample(args: argparse.Namespace, resample, resample_index: int) -> tuple[list[Path], tuple[str, Path], tuple[str, Path]]:
    """Run the independent unperturbed/perturbed workflow for one resample."""

    data_root = Path(args.data_root)
    resampled_root = data_root / "03_resampled"
    replicate_name = resample.dataset_dir.name
    outputs: list[Path] = []
    unperturbed_input = data_root / "04_perturbed" / args.scenario / "unperturbed" / replicate_name
    if not args.dry_run:
        _copy_dataset(resample.dataset_dir, unperturbed_input)

    unperturbed_pca = pca.run_pca_stage(
        args.scenario,
        pca_config_path=args.pca_config,
        input_root=data_root / "04_perturbed",
        output_root=data_root / "05_pca",
        perturbation=f"unperturbed/{replicate_name}",
        dry_run=args.dry_run,
    )
    outputs.append(unperturbed_pca)

    perturbed = perturb_stage.perturb_dataset(
        args.scenario,
        resampled_root=resampled_root,
        output_root=data_root / "04_perturbed",
        baseline_pca_root=data_root / "05_pca",
        perturbation=args.perturbation,
        keep_fractions=parse_keep_fractions(args.keep_fractions),
        population=args.population,
        removal_fraction=args.removal_fraction,
        seed=args.seed + resample_index,
        resample_name=replicate_name,
        dry_run=args.dry_run,
    )
    outputs.append(perturbed.dataset_dir)

    perturbed_pca = pca.run_pca_stage(
        args.scenario,
        pca_config_path=args.pca_config,
        input_root=data_root / "04_perturbed",
        output_root=data_root / "05_pca",
        perturbation=f"{args.perturbation}/{replicate_name}",
        dry_run=args.dry_run,
    )
    outputs.append(perturbed_pca)

    metric_root = data_root / "06_metrics"
    perturbed_metric = metrics_stage.summarise_single_result(
        f"{args.scenario}/{args.perturbation}/{replicate_name}",
        pca_root=data_root / "05_pca",
        output_root=metric_root,
        comparison_dir=unperturbed_pca,
        tw_alpha=args.tw_alpha,
        pc_count=args.pc_count,
        write_tsv=args.write_tsv,
        variance_threshold=args.variance_threshold,
    )
    unperturbed_metric = metrics_stage.summarise_single_result(
        f"{args.scenario}/unperturbed/{replicate_name}",
        pca_root=data_root / "05_pca",
        output_root=metric_root,
        comparison_dir=unperturbed_pca,
        tw_alpha=args.tw_alpha,
        pc_count=args.pc_count,
        write_tsv=args.write_tsv,
        variance_threshold=args.variance_threshold,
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
    outputs: list[Path] = []
    outputs.append(simulate.run_scenario(args.scenario, config_path=args.stdpopsim_config, output_root=Path(args.data_root) / "01_simulated", seed=args.seed, cache_dir=args.cache_dir, dry_run=args.dry_run))
    outputs.append(preprocess.preprocess_scenario(args.scenario, config_path=args.stdpopsim_config, data_root=args.data_root, holdout_count=args.holdout_count, holdout_seed=args.holdout_seed))
    resampled_root = Path(args.data_root) / "03_resampled"
    resampled_results = resample_stage.write_resampled_datasets(
        args.scenario,
        count=args.resample_count,
        preprocessed_root=Path(args.data_root) / "02_preprocessed",
        output_root=resampled_root,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    outputs.extend(result.dataset_dir for result in resampled_results)

    jobs = [(args, resample, index) for index, resample in enumerate(resampled_results)]
    if args.workers == 1:
        results = [_run_resample(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(_run_resample, *job) for job in jobs]
            results = [future.result() for future in futures]

    unperturbed_metrics = [result[1] for result in results]
    perturbed_metrics = [result[2] for result in results]
    for result in results:
        outputs.extend(result[0])

    _write_aggregate_metrics(args.scenario, "unperturbed", unperturbed_metrics, Path(args.data_root) / "06_metrics")
    _write_aggregate_metrics(args.scenario, args.perturbation, perturbed_metrics, Path(args.data_root) / "06_metrics")
    outputs.append(
        report.build_report(
            baseline_scenario=args.scenario,
            scenarios=[args.scenario],
            metrics_root=Path(args.data_root) / "06_metrics",
            output_root=Path(args.data_root) / "07_report",
            perturbation=args.perturbation,
            n_boot=args.n_boot,
        )
    )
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
    parser.add_argument("--population")
    parser.add_argument("--keep-fractions")
    parser.add_argument("--removal-fraction", type=float)
    parser.add_argument("--pc-count", type=int, default=2)
    parser.add_argument("--tw-alpha", type=float, default=0.05)
    parser.add_argument("--variance-threshold", type=float, default=0.8)
    parser.add_argument("--write-tsv", action="store_true")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1.")
    outputs = run_pipeline(args)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
