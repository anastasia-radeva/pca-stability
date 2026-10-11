from __future__ import annotations

import argparse
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

try:
    from .common import (
        LOGGER,
        PCAPaths,
        PCAResult,
        add_logging_arguments,
        configure_stage_logging,
    )
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline.common import (
        LOGGER,
        PCAPaths,
        PCAResult,
        add_logging_arguments,
        configure_stage_logging,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PCA_CONFIG_PATH = PROJECT_ROOT / "conf" / "parameters" / "pca.yml"
DEFAULT_PERTURBED_ROOT = PROJECT_ROOT / "data" / "04_perturbed"
DEFAULT_RESAMPLED_ROOT = PROJECT_ROOT / "data" / "03_resampled"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "05_pca"


def load_pca_config(config_path: str | Path = DEFAULT_PCA_CONFIG_PATH) -> dict:
    """Load the PCA parameter block from YAML."""

    with Path(config_path).open() as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a top-level mapping in {config_path}.")
    return data


def get_pca_parameters(config_path: str | Path = DEFAULT_PCA_CONFIG_PATH) -> dict:
    """Return the shared PCA parameters."""

    params = load_pca_config(config_path)
    if any(isinstance(value, dict) for value in params.values()):
        raise ValueError(
            f"Expected flat PCA parameters in {config_path}, but found nested dictionaries."
        )
    return params


def find_perturbed_paths(
    dictionary_name: str,
    perturbation: str = "unperturbed",
    perturbed_root: str | Path = DEFAULT_PERTURBED_ROOT,
) -> PCAPaths:
    """Locate the perturbed EIGENSTRAT files for one stdpopsim scenario."""

    scenario_dir = Path(perturbed_root) / dictionary_name / perturbation
    if not scenario_dir.exists():
        raise ValueError(f"Missing perturbed inputs for '{dictionary_name}': {scenario_dir}")

    dataset_dir = scenario_dir
    if not all((scenario_dir / name).exists() for name in ("combined.geno", "combined.snp", "combined.ind", "combined.pops")):
        resample_dirs = sorted(
            path
            for path in scenario_dir.iterdir()
            if path.is_dir() and re.fullmatch(r"resample_\d{4}", path.name)
        )
        if not resample_dirs:
            missing_text = ", ".join(
                str(scenario_dir / name) for name in ("combined.geno", "combined.snp", "combined.ind", "combined.pops")
            )
            raise ValueError(f"Missing perturbed inputs for '{dictionary_name}': {missing_text}")
        dataset_dir = resample_dirs[0]

    geno = dataset_dir / "combined.geno"
    snp = dataset_dir / "combined.snp"
    ind = dataset_dir / "combined.ind"
    poplist = dataset_dir / "combined.pops"

    missing = [path for path in (geno, snp, ind, poplist) if not path.exists()]
    if missing:
        missing_text = ", ".join(str(path) for path in missing)
        raise ValueError(f"Missing perturbed inputs for '{dictionary_name}': {missing_text}")

    output_dir = Path(DEFAULT_OUTPUT_ROOT) / dictionary_name / perturbation
    output_dir.mkdir(parents=True, exist_ok=True)
    return PCAPaths(
        geno=geno,
        snp=snp,
        ind=ind,
        evec=output_dir / "combined.evec",
        eval=output_dir / "combined.eval",
        log=output_dir / "smartpca.log",
        poplist_path=poplist,
        populations=tuple(line.strip() for line in poplist.read_text().splitlines() if line.strip()),
    )


def _non_holdout_populations(poplist_path: str | Path) -> tuple[str, ...]:
    populations = tuple(line.strip() for line in Path(poplist_path).read_text().splitlines() if line.strip())
    return tuple(population for population in populations if not population.endswith("_holdout"))


def write_smartpca_config(paths: PCAPaths, pca_params: dict, destination: str | Path) -> Path:
    """Write the smartpca parameter file from YAML values and file paths."""

    config_path = Path(destination)
    lines = [
        f"genotypename: {paths.geno}",
        f"snpname: {paths.snp}",
        f"indivname: {paths.ind}",
        f"evecoutname: {paths.evec}",
        f"evaloutname: {paths.eval}",
        f"poplistname: {paths.poplist_path}",
    ]

    handled_keys = {
        "smartpca_executable",
        "genotypename",
        "snpname",
        "indivname",
        "evecoutname",
        "evaloutname",
        "poplistname",
    }
    for key, value in pca_params.items():
        if key in handled_keys:
            continue
        if isinstance(value, bool):
            value = "YES" if value else "NO"
        lines.append(f"{key}: {value}")

    config_path.write_text("\n".join(lines) + "\n")
    return config_path


def run_smartpca(paths: PCAPaths, pca_params: dict) -> Path:
    """Execute smartpca on the preprocessed dataset."""

    executable = os.environ.get(
        "SMARTPCA_EXECUTABLE",
        str(pca_params.get("smartpca_executable", "smartpca")),
    )
    par_path = write_smartpca_config(paths, pca_params, paths.log.with_suffix(".par"))
    with paths.log.open("w") as log_handle:
        subprocess.run(
            [str(executable), "-p", str(par_path)],
            check=True,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
    return paths.evec


def load_evec_file(evec_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse a smartpca .evec file into arrays."""

    evec_file = Path(evec_path)
    with evec_file.open() as handle:
        eigenvalues_line = handle.readline().strip()
        eigenvalues = np.array([float(value) for value in eigenvalues_line.split()[1:]])

    frame = pd.read_csv(evec_file, sep=r"\s+", skiprows=1, header=None)
    ids = frame.iloc[:, 0].to_numpy()
    populations = frame.iloc[:, -1].to_numpy()
    eigenvectors = frame.iloc[:, 1:-1].to_numpy(dtype=float)
    return eigenvalues, eigenvectors, ids, populations


def load_pca_result(paths: PCAPaths) -> PCAResult:
    """Load smartpca output arrays and keep the associated file paths."""

    eigenvalues, eigenvectors, ids, populations = load_evec_file(paths.evec)
    return PCAResult(
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        ids=ids,
        populations=populations,
        paths=paths,
    )


def variance_contributions(eval_path: str | Path, top_k: int) -> np.ndarray:
    """Return the explained-variance share of the first top_k eigenvalues."""

    eigenvalues = np.array([float(line.strip()) for line in Path(eval_path).read_text().splitlines() if line.strip()])
    return eigenvalues[:top_k] / eigenvalues.sum()


def run_pca_stage(
    dictionary_name: str,
    *,
    pca_config_path: str | Path = DEFAULT_PCA_CONFIG_PATH,
    input_root: str | Path = DEFAULT_PERTURBED_ROOT,
    perturbation: str = "unperturbed",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    dry_run: bool = False,
    input_dir: str | Path | None = None,
    timestamp: str | None = None,
    resample_name: str | None = None,
) -> Path:
    """Run the PCA stage for one stdpopsim scenario."""

    started = time.perf_counter()
    pca_params = get_pca_parameters(pca_config_path)
    run_params = dict(pca_params)
    if input_dir is None and timestamp:
        input_dir = Path(input_root) / dictionary_name / perturbation / timestamp
        if resample_name:
            input_dir /= resample_name
    if input_dir is not None:
        source_dir = Path(input_dir)
        input_paths = {
            name: source_dir / name
            for name in ("combined.geno", "combined.snp", "combined.ind", "combined.pops")
        }
        missing = [path for path in input_paths.values() if not path.exists()]
        if missing:
            raise ValueError(f"Missing PCA input files: {', '.join(map(str, missing))}")
        paths = PCAPaths(
            geno=input_paths["combined.geno"],
            snp=input_paths["combined.snp"],
            ind=input_paths["combined.ind"],
            evec=Path(),
            eval=Path(),
            log=Path(),
            poplist_path=input_paths["combined.pops"],
            populations=tuple(
                line.strip()
                for line in input_paths["combined.pops"].read_text().splitlines()
                if line.strip()
            ),
        )
    else:
        paths = find_perturbed_paths(
            dictionary_name,
            perturbation=perturbation,
            perturbed_root=input_root,
        )
    out_dir = Path(output_root) / dictionary_name / perturbation
    if timestamp:
        out_dir /= timestamp
    if resample_name:
        out_dir /= resample_name
    out_dir.mkdir(parents=True, exist_ok=True)
    poplist_path = out_dir / "combined.pops"
    poplist_path.write_text("\n".join(_non_holdout_populations(paths.poplist_path)) + "\n")
    paths = PCAPaths(
        geno=paths.geno,
        snp=paths.snp,
        ind=paths.ind,
        evec=out_dir / "combined.evec",
        eval=out_dir / "combined.eval",
        log=out_dir / "smartpca.log",
        poplist_path=poplist_path,
        populations=_non_holdout_populations(paths.poplist_path),
    )
    output_dir = paths.evec.parent
    par_path = write_smartpca_config(paths, run_params, paths.log.with_suffix(".par"))
    if not dry_run:
        LOGGER.info("Running smartpca for %s%s", dictionary_name, f"/{resample_name}" if resample_name else "")
        run_smartpca(paths, run_params)

    # Persist the exact PCA settings alongside the outputs for reproducibility.
    (output_dir / "inputs.txt").write_text(
        "\n".join(
            [
                str(paths.geno),
                str(paths.snp),
                str(paths.ind),
                str(paths.poplist_path),
            ]
        )
        + "\n"
    )
    (output_dir / "parfile.txt").write_text(str(par_path) + "\n")
    LOGGER.info("PCA complete in %.1fs: %s", time.perf_counter() - started, output_dir)
    return output_dir


def run_pca_for_all_resamples(
    dictionary_name: str,
    *,
    perturbation: str = "unperturbed",
    pca_config_path: str | Path = DEFAULT_PCA_CONFIG_PATH,
    input_root: str | Path = DEFAULT_PERTURBED_ROOT,
    resampled_root: str | Path = DEFAULT_RESAMPLED_ROOT,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    dry_run: bool = False,
    timestamp: str | None = None,
) -> list[Path]:
    if timestamp:
        resample_root = Path(resampled_root) / dictionary_name / timestamp
        resample_dirs = sorted(
            path
            for path in resample_root.iterdir()
            if path.is_dir() and re.fullmatch(r"resample_\d{4}", path.name)
        ) if resample_root.is_dir() else []
        if not resample_dirs:
            raise ValueError(f"No resamples found for timestamp '{timestamp}' in {resample_root}")
        outputs = []
        for index, resample_dir in enumerate(resample_dirs, start=1):
            LOGGER.info("PCA resample %d/%d: %s", index, len(resample_dirs), resample_dir.name)
            input_dir = resample_dir
            if perturbation != "unperturbed":
                input_dir = (
                    Path(input_root)
                    / dictionary_name
                    / perturbation
                    / timestamp
                    / resample_dir.name
                )
            outputs.append(
                run_pca_stage(
                    dictionary_name,
                    pca_config_path=pca_config_path,
                    input_root=input_root,
                    perturbation=perturbation,
                    output_root=output_root,
                    dry_run=dry_run,
                    input_dir=input_dir,
                    timestamp=timestamp,
                    resample_name=resample_dir.name,
                )
            )
        return outputs

    perturbation_root = Path(input_root) / dictionary_name / perturbation
    if not perturbation_root.exists():
        raise ValueError(f"Missing perturbed inputs for '{dictionary_name}': {perturbation_root}")

    resample_dirs = sorted(
        path
        for path in (Path(resampled_root) / dictionary_name).iterdir()
        if path.is_dir() and re.fullmatch(r"resample_\d{4}", path.name)
    )
    if not resample_dirs:
        raise ValueError(
            f"No resample_* directories found for '{dictionary_name}' in {Path(resampled_root) / dictionary_name}"
        )

    outputs: list[Path] = []
    outputs.append(
        run_pca_stage(
            dictionary_name,
            pca_config_path=pca_config_path,
            input_root=input_root,
            perturbation=perturbation,
            output_root=output_root,
            dry_run=dry_run,
        )
    )
    for resample_dir in resample_dirs:
        outputs.append(
            run_pca_stage(
                dictionary_name,
                pca_config_path=pca_config_path,
                input_root=input_root,
                perturbation=f"{perturbation}/{resample_dir.name}",
                output_root=output_root,
                dry_run=dry_run,
            )
        )
    return outputs


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI so this stage mirrors 01_simulate and 02_preprocess."""

    parser = argparse.ArgumentParser(description="Run smartpca on one preprocessed stdpopsim scenario.")
    parser.add_argument(
        "--scenario",
        required=True,
        help="Scenario name shared with stdpopsim preprocessing",
    )
    parser.add_argument("--config", default=str(DEFAULT_PCA_CONFIG_PATH), help="Path to the PCA YAML config")
    parser.add_argument("--input-root", default=str(DEFAULT_PERTURBED_ROOT), help="Root directory containing EIGENSTRAT inputs")
    parser.add_argument(
        "--input-dir",
        help="Use this preprocessed dataset directory directly instead of resolving a perturbation.",
    )
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Root directory for PCA outputs")
    parser.add_argument("--perturbation", default="unperturbed", help="Perturbation name under the scenario directory")
    parser.add_argument("--timestamp", help="Run timestamp for inputs and outputs")
    parser.add_argument("--resample-name", help="Optional resample_XXXX directory")
    parser.add_argument("--all-resamples", action="store_true", help="Run PCA for every resample_* directory under the scenario")
    parser.add_argument("--dry-run", action="store_true", help="Write the par file and metadata without running smartpca")
    add_logging_arguments(parser)
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    configure_stage_logging(
        "05_pca",
        args.scenario,
        args.output_root,
        log_file=args.log_file,
        no_color=args.no_color,
    )
    if args.all_resamples:
        output_dirs = run_pca_for_all_resamples(
            args.scenario,
            perturbation=args.perturbation,
            pca_config_path=args.config,
            input_root=args.input_root,
            resampled_root=DEFAULT_RESAMPLED_ROOT,
            output_root=args.output_root,
            dry_run=args.dry_run,
            timestamp=args.timestamp,
        )
        for output_dir in output_dirs:
            print(output_dir)
    else:
        output_dir = run_pca_stage(
            args.scenario,
            pca_config_path=args.config,
            input_root=args.input_root,
            perturbation=args.perturbation,
            output_root=args.output_root,
            dry_run=args.dry_run,
            input_dir=args.input_dir,
            timestamp=args.timestamp,
            resample_name=args.resample_name,
        )
        print(output_dir)


if __name__ == "__main__":
    main()
