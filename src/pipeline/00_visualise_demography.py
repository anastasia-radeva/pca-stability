from __future__ import annotations

import argparse
from pathlib import Path

import demesdraw
import matplotlib
import matplotlib.pyplot as plt
import stdpopsim
import yaml
from matplotlib.patches import FancyArrowPatch, PathPatch
from demesdraw.tubes import find_positions

try:
    from .common import DEFAULT_PGF_TEX_SYSTEM, add_pgf_arguments, save_pgf_figure
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline.common import DEFAULT_PGF_TEX_SYSTEM, add_pgf_arguments, save_pgf_figure


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "conf" / "parameters" / "stdpopsim.yml"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "00_visualise_demography"
MODEL_TITLES = {
    "OutOfAfrica_3G09": "Three-population out-of-Africa",
    "AncientEurope_4A21": "Multi-population model\nof ancient Europe",
    "PapuansOutOfAfrica_10J19": "Out-of-Africa with archaic\nadmixture into Papuans",
}

matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 18,
        "text.color": "#1c275a",
        "axes.labelcolor": "#1c275a",
        "xtick.color": "#1c275a",
        "ytick.color": "#1c275a",
        "axes.titlesize": 20,
        "axes.labelsize": 18,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
    }
)


def load_scenarios(config_path: str | Path) -> dict[str, dict]:
    with Path(config_path).open() as handle:
        scenarios = yaml.safe_load(handle)
    if not isinstance(scenarios, dict):
        raise ValueError(f"Expected a scenario mapping in {config_path}.")
    return scenarios

def draw_clean_ancestry_arrows(
        ax,
        graph,
        positions,
        colors,
):
    """Draw horizontal ancestry arrows ending at descendant tubes."""

    for deme in graph.demes:
        if not deme.ancestors:
            continue

        for ancestor_name in deme.ancestors:
            ancestor = graph[ancestor_name]

            # Deme origin time.
            time = deme.start_time

            # Tube widths at the split.
            ancestor_size = ancestor.size_at(time)
            descendant_size = deme.epochs[0].start_size

            x_ancestor = positions[ancestor_name]
            x_descendant = positions[deme.name]

            direction = 1 if x_descendant > x_ancestor else -1

            # Start at ancestor tube edge.
            x_start = (
                    x_ancestor
                    + direction * ancestor_size / 2
            )

            # End at descendant tube edge.
            x_end = (
                    x_descendant
                    - direction * descendant_size / 2
            )

            arrow = FancyArrowPatch(
                (x_start, time),
                (x_end, time),
                arrowstyle="-|>",
                mutation_scale=10,
                linewidth=1.2,
                color=colors[ancestor_name],
                shrinkA=0,
                shrinkB=0,
                zorder=10,
            )

            ax.add_patch(arrow)

def plot_demographic_model(
    scenario_name: str,
    scenario: dict,
    *,
    output_root: str | Path,
    tex_system: str = DEFAULT_PGF_TEX_SYSTEM,
) -> list[Path]:
    if scenario.get("source") == "eigenstrat":
        raise ValueError(f"Scenario '{scenario_name}' uses empirical data and has no demographic model.")
    colors = scenario.get("population_colors")
    if not isinstance(colors, dict) or not all(
        isinstance(population, str)
        and isinstance(color, str)
        and matplotlib.colors.is_color_like(color)
        for population, color in colors.items()
    ):
        raise ValueError(f"Scenario '{scenario_name}' has an invalid population_colors mapping.")

    species = stdpopsim.get_species(str(scenario["species"]))
    model = species.get_demographic_model(str(scenario["model"]))
    graph = model.model.to_demes()
    graph_demes = {deme.name for deme in graph.demes}
    missing_colors = sorted(graph_demes.difference(colors))
    if missing_colors:
        raise ValueError(
            f"Scenario '{scenario_name}' has no configured colors for model demes: "
            f"{', '.join(missing_colors)}."
        )

    figure_width = max(5.8, 0.50 * len(graph_demes) + 1.6)
    figure, axes = plt.subplots(
        figsize=(figure_width, figure_width * 0.9),
        layout="constrained",
    )
    positions = find_positions(graph)

    demesdraw.tubes(
        graph,
        ax=axes,
        colours={
            deme: colors[deme]
            for deme in graph_demes
        },
        log_time=True,
        title=MODEL_TITLES.get(
            str(scenario["model"]),
            str(scenario["model"]),
        ),
        seed=1,

    )
    # Remove the white outline halo that creates seams at epoch size changes.
    for patch in list(axes.patches):
        if isinstance(patch, FancyArrowPatch):
            patch.remove()
        elif isinstance(patch, PathPatch) and patch.get_zorder() == 1:
            patch.set_path_effects([])

    draw_clean_ancestry_arrows(
        axes,
        graph,
        positions,
        colors,
    )

    axes.set_ylabel("Time (Generations)")
    if len(graph_demes) > 5:
        plt.setp(axes.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    output_dir = Path(output_root) / scenario_name
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_dir / f"{scenario['model']}.pdf",
        output_dir / f"{scenario['model']}.png",
        output_dir / f"{scenario['model']}.pgf",
        output_dir / f"{scenario['model']}.svg",
    ]
    figure.savefig(outputs[0], bbox_inches="tight", pad_inches=0.15)
    figure.savefig(outputs[1], dpi=180, bbox_inches="tight", pad_inches=0.15)
    save_pgf_figure(
        figure,
        outputs[2],
        tex_system=tex_system,
        reference_font_size=18,
    )
    figure.savefig(outputs[3], bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot stdpopsim demographic models with configured population colors."
    )
    parser.add_argument(
        "--scenario",
        action="append",
        help="Scenario key from stdpopsim.yml; repeat to select multiple. Defaults to simulated scenarios.",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    add_pgf_arguments(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    scenarios = load_scenarios(args.config)
    selected = args.scenario or [
        name for name, scenario in scenarios.items() if scenario.get("source") != "eigenstrat"
    ]
    unknown = sorted(set(selected).difference(scenarios))
    if unknown:
        raise ValueError(f"Unknown scenario(s): {', '.join(unknown)}.")

    for scenario_name in selected:
        outputs = plot_demographic_model(
            scenario_name,
            scenarios[scenario_name],
            output_root=args.output_root,
            tex_system=args.tex_system,
        )
        for output in outputs:
            print(output)


if __name__ == "__main__":
    main()
