import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import os
import re

SCRIPT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(SCRIPT_DIR.parent / ".cache" / "matplotlib"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
from matplotlib import font_manager
import matplotlib as mpl

font_path = "/Users/anastasia/Library/Fonts/LibreFranklin-Regular.otf"

font_manager.fontManager.addfont(font_path)

prop = font_manager.FontProperties(fname=font_path)

mpl.rcParams["font.family"] = prop.get_name()
mpl.rcParams["mathtext.default"] = "regular"

SEED = 42
rng = np.random.default_rng(SEED)

COMBINED_OUTPUT = SCRIPT_DIR / "pca_sample_selection_incremental_scenarios.pdf"
PRESENTATION_OUTPUT_DIR = SCRIPT_DIR / "introductory_presentation_plot_pdfs"
SCENARIO_PAIR_OUTPUT_DIR = PRESENTATION_OUTPUT_DIR / "scenario_pairs"
INDIVIDUAL_PANEL_OUTPUT_DIR = PRESENTATION_OUTPUT_DIR / "individual_panels"


def safe_filename(value):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    cleaned = cleaned.strip("._-").lower()
    return cleaned or "plot"


def make_pop(mean, cov, n, label):
    X = rng.multivariate_normal(mean, cov, n)
    y = np.repeat(label, n)
    return X, y


cov = np.array([[0.18, 0.05], [0.05, 0.14]])

XA, yA = make_pop([0.0, 0.0], cov, 80, "Pop A")
XB, yB = make_pop([3.0, 0.15], cov, 80, "Pop B")
XC, yC = make_pop([1.35, 2.15], cov, 80, "Pop C")

X_full = np.vstack([XA, XB, XC])
y_full = np.concatenate([yA, yB, yC])

colors = {
    "Pop A": "#74A12E",
    "Pop B": "#FB7A2A",
    "Pop C": "#E9AEB2",
}


# ---------------------------------------------------------
# Fixed baseline cohort
# ---------------------------------------------------------
idx_A = rng.choice(np.where(y_full == "Pop A")[0], 55, replace=False)
idx_B = rng.choice(np.where(y_full == "Pop B")[0], 55, replace=False)
idx_C = rng.choice(np.where(y_full == "Pop C")[0], 55, replace=False)

baseline_idx = np.concatenate([idx_A, idx_B])

X_base = X_full[baseline_idx]
y_base = y_full[baseline_idx]


# ---------------------------------------------------------
# PCA helpers
# ---------------------------------------------------------
def fit_reference_pca(X_ref, X_all=None):
    scaler = StandardScaler()
    X_ref_scaled = scaler.fit_transform(X_ref)

    pca = PCA(n_components=2)
    pca.fit(X_ref_scaled)

    if X_all is None:
        Z = pca.transform(X_ref_scaled)
    else:
        Z = pca.transform(scaler.transform(X_all))

    return Z, pca, scaler


def remove_edge_individuals(X, y, pop="Pop A", fraction=0.35):
    remove = np.zeros(len(y), dtype=bool)

    idx = np.where(y == pop)[0]
    center = X[idx].mean(axis=0)
    dist = np.linalg.norm(X[idx] - center, axis=1)

    n_remove = int(fraction * len(idx))
    remove_idx = idx[np.argsort(dist)[-n_remove:]]

    remove[remove_idx] = True
    X_ref = X[~remove]

    return X_ref, remove


# ---------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------
def plot_input_space(ax, X, y, title, excluded_mask=None):
    for pop in np.unique(y):
        idx = y == pop
        ax.scatter(
            X[idx, 0],
            X[idx, 1],
            s=28,
            alpha=0.9,
            color=colors[pop],
        )

    if excluded_mask is not None:
        ax.scatter(
            X[excluded_mask, 0],
            X[excluded_mask, 1],
            s=70,
            facecolors="none",
            edgecolors="black",
            linewidths=1.4,
        )

    ax.axhline(0, linewidth=0.4, color="0.75")
    ax.axvline(0, linewidth=0.4, color="0.75")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_aspect("auto")


def plot_pca_space(ax, Z, y, pca, title, projected_mask=None):
    for pop in np.unique(y):
        idx = y == pop
        ax.scatter(
            Z[idx, 0],
            Z[idx, 1],
            s=28,
            alpha=0.9,
            color=colors[pop],
        )

    if projected_mask is not None:
        ax.scatter(
            Z[projected_mask, 0],
            Z[projected_mask, 1],
            s=70,
            facecolors="none",
            edgecolors="black",
            linewidths=1.4,
        )

    eigvals = pca.explained_variance_
    arrow_lengths = 0.75 * np.sqrt(eigvals / eigvals.max())
    origin = np.array([0.0, 0.0])

    ax.arrow(
        origin[0],
        origin[1],
        arrow_lengths[0],
        0,
        head_width=0.08,
        length_includes_head=True,
        linewidth=1.7,
        color="black",
    )

    ax.arrow(
        origin[0],
        origin[1],
        0,
        arrow_lengths[1],
        head_width=0.08,
        length_includes_head=True,
        linewidth=1.7,
        color="black",
    )

    ax.text(
        origin[0] + arrow_lengths[0] * 1.08,
        origin[1],
        r"$\lambda_1$",
        fontsize=9,
        )

    ax.text(
        origin[0],
        origin[1] + arrow_lengths[1] * 1.15,
        r"$\lambda_2$",
        fontsize=9,
        )

    ax.axhline(0, linewidth=0.4, color="0.75")
    ax.axvline(0, linewidth=0.4, color="0.75")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(r"$\mathrm{PC}_1$")
    ax.set_ylabel(r"$\mathrm{PC}_2$")
    ax.set_aspect("auto")


def build_scenario_pca(scenario):
    Z, pca, _ = fit_reference_pca(
        scenario["X_ref"],
        X_all=scenario["X_display"],
    )
    return Z, pca


def make_legend_handles():
    return [
        plt.Line2D([0], [0], marker="o", linestyle="", color=colors["Pop A"], label="Pop A"),
        plt.Line2D([0], [0], marker="o", linestyle="", color=colors["Pop B"], label="Pop B"),
        plt.Line2D([0], [0], marker="o", linestyle="", color=colors["Pop C"], label="Pop C"),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor="none",
            markeredgecolor="black",
            color="black",
            label="not used to fit PCA",
        ),
    ]


def add_legend(fig):
    fig.legend(
        handles=make_legend_handles(),
        loc="lower center",
        ncol=4,
        frameon=False,
    )


def apply_limits(ax, limits):
    xlim, ylim = limits
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("auto")


def scenario_file_stem(index, scenario):
    return f"{index + 1:02d}_{safe_filename(scenario['title'])}"


def save_scenario_pair_pdf(index, scenario, input_limits, pca_limits):
    Z, pca = build_scenario_pca(scenario)
    fig, pair_axes = plt.subplots(nrows=1, ncols=2, figsize=(10, 4.2))

    plot_input_space(
        pair_axes[0],
        scenario["X_display"],
        scenario["y_display"],
        scenario["title"] + "\nInput space",
        excluded_mask=scenario["projected_mask"],
    )
    plot_pca_space(
        pair_axes[1],
        Z,
        scenario["y_display"],
        pca,
        scenario["title"] + "\nPCA coordinates",
        projected_mask=scenario["projected_mask"],
    )

    apply_limits(pair_axes[0], input_limits)
    apply_limits(pair_axes[1], pca_limits)
    #add_legend(fig)
    fig.tight_layout(rect=[0, 0.13, 1, 1])

    output_path = SCENARIO_PAIR_OUTPUT_DIR / f"{scenario_file_stem(index, scenario)}.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_individual_panel_pdfs(index, scenario, input_limits, pca_limits):
    Z, pca = build_scenario_pca(scenario)
    output_paths = []

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    plot_input_space(
        ax,
        scenario["X_display"],
        scenario["y_display"],
        scenario["title"] + "\nInput space",
        excluded_mask=scenario["projected_mask"],
    )
    apply_limits(ax, input_limits)
    #add_legend(fig)
    fig.tight_layout(rect=[0, 0.18, 1, 1])
    output_path = INDIVIDUAL_PANEL_OUTPUT_DIR / f"{scenario_file_stem(index, scenario)}_input_space.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    output_paths.append(output_path)

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    plot_pca_space(
        ax,
        Z,
        scenario["y_display"],
        pca,
        scenario["title"] + "\nPCA coordinates",
        projected_mask=scenario["projected_mask"],
    )
    apply_limits(ax, pca_limits)
    #add_legend(fig)
    fig.tight_layout(rect=[0, 0.18, 1, 1])
    output_path = INDIVIDUAL_PANEL_OUTPUT_DIR / f"{scenario_file_stem(index, scenario)}_pca_coordinates.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    output_paths.append(output_path)

    return output_paths


# ---------------------------------------------------------
# Scenarios
# ---------------------------------------------------------
scenarios = []

scenarios.append(
    {
        #"title": "Baseline: balanced A/B sample",
        "title":"",
        "X_display": X_base,
        "y_display": y_base,
        "X_ref": X_base,
        "projected_mask": None,
        "group": "two_pop",
    }
)

A_base = np.where(y_base == "Pop A")[0]
B_base = np.where(y_base == "Pop B")[0]

under_A = rng.choice(A_base, 15, replace=False)
idx_under = np.concatenate([under_A, B_base])

X_under = X_base[idx_under]
y_under = y_base[idx_under]

scenarios.append(
    {
        #"title": "Perturbation: fewer Pop A samples",
        "title":"",
        "X_display": X_under,
        "y_display": y_under,
        "X_ref": X_under,
        "projected_mask": None,
        "group": "two_pop",
    }
)

X_ref_excl, excluded_mask = remove_edge_individuals(
    X_base,
    y_base,
    pop="Pop A",
    fraction=0.35,
)

scenarios.append(
    {
        #"title": "Perturbation: selected Pop A samples removed",
        "title":"",
        "X_display": X_base,
        "y_display": y_base,
        "X_ref": X_ref_excl,
        "projected_mask": excluded_mask,
        "group": "two_pop",
    }
)

extra_A = rng.choice(A_base, 85, replace=True)
idx_over = np.concatenate([A_base, extra_A, B_base])

X_over = X_base[idx_over]
y_over = y_base[idx_over]

scenarios.append(
    {
        #"title": "Perturbation: more Pop A samples",
        "title":"",
        "X_display": X_over,
        "y_display": y_over,
        "X_ref": X_over,
        "projected_mask": None,
        "group": "two_pop",
    }
)

X_three = np.vstack([X_base, X_full[idx_C]])
y_three = np.concatenate([y_base, y_full[idx_C]])

scenarios.append(
    {
        #"title": "Perturbation: Pop C added",
        "title":"",
        "X_display": X_three,
        "y_display": y_three,
        "X_ref": X_three,
        "projected_mask": None,
        "group": "three_pop",
    }
)

ref_mask = y_three != "Pop C"
projected_pop_mask = y_three == "Pop C"

scenarios.append(
    {
        #"title": "Reference PCA without Pop C; Pop C projected",
        "title":"",
        "X_display": X_three,
        "y_display": y_three,
        "X_ref": X_three[ref_mask],
        "projected_mask": projected_pop_mask,
        "group": "three_pop",
    }
)


# ---------------------------------------------------------
# Plot
# ---------------------------------------------------------
fig, axes = plt.subplots(
    nrows=len(scenarios),
    ncols=2,
    figsize=(10, 3.2 * len(scenarios)),
)

for row, scenario in enumerate(scenarios):
    Z, pca = build_scenario_pca(scenario)

    plot_input_space(
        axes[row, 0],
        scenario["X_display"],
        scenario["y_display"],
        scenario["title"] + "\nInput space",
        excluded_mask=scenario["projected_mask"],
        )

    plot_pca_space(
        axes[row, 1],
        Z,
        scenario["y_display"],
        pca,
        scenario["title"] + "\nPCA coordinates",
        projected_mask=scenario["projected_mask"],
        )


# ---------------------------------------------------------
# Match scales within two-population and three-population groups
# ---------------------------------------------------------
def set_group_limits(axes, scenarios, group_name):
    rows = [i for i, s in enumerate(scenarios) if s["group"] == group_name]

    selected_axes = []
    for row in rows:
        selected_axes.append(axes[row, 0])
        selected_axes.append(axes[row, 1])

    xmin = min(ax.get_xlim()[0] for ax in selected_axes)
    xmax = max(ax.get_xlim()[1] for ax in selected_axes)
    ymin = min(ax.get_ylim()[0] for ax in selected_axes)
    ymax = max(ax.get_ylim()[1] for ax in selected_axes)

    maxrange = max(xmax - xmin, ymax - ymin)

    xmid = (xmin + xmax) / 2
    ymid = (ymin + ymax) / 2

    xmin = xmid - maxrange / 2
    xmax = xmid + maxrange / 2
    ymin = ymid - maxrange / 2
    ymax = ymid + maxrange / 2

    for ax in selected_axes:
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("auto")


set_group_limits(axes, scenarios, "two_pop")
set_group_limits(axes, scenarios, "three_pop")

axis_limits = [
    (
        (axes[row, 0].get_xlim(), axes[row, 0].get_ylim()),
        (axes[row, 1].get_xlim(), axes[row, 1].get_ylim()),
    )
    for row in range(len(scenarios))
]


# ---------------------------------------------------------
# Legend and export
# ---------------------------------------------------------
#add_legend(fig)

fig.suptitle(
    "Sample Composition Changes the PCA Coordinate System",
    fontsize=16,
    y=0.995,
)

fig.tight_layout(rect=[0, 0.035, 1, 0.98])

fig.savefig(COMBINED_OUTPUT, bbox_inches="tight")
plt.close(fig)

written_paths = [COMBINED_OUTPUT]
for index, scenario in enumerate(scenarios):
    input_limits, pca_limits = axis_limits[index]
    written_paths.append(save_scenario_pair_pdf(index, scenario, input_limits, pca_limits))
    written_paths.extend(save_individual_panel_pdfs(index, scenario, input_limits, pca_limits))

for path in written_paths:
    print(path)
