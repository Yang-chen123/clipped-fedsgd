"""Render the figures for each experiment subsection."""

from argparse import ArgumentParser
from pathlib import Path

from matplotlib.lines import Line2D

from render_results import FIGURES
from render_two_benchmarks import (
    COLORS, FAMILIES, OUTPUT, curve, load_results, plot_baselines,
    plot_communication, plot_moment_orders, plot_sensitivity, plt, save,
)

MOMENT_LINESTYLES = ("-", "--", "-.", ":", (0, (5, 1.5, 1, 1.5)))
NOISE_MARKERS = ("o", "s", "^")


def shared_legend(fig, handles, columns):
    fig.legend(handles=handles, loc="outside lower center", ncols=columns,
               frameon=False, fontsize=10.2, handlelength=2.6,
               columnspacing=1.35, handletextpad=0.45)


def plot_common_noise(results):
    fig, ax = plt.subplots(figsize=(6.1, 2.15), layout="constrained")
    curves = results["curves"]
    for (family, label), color in zip(FAMILIES, COLORS):
        curve(ax, curves[f"common_{family}_sigma24", "clipped_P10"], color, label)
    ax.set(xscale="log", xlabel="Local iterations", ylabel=r"Running residual $\mathcal{R}_t$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              borderaxespad=0.2, frameon=False, fontsize=7.5)
    return fig


def plot_orders(results):
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.42), layout="constrained")
    curves = results["curves"]
    for ax, (family, label) in zip(axes, FAMILIES):
        plot_moment_orders(ax, curves, family)
        for line, linestyle in zip(ax.lines, MOMENT_LINESTYLES):
            line.set(linestyle=linestyle, linewidth=1.25)
        ax.set(title=label, xscale="log", xlabel=r"Local iteration, $t$")
    axes[0].set_ylabel(r"Running residual $\mathcal{R}_t$")
    shared_legend(fig, axes[0].lines, columns=5)
    return fig


def plot_baseline_panels(results):
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 3.56), layout="constrained")
    plot_baselines(axes, results, show_legend=False)
    for ax in axes[1]:
        ax.set_xticks(range(3), labels=["Clipped\nmean", "Unclipped\nmean", "Median\nof means"])
        ax.tick_params(axis="x", labelsize=plt.rcParams["xtick.labelsize"])

    method_keys = [
        Line2D([], [], color=color, linewidth=1.5, label=label)
        for color, label in zip(COLORS, ("Clipped FedSGD", "Unclipped Local SGD"))
    ]
    statistic_keys = [
        Line2D([], [], color="0.2", linestyle="-", marker="o", markersize=3,
               label="Median"),
        Line2D([], [], color="0.2", linestyle="--", marker="s", markersize=3,
               label="95th percentile"),
        axes[1, 0].errorbar([float("nan")], [float("nan")], yerr=[1],
                            fmt="none", ecolor="0.2", capsize=2.5,
                            label="Interquartile range"),
    ]
    shared_legend(fig, method_keys + statistic_keys, columns=5)
    return fig


def plot_communication_and_sensitivity(results):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 4.44), layout="constrained")
    plot_communication(axes[0], results)
    axes[0, 0].set_xticks([250, 500, 1000, 5000],
                         labels=["250", "500", "1,000", "5,000"])
    axes[0, 1].set_xticks([3000, 15000, 30000, 60000],
                         labels=["3,000", "15,000", "30,000", "60,000"])
    plot_sensitivity(axes[1], results)
    axes[1, 0].set_title("Clipping threshold")
    axes[1, 1].set_title("Client heterogeneity")
    for ax in axes.flat:
        lines = [series.lines[0] for series in ax.containers] if ax.containers else ax.lines
        for line, marker in zip(lines, NOISE_MARKERS):
            line.set(marker=marker, markersize=3.5)
    shared_legend(fig, axes[0, 1].lines, columns=3)
    return fig


def render_section(folder, name, output_dir, *, include_common_noise):
    results = load_results(folder)
    if include_common_noise:
        save(plot_common_noise(results), f"{name}_common_noise", output_dir=output_dir)
    for plot, suffix in ((plot_orders, "moment_orders"),
                         (plot_baseline_panels, "baselines"),
                         (plot_communication_and_sensitivity, "communication_and_sensitivity")):
        save(plot(results), f"{name}_{suffix}", output_dir=output_dir)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        help="Write the six manuscript figures to this directory.")
    args = parser.parse_args()
    output_dir = args.output_dir or FIGURES
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral"], "font.size": 10.5,
        "mathtext.fontset": "stix", "axes.titlesize": 11.2, "axes.labelsize": 10.5,
        "xtick.labelsize": 9.4, "ytick.labelsize": 9.4,
        "axes.linewidth": 0.6, "axes.axisbelow": True,
        "axes.grid": True, "grid.alpha": 0.24, "grid.linewidth": 0.55,
        "pdf.fonttype": 42,
    })
    render_section(OUTPUT, "trigonometric", output_dir,
                   include_common_noise=args.output_dir is None)
    render_section(OUTPUT / "regularized_half_init", "least_squares_half_init",
                   output_dir, include_common_noise=args.output_dir is None)


if __name__ == "__main__":
    main()
