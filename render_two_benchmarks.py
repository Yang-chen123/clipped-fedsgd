"""Make the four manuscript figures from the two saved experiment suites."""

from collections import defaultdict
import csv

import numpy as np

from render_results import COLORS, FAMILIES, OUTPUT, P_COLORS, plt, quantile_bar, save


CASE_TITLES = ("5.1  Trigonometric objectives", "5.2  Regularized least squares")


def read_rows(folder, filename):
    with (folder / f"{filename}.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_results(folder):
    curves = defaultdict(list)
    for row in read_rows(folder, "curves"):
        curves[row["group"], row["method"]].append(row)
    return {
        "curves": curves,
        "summary": {(r["group"], r["method"]): r for r in read_rows(folder, "summary")},
        "budget": {(r["group"], r["method"]): r for r in read_rows(folder, "communication_budgets")
                   if int(r["communication_budget"]) == 250},
    }


def curve(ax, rows, color, label):
    times, lower, center, upper = np.array(
        [[float(row[k]) for row in rows] for k in ("t", "q25", "median", "q75")]
    )
    checkpoints = np.unique(np.searchsorted(times, np.geomspace(times[0], times[-1], 320)))
    ax.fill_between(times[checkpoints], lower[checkpoints], upper[checkpoints], color=color, alpha=0.10)
    ax.plot(times[checkpoints], center[checkpoints], color=color, lw=0.95, label=label)


def plot_moment_orders(ax, curves, family, method="p_dependent_exponents"):
    for p, color in zip((1.2, 1.4, 1.6, 1.8, 2.0), P_COLORS):
        curve(ax, curves[f"schedule_{family}_p{p:.1f}", method], color, rf"$p={p:.1f}$")


def plot_schedules(axes, results, show_legend, *, include_common=True):
    methods = ("common_schedule", "p_dependent_exponents") if include_common else ("p_dependent_exponents",)
    for j, (family, title) in enumerate(FAMILIES):
        curves = results["curves"]
        axes[0, j].set_title(title)
        for nu, color in zip((1.5, 1.7, 3), COLORS):
            group = f"common_{family}_sigma24" if nu == 1.7 else f"tail_{family}_nu{nu:g}"
            curve(axes[0, j], curves[group, "clipped_P10"], color, rf"$\nu={nu:g}$")
        for i, method in enumerate(methods, start=1):
            plot_moment_orders(axes[i, j], curves, family, method)
        axes[-1, j].set_xlabel("Local iterations")
    for ax in axes.flat:
        ax.set_xscale("log")
    axes[0, 0].set_ylabel(r"Varying $\nu$")
    if include_common:
        axes[1, 0].set_ylabel("Common exponents")
    axes[-1, 0].set_ylabel(r"$p$-dependent exponents")
    if show_legend:
        axes[0, 0].legend(loc="lower left", frameon=False, fontsize=6.8)
        axes[-1, 0].legend(loc="lower left", frameon=False, fontsize=6.8)


def plot_baselines(axes, results, show_legend):
    scales = (2.4, 24, 240)
    for j, (family, title) in enumerate(FAMILIES):
        summary = results["summary"]
        ablation, baseline = axes[:, j]
        ablation.set_title(title)
        for method, color, name in zip(("clipped_P10", "unclipped_P10"), COLORS, ("Clipped", "Unclipped")):
            rows = [summary[f"common_{family}_sigma{s:g}", method] for s in scales]
            ablation.plot(scales, [float(r["final_median"]) for r in rows],
                          "o-", color=color, ms=3, label=name)
            ablation.plot(scales, [float(r["final_q95"]) for r in rows], "s--", color=color, ms=3)
        ablation.set(xscale="log", yscale="log", xlabel=r"Moment scale $\sigma$")
        ablation.set_xticks(scales, labels=["2.4", "24", "240"])

        for i, method in enumerate(("clipped_mean", "unclipped_mean", "coordinate_MOM")):
            row = summary[f"robust_{family}", method]
            quantile_bar(baseline, [i], [row], color=COLORS[i], label="_nolegend_")
            baseline.plot(i, float(row["final_q95"]), "s", ms=3, color=COLORS[i])
        baseline.set_xticks(range(3), labels=["Clipped", "Unclipped", "MoM"])
        baseline.tick_params(axis="x", labelsize=6.9)
    if show_legend:
        axes[0, 0].legend(frameon=False, fontsize=6.8, loc="upper left")
    for ax in axes[:, 0]:
        ax.set_ylabel("Terminal residual")


def benchmark_blocks(first, second, panel_rows, figsize, plot, name):
    fig = plt.figure(figsize=figsize, layout="constrained")
    blocks = fig.subfigures(2, 1, hspace=0.055)
    for index, (block, title, results) in enumerate(zip(blocks, CASE_TITLES, (first, second))):
        block.suptitle(title, fontsize=10.5, fontweight="semibold")
        plot(block.subplots(panel_rows, 3), results, show_legend=index == 0)
    save(fig, name)


def plot_communication(axes, results, title_prefix=""):
    methods = [f"clipped_P{p}" for p in (1, 5, 10, 20)]
    fixed_queries, fixed_rounds = axes
    for (family, title), color in zip(FAMILIES, COLORS):
        group = f"common_{family}_sigma24"
        summary = [results["summary"][group, method] for method in methods]
        budget = [results["budget"][group, method] for method in methods]
        quantile_bar(fixed_queries, [int(row["communications"]) for row in summary], summary,
                     color=color, label=title)
        fixed_rounds.plot([int(row["oracle_queries"]) for row in budget],
                          [float(row["residual_median"]) for row in budget], "o-",
                          lw=1.1, ms=3, label=title, color=color)
    fixed_queries.set(title=f"{title_prefix}60,000 gradient queries", xscale="log",
                      xlabel="Communication rounds", ylabel="Terminal residual")
    fixed_rounds.set(title=f"{title_prefix}250 communication rounds", xscale="log",
                     xlabel="Gradient queries", ylabel="Median residual")


def communication(first, second):
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 4.5), layout="constrained")
    for row, results, title in zip(axes, (first, second), CASE_TITLES):
        plot_communication(row, results, title_prefix=f"{title} · ")
    axes[0, 0].legend(frameon=False, fontsize=7.2)
    save(fig, "matched_benchmarks_communication")


def plot_sensitivity(axes, results):
    cases = [
        (r"Clipping multiplier $c$", [0.5, 1, 2], ["clip_half", "clipped_P10", "clip_double"]),
        (r"Heterogeneity multiplier $h$", [0, 1, 2], ["homogeneous", "clipped_P10", "heterogeneity_double"]),
    ]
    for ax, (axis_label, values, methods) in zip(axes, cases):
        for (family, title), color in zip(FAMILIES, COLORS):
            rows = [results["summary"][f"common_{family}_sigma24", m] for m in methods]
            quantile_bar(ax, values, rows, color=color, label=title)
        ax.set(xticks=values, xlabel=axis_label, ylabel="Terminal residual")


def sensitivity(first, second):
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 4.3), layout="constrained")
    for row, results, title in zip(axes, (first, second), CASE_TITLES):
        plot_sensitivity(row, results)
        for ax in row:
            ax.set_title(title)
    axes[0, 0].legend(frameon=False, fontsize=7.2)
    save(fig, "matched_benchmarks_sensitivity")


def main():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.19, "pdf.fonttype": 42})
    first = load_results(OUTPUT)
    second = load_results(OUTPUT / "regularized_all_noise")
    benchmark_blocks(first, second, 3, (9.3, 8.6), plot_schedules, "matched_benchmarks_noise_and_schedules")
    benchmark_blocks(first, second, 2, (9.3, 6.3), plot_baselines, "matched_benchmarks_clipping_and_baselines")
    communication(first, second)
    sensitivity(first, second)


if __name__ == "__main__":
    main()
