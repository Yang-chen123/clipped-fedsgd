"""Compare client counts on the paper's trigonometric benchmark."""

import csv
import json
from pathlib import Path
import sys
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "clipped-fedsgd-github" / "numerical_revision_asymmetric"))
from run_experiments import default_config, method, problem, simulate_group


CLIENT_COUNTS = (12, 24, 48)
RUNS = 100
HORIZON = 5000
QUERY_BUDGET = 60000
BASE_LEVEL = 2.88
MASTER_SEED = 20261211
DESIGN = {
    "family": "student_t",
    "p": 1.4,
    "nu": 1.7,
    "sigma": 24.0,
    "trials": RUNS,
    "T": HORIZON,
    "batch": 1,
    "methods": [method("clipped_P10", period=10)],
}


def plot_comparison(results):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "font.size": 11,
        "mathtext.fontset": "stix",
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.alpha": 0.23,
        "pdf.fonttype": 42,
    })
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.35), sharey=True, layout="constrained")
    colors = ("#0072B2", "#D55E00", "#009E73")
    lines = ("-", "--", "-.")
    steps = np.arange(1, HORIZON + 1)
    for (count, residuals), color, line in zip(results.items(), colors, lines):
        q25, median, q75 = np.quantile(residuals, (0.25, 0.5, 0.75), axis=0)
        within_budget = steps <= QUERY_BUDGET // count
        for ax, x, mask in (
            (axes[0], steps, slice(None)),
            (axes[1], count * steps, within_budget),
        ):
            ax.fill_between(x[mask], q25[mask], q75[mask], color=color, alpha=0.12, linewidth=0)
            ax.plot(x[mask], median[mask], color=color, linestyle=line, linewidth=1.6, label=rf"$M={count}$")
    axes[0].set(
        title="Fixed local-iteration horizon",
        xlabel="Local iterations per client",
        ylabel=r"Running stationarity residual $\mathcal{R}_t$",
        xlim=(0, HORIZON),
    )
    axes[1].set(
        title="Fixed gradient-query budget",
        xlabel="Total stochastic gradient queries",
        xlim=(0, QUERY_BUDGET),
    )
    axes[1].set_xticks([0, 15000, 30000, 45000, 60000], labels=["0", "15,000", "30,000", "45,000", "60,000"])
    axes[0].legend(loc="upper right", frameon=False)
    figure.savefig(HERE / "client_count_comparison.pdf", bbox_inches="tight")
    figure.savefig(HERE / "client_count_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def summarize(results):
    rows = []
    for count, residuals in results.items():
        for comparison, t in (
            ("fixed_local_iterations", HORIZON),
            ("fixed_gradient_queries", QUERY_BUDGET // count),
        ):
            sample = residuals[:, t - 1]
            q25, median, q75, q95 = np.quantile(sample, (0.25, 0.5, 0.75, 0.95))
            bootstrap = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, count, t]))
            boot_medians = np.median(sample[bootstrap.integers(RUNS, size=(5000, RUNS))], axis=1)
            ci_low, ci_high = np.quantile(boot_medians, (0.025, 0.975))
            rows.append({
                "comparison": comparison,
                "clients": count,
                "local_iterations": t,
                "gradient_queries": count * t,
                "communication_rounds": t // 10,
                "initial_residual": residuals[0, 0],
                "q25": q25,
                "median": median,
                "q75": q75,
                "q95": q95,
                "median_ci_low": ci_low,
                "median_ci_high": ci_high,
            })
    with (HERE / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    config = default_config()
    q, base_phases = problem(config)
    np.testing.assert_array_equal(base_phases.shape, (12, config["dim"]))
    seeds = np.random.SeedSequence(MASTER_SEED).spawn(len(CLIENT_COUNTS))
    metadata = {
        "design": DESIGN,
        "base_clipping_level": BASE_LEVEL,
        "client_counts": CLIENT_COUNTS,
        "fixed_gradient_query_budget": QUERY_BUDGET,
        "master_seed": MASTER_SEED,
        "phase_seed": config["phase_seed"],
        "client_objectives": "Equal replication of all 12 original local objectives.",
        "noise_streams": "Independent across runs, client-count settings, clients, and iterations.",
        "residual": "The paper's running average of the two squared-gradient terms, evaluated before each update.",
    }
    (HERE / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    results = {}
    start = time.perf_counter()
    for count, seed in zip(CLIENT_COUNTS, seeds):
        phases = np.tile(base_phases, (count // len(base_phases), 1))
        for func in (np.cos, np.sin):
            np.testing.assert_allclose(func(phases).mean(axis=0), func(base_phases).mean(axis=0), atol=1e-14)
        result = simulate_group(
            DESIGN, {**config, "m": count}, q, phases, seed.spawn(RUNS), BASE_LEVEL
        )["residual"][0]
        np.testing.assert_allclose(result[:, 0], 1.031569, atol=5e-7)
        results[count] = result
        print(f"M={count}: {RUNS} runs completed in {time.perf_counter()-start:.1f} seconds total.", flush=True)
    np.savez_compressed(HERE / "residuals.npz", **{f"M{count}": r for count, r in results.items()})
    summarize(results)
    plot_comparison(results)


if __name__ == "__main__":
    main()
