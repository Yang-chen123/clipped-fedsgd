"""Paired clipping comparison on the second synthetic federated objective."""

import json
from pathlib import Path

import numpy as np

from run_experiments import clip_gradient, noise_draw, schedules


CLIENTS = 12
DIMENSION = 10
PERIOD = 10
HORIZON = 5000
REPETITIONS = 100
MOMENT_ORDER = 1.4
TAIL_INDEX = 1.7
MOMENT_SCALE = 24.0
BASE_LEVEL = 2.88
PENALTY_WEIGHT = 0.12
MASTER_SEED = 20261127


def regression_data():
    ones = np.ones(DIMENSION)
    design = 0.12 * np.eye(DIMENSION) + 0.06 * np.outer(ones, ones) / DIMENSION
    client_angles = (2 * np.pi / CLIENTS) * np.arange(CLIENTS)
    targets = (0.2 + 0.3 * np.cos(client_angles))[:, None] * ones
    return design, targets


def regularizer_gradient(x):
    return 2 * PENALTY_WEIGHT * x / (1 + x**2) ** 2


def residual_trajectories(design, targets, seeds, horizon=HORIZON):
    gram = design.T @ design
    linear_terms = targets @ design
    global_linear_term = linear_terms.mean(axis=0)
    stepsizes, thresholds = schedules(MOMENT_ORDER, horizon, BASE_LEVEL)
    rngs = [np.random.default_rng(seed) for seed in seeds]
    x = np.ones((2, len(rngs), CLIENTS, DIMENSION))
    residual_sums = np.zeros(x.shape[:2])
    trajectories = np.empty((*x.shape[:2], horizon))

    for start in range(0, horizon, 100):
        count = min(100, horizon - start)
        noise = np.stack(
            [
                noise_draw(
                    rng, "pareto", MOMENT_ORDER, TAIL_INDEX, DIMENSION,
                    MOMENT_SCALE, (count, CLIENTS, 1),
                )[..., 0, :]
                for rng in rngs
            ],
            axis=1,
        )
        for offset, perturbation in enumerate(noise):
            t = start + offset
            average_x = x.mean(axis=-2)
            local_gradients = x @ gram - linear_terms + regularizer_gradient(x)
            global_gradient = average_x @ gram - global_linear_term + regularizer_gradient(average_x)
            average_local_gradient = local_gradients.mean(axis=-2)
            residual_sums += np.sum(global_gradient**2 + average_local_gradient**2, axis=-1)
            trajectories[..., t] = residual_sums / (t + 1)

            oracle = local_gradients + perturbation
            oracle[0], _ = clip_gradient(oracle[0], thresholds[t])
            x -= stepsizes[t] * oracle
            if (t + 1) % PERIOD == 0:
                x[:] = x.mean(axis=-2, keepdims=True)

    if not np.isfinite(trajectories).all() or not np.isfinite(x).all():
        raise FloatingPointError("The experiment produced a nonfinite value.")
    return trajectories


def main():
    output = Path(__file__).resolve().parent / "outputs" / "regularized_least_squares"
    output.mkdir(parents=True, exist_ok=True)
    design, targets = regression_data()
    seeds = np.random.SeedSequence(MASTER_SEED).spawn(REPETITIONS)
    setup = {
        "client_count": CLIENTS, "dimension": DIMENSION, "period": PERIOD,
        "horizon": HORIZON, "runs": REPETITIONS, "moment_order": MOMENT_ORDER,
        "tail_index": TAIL_INDEX, "moment_scale": MOMENT_SCALE,
        "base_level": BASE_LEVEL, "penalty_weight": PENALTY_WEIGHT,
        "master_seed": MASTER_SEED, "queries": CLIENTS * HORIZON,
        "communication_rounds": HORIZON // PERIOD,
    }
    (output / "setup.json").write_text(json.dumps(setup, indent=2) + "\n", encoding="utf-8")
    trajectories = residual_trajectories(design, targets, seeds)
    residuals = trajectories[..., -1]
    np.savez_compressed(output / "terminal_residuals.npz", residuals=residuals,
                        design=design, targets=targets, trajectories=trajectories)
    summary = {
        name: {"median": float(median), "q95": float(q95)}
        for name, (median, q95) in zip(
            ("clipped", "unclipped"), np.quantile(residuals, [0.5, 0.95], axis=1).T
        )
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
