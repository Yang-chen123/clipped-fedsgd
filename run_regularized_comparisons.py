"""Repeat the comparative experiments on the regularized least-squares objective."""

import json
from pathlib import Path

import numpy as np

from proof_and_certificate import bound_constants, select_base
from run_experiments import plan, simulate_group, summarize
from run_regularized_least_squares import (
    BASE_LEVEL, CLIENTS, DIMENSION, MASTER_SEED, PENALTY_WEIGHT, REPETITIONS, regression_data,
    regularizer_gradient,
)


OUTPUT = Path(__file__).resolve().parent / "outputs" / "regularized_half_init"
INITIAL_VALUE = 0.5


def least_squares_state(design, targets):
    gram = design.T @ design
    global_linear = targets.mean(axis=0) @ design
    local_offsets = targets @ design - global_linear

    def state(x, heterogeneity):
        local = x @ gram + regularizer_gradient(x) - global_linear - heterogeneity * local_offsets
        average_x = x.mean(axis=-2)
        global_gradient = average_x @ gram + regularizer_gradient(average_x) - global_linear
        residual = np.sum(global_gradient**2 + local.mean(axis=-2)**2, axis=-1)
        return local, residual

    return state, local_offsets


def main():
    raw = OUTPUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    design, targets = regression_data()
    state, local_offsets = least_squares_state(design, targets)

    all_groups = plan()["groups"]
    radial_comparisons = [g for g in all_groups if g["family"] == "pareto" and g["section"] != "certified_parameters"]
    # Preserve the group order and streams of the original initialization.
    groups = radial_comparisons + [g for g in all_groups if g not in radial_comparisons]
    initial_state = np.full(DIMENSION, INITIAL_VALUE)
    x1 = np.broadcast_to(initial_state, (CLIENTS, DIMENSION))
    gradients, _ = state(x1, 1.0)
    initial_squared = initial_state ** 2
    geometry = {
        "L": float(np.linalg.norm(design, 2) ** 2 + 2 * PENALTY_WEIGHT),
        "zeta": float(np.max(np.linalg.norm(local_offsets, axis=-1))),
        "B": float(np.max(np.linalg.norm(gradients, axis=-1))),
        "flower": 0.0,
        "gap": float((0.5 * np.sum((x1 @ design.T - targets)**2, axis=-1)).mean()
                     + PENALTY_WEIGHT * np.sum(initial_squared / (1 + initial_squared))),
    }
    for group in groups:
        if group["section"] == "certified_parameters":
            constants_cfg = {"sigma": group["sigma"], "period": group["methods"][0]["period"]}
            group["certificate"] = select_base(
                lambda base: bound_constants(constants_cfg, base, group["delta"], group["p"], **geometry)
            )
    frozen = {"groups": groups, "master_seed": MASTER_SEED, "bootstrap_seed": MASTER_SEED + 1,
              "initial_client_vector": initial_state.tolist()}
    (OUTPUT / "protocol.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    cfg = {"m": CLIENTS, "dim": DIMENSION}
    # Keep the streams used in the previously run sigma=24 clipping comparison.
    streams = np.random.SeedSequence(MASTER_SEED).spawn(REPETITIONS + len(groups))
    for group, stream in zip(groups, streams[REPETITIONS:]):
        group_id = group["id"]
        seeds = streams[:REPETITIONS] if group_id == "common_pareto_sigma24" else stream.spawn(group["trials"])
        destination = raw / f"{group_id}.npz"
        cert = group.get("certificate")
        base = BASE_LEVEL if cert is None else cert["Lambda"]
        result = simulate_group(group, cfg, None, None, seeds, base, cert, state_evaluator=state,
                                initial_state=initial_state)
        np.savez_compressed(destination, **result)
        print(f"{group_id}: {np.median(result['residual'][..., -1], axis=1).round(5)}", flush=True)
    summarize(frozen, OUTPUT)


if __name__ == "__main__":
    main()
