# Clipped FedSGD

Python code for the experiments in *High-Probability Convergence of Clipped Federated Stochastic Gradient Descent for Nonconvex Optimization under Heavy-Tailed Noise*.

Section 5 evaluates a trigonometric objective and a regularized least-squares objective under radial Pareto, Student-t, and centered asymmetric Pareto noise. The simulation scripts specify the experimental settings and random seeds.

## Reproduce the experiments

Use Python 3.11. Run the following commands from the repository root:

    python -m pip install -r requirements.txt
    python numerical_revision_asymmetric/run_experiments.py
    python numerical_revision_asymmetric/run_regularized_comparisons.py
    python numerical_revision_asymmetric/render_experiment_subsections.py --output-dir figures

The two simulation scripts generate their results under numerical_revision_asymmetric/outputs/. The plotting script reads those results and writes Figures 1–6 in PDF and PNG formats under figures/.

| Figures | Experiment | Filename prefix |
| --- | --- | --- |
| 1–3 | Trigonometric objective | trigonometric_ |
| 4–6 | Regularized least-squares objective | least_squares_half_init_ |

Within each experiment, the files ending in moment_orders, baselines, and communication_and_sensitivity follow the order in the paper. The shared implementation is in reimplementation/experiment.py and student_t_noise.py.

## Client-count and dimension sensitivity (Figure 7)

Section 5.3 uses the trigonometric objective with Student-t noise. The client-count experiment compares 12, 24, and 48 clients at a fixed dimension of 10 under two budgets: 500 communication rounds and 60,000 stochastic gradient queries. The dimension experiment compares dimensions 10, 20, and 40 with 12 clients and divides the residuals by their initial values. Each setting uses 100 runs.

After installing the dependencies above, run the following commands from the repository root:

    python numerical_revision_asymmetric/run_client_count.py
    python numerical_revision_asymmetric/run_dimension.py --output-dir figures

The second script reuses the 12-client, 10-dimensional runs from the first. The scripts write the summary tables (`summary.csv` and `dimension_summary.csv`), residual trajectories (`residuals.npz` and `dimension_residuals.npz`), and settings and seeds under `numerical_revision_asymmetric/outputs/scale_comparison/`. Figure 7 is written to `figures/client_count_and_dimension.pdf` and `figures/client_count_and_dimension.png`.
