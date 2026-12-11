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
