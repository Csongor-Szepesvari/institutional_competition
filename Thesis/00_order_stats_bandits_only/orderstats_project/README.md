# Order-Statistics Allocation Playground

This repository implements the workflow outlined in `cursor_prompt.txt`: study how to allocate draws across normal/lognormal arms to maximize the expected sum of the top-\(k\) samples, and compare brute-force, Bayesian-optimization, bandit-style strategies, and a Deep Sets neural surrogate.

## Project layout

- `distributions.py` – Shared normal/lognormal helpers (sampling, CDFs, factory utilities).
- `order_stats_exact.py` – Closed-form order-statistic formulas and a DP-based heterogeneous \(k\)-th CDF. Includes sanity checks (run as script).
- `order_stats_approx.py` – CLT heuristics plus the Monte Carlo `simulate_topk_sum` estimator. Includes sanity checks (run as script).
- `allocation_bruteforce.py` – Exhaustive enumeration of allocations; serves as the ground-truth baseline.
- `allocation_bo.py` – Simple GP + UCB loop searching the discrete allocation space.
- `allocation_bandit.py` – Sequential heuristics (Greedy, Epsilon-Greedy, Threshold, Optimal Mixture) for heavy-tail vs moderate-arm scenarios.
- `nn_surrogate.py` – PyTorch-based Deep Sets architecture for predicting optimal allocations from distribution parameters.
- `experiments.py` – Command-line entrypoint for all experiments.
- `Makefile` – Automation for installation, testing, and running experiments.

## Running experiments

1. Create/activate the expected Conda environment (e.g. `conda activate mathematical_confidence`).
2. Install dependencies: `pip install numpy matplotlib torch` (or use `make install`).
3. Run specific experiments via `experiments.py`:
   - `python experiments.py --experiment two_normals`: Brute-force vs BO on standard benchmark.
   - `python experiments.py --experiment bandit`: Compare bandit strategies (Greedy, Epsilon-Greedy, etc.).
   - `python experiments.py --experiment sweep`: Scale sweep over \(n, k\), number of arms, comparing BF vs BO performance.
   - `python experiments.py --experiment variance`: Analyze sensitivity of optimal allocation to heavy-tail variance.
   - `python experiments.py --experiment nn`: Train and evaluate the Neural Network surrogate.
   - `python experiments.py --experiment all`: Run all of the above.

Alternatively, use `make`:
- `make test`: Run sanity checks in `order_stats_exact.py` and `order_stats_approx.py`.
- `make run_experiments`: Run all experiments.

## Outputs
- `two_normals_bruteforce_curve.png`: Visualization of the objective landscape.
- `bandit_strategies_comparison.png`: Bar chart of bandit performance.
- `variance_sensitivity.png`: Plot of optimal allocation shifting as variance increases.
- `sweep_results.json`: Log of runtime/value comparisons for the scaling sweep.
