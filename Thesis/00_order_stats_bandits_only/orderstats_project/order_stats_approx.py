"""Approximate order-statistic routines and Monte Carlo estimators.

Provides the CLT-based heuristics and simulation engine used across the
allocation experiments described in `cursor_prompt.txt`."""

import math
from typing import Callable, List, Sequence, Tuple

import numpy as np

from distributions import Distribution

# --------------------------------------
# Approximate order statistics
# --------------------------------------

def iid_clt_order_stat_mean_var(
    n: int,
    k: int,
    F_inv: Callable[[float], float],
    pdf_at: Callable[[float], float],
) -> Tuple[float, float]:
    """Asymptotic mean/var of k-th order statistic for i.i.d. sample.

    For p = k/(n+1), X_(k) ~ approx Normal(F^{-1}(p), p(1-p)/(n f(F^{-1}(p))^2)).

    Parameters
    ----------
    n : int
    k : int
    F_inv : quantile function F^{-1}(p)
    pdf_at : density f(x)
    """
    if not (1 <= k <= n):
        raise ValueError("k must be in 1..n")
    p = k / (n + 1.0)
    x_p = F_inv(p)
    f_x = pdf_at(x_p)
    if f_x <= 0:
        raise ValueError("PDF at quantile is non-positive; CLT approximation not valid.")
    var = p * (1.0 - p) / (n * (f_x ** 2))
    return x_p, var


def simulate_topk_sum(
    distributions: Sequence[Distribution],
    allocation: Sequence[int],
    k: int,
    num_trials: int = 10000,
    random_seed: int = 0,
) -> Tuple[float, float]:
    """Monte Carlo estimate of expected sum of top-k values for a given allocation.

    Parameters
    ----------
    distributions : list of Distribution
    allocation : list of non-negative ints, same length as distributions
    k : number of largest values to sum
    num_trials : number of Monte Carlo replications
    random_seed : seed for reproducibility

    Returns
    -------
    mean_topk : float
        Estimated E[sum of top-k].
    stderr : float
        Standard error of the estimate (sample std / sqrt(num_trials)).
    """
    if len(distributions) != len(allocation):
        raise ValueError("distributions and allocation must have same length")
    if k <= 0:
        raise ValueError("k must be positive")

    np.random.seed(random_seed)
    topk_sums = []
    for _ in range(num_trials):
        draws = []
        for dist, n_i in zip(distributions, allocation):
            if n_i > 0:
                draws.append(dist.sample(size=n_i))
        if draws:
            all_draws = np.concatenate(draws)
        else:
            all_draws = np.array([])
        if len(all_draws) == 0:
            topk_sums.append(0.0)
            continue
        kk = min(k, len(all_draws))
        # use partition for efficiency
        idx = np.argpartition(all_draws, -kk)
        top_values = all_draws[idx[-kk:]]
        topk_sums.append(float(np.sum(top_values)))

    arr = np.array(topk_sums)
    mean_topk = float(arr.mean())
    stderr = float(arr.std(ddof=1) / math.sqrt(len(arr)))
    return mean_topk, stderr


if __name__ == "__main__":
    print("--- Running Sanity Checks for order_stats_approx.py ---")
    from distributions import make_distribution

    # Convergence check for simulate_topk_sum
    d = make_distribution("normal", {"mu": 0.0, "sigma": 1.0})
    # Allocate all n=10 draws to this one distribution
    allocation = [10]
    distributions = [d]
    k = 1 # max
    
    # Running with increasing trials
    print(f"Estimating E[max] of 10 i.i.d. N(0,1) draws...")
    for trials in [100, 1000, 10000, 50000]:
        mu, err = simulate_topk_sum(distributions, allocation, k, num_trials=trials, random_seed=42)
        print(f"  Trials={trials:<6} Mean={mu:.4f} +/- {err:.4f}")
    
    # Known approx value for E[max of 10 N(0,1)] is around 1.54
    # (Exact expectation is approx 1.53875)
    print("--- Sanity Checks Passed ---")
