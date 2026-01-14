"""Exhaustive allocation search for maximizing expected top-k statistics.

This module provides the brute-force baseline referenced in `cursor_prompt.txt`.
It enumerates all feasible draw allocations, evaluates their Monte Carlo
top-k objective, and reports the best policy—serving as ground truth for
subsequent approximations (Bayesian optimization, bandit heuristics)."""

import itertools
import time
from typing import List, Tuple, Callable, Sequence, Dict, Any

from distributions import Distribution, make_distribution
from order_stats_approx import simulate_topk_sum


def generate_allocations(qs: Sequence[int], n: int) -> List[Tuple[int, ...]]:
    """Generate all allocations x with 0 <= x_i <= q_i and sum x_i = n.

    This is exponential in the number of distributions, so only feasible for small problems.
    """
    l = len(qs)
    allocations = []

    def backtrack(i: int, remaining: int, current: List[int]) -> None:
        if i == l - 1:
            # last component determined by remaining
            if 0 <= remaining <= qs[i]:
                allocations.append(tuple(current + [remaining]))
            return
        max_xi = min(qs[i], remaining)
        for xi in range(max_xi + 1):
            current.append(xi)
            backtrack(i + 1, remaining - xi, current)
            current.pop()

    backtrack(0, n, [])
    return allocations


def brute_force_optimize(
    distributions: Sequence[Distribution],
    qs: Sequence[int],
    n: int,
    k: int,
    num_trials: int = 2000,
    random_seed: int = 0,
) -> Dict[str, Any]:
    """Brute-force search over allocations to maximize expected top-k sum.

    Returns
    -------
    dict with keys:
        'best_allocation', 'best_value', 'results', 'runtime_sec'
        where results is list of (allocation, mean, stderr).
    """
    start = time.time()
    allocations = generate_allocations(qs, n)
    results = []
    best_val = float("-inf")
    best_alloc = None

    for alloc in allocations:
        mean_topk, stderr = simulate_topk_sum(
            distributions, alloc, k, num_trials=num_trials, random_seed=random_seed
        )
        results.append((alloc, mean_topk, stderr))
        if mean_topk > best_val:
            best_val = mean_topk
            best_alloc = alloc

    runtime = time.time() - start
    return {
        "best_allocation": best_alloc,
        "best_value": best_val,
        "results": results,
        "runtime_sec": runtime,
        "num_allocations": len(allocations),
    }


def example_bruteforce_two_normals() -> None:
    """Small demo: 2 normals, n=5, k=2 as in the writeup."""
    import numpy as np

    np.random.seed(0)
    d1 = make_distribution("normal", {"mu": 0.0, "sigma": 2.0})
    d2 = make_distribution("normal", {"mu": 1.0, "sigma": 1.0})
    qs = [5, 5]
    n = 5
    k = 2
    res = brute_force_optimize([d1, d2], qs, n, k, num_trials=10000, random_seed=0)
    print("Brute force example:")
    print("Best allocation:", res["best_allocation"])
    print("Best value (E[top-k]):", res["best_value"])
    print("Runtime (sec):", res["runtime_sec"])
