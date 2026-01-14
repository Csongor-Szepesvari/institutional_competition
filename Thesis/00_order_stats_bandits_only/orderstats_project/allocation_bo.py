"""Discrete Bayesian optimization to allocate draws across distributions.

This module implements the GP+UCB workflow described in `cursor_prompt.txt`
for efficiently approximating the top-k objective without enumerating every
allocation. It complements `allocation_bruteforce.py` by trading optimality for
fewer objective evaluations."""

import math
import random
import time
from typing import List, Tuple, Sequence, Callable, Dict, Any

import numpy as np

from distributions import Distribution
from order_stats_approx import simulate_topk_sum
from allocation_bruteforce import generate_allocations


class SimpleGaussianProcess:
    """Minimal Gaussian Process regressor for small datasets.

    Uses an RBF kernel and assumes homoscedastic Gaussian noise.
    Intended only for low-dimensional, few-point settings.
    """

    def __init__(self, length_scale: float = 1.0, sigma_f: float = 1.0, sigma_n: float = 1e-6) -> None:
        self.length_scale = length_scale
        self.sigma_f = sigma_f
        self.sigma_n = sigma_n
        self.X = None  # shape (n_samples, d)
        self.y = None  # shape (n_samples,)
        self.L = None  # Cholesky of K

    def kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        # Squared exponential / RBF kernel
        # k(x,x') = sigma_f^2 * exp(-0.5 * ||(x-x')/l||^2)
        X1 = np.atleast_2d(X1)
        X2 = np.atleast_2d(X2)
        dists = np.sum(((X1[:, None, :] - X2[None, :, :]) / self.length_scale) ** 2, axis=2)
        return (self.sigma_f ** 2) * np.exp(-0.5 * dists)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float)
        K = self.kernel(self.X, self.X)
        K += (self.sigma_n ** 2) * np.eye(len(self.X))
        # Cholesky decomposition
        self.L = np.linalg.cholesky(K)

    def predict(self, X_star: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_star = np.asarray(X_star, dtype=float)
        if self.X is None or self.L is None:
            raise RuntimeError("GP must be fit before predicting.")
        # Compute kernel between training and test
        K_trans = self.kernel(self.X, X_star)  # shape (n_train, n_test)
        # Solve for alpha: (L L^T) alpha = y
        alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.y))
        # Predictive mean
        mu = K_trans.T @ alpha
        # Predictive variance
        v = np.linalg.solve(self.L, K_trans)
        K_star = self.kernel(X_star, X_star)
        var = np.diag(K_star) - np.sum(v * v, axis=0)
        var = np.maximum(var, 1e-12)
        return mu, var


def bayesian_optimize_allocation(
    distributions: Sequence[Distribution],
    qs: Sequence[int],
    n: int,
    k: int,
    num_trials_per_eval: int = 2000,
    random_seed: int = 0,
    n_init: int = 5,
    n_iter: int = 20,
    beta: float = 2.0,
) -> Dict[str, Any]:
    """Discrete Bayesian optimization over allocations using a simple GP + UCB.

    Parameters
    ----------
    distributions : list of Distribution
    qs : capacities for each distribution
    n : total number of draws
    k : top-k
    num_trials_per_eval : MC trials per objective evaluation
    random_seed : RNG seed
    n_init : number of random initial allocations
    n_iter : number of BO iterations
    beta : exploration parameter in UCB

    Returns
    -------
    dict with keys:
        'best_allocation', 'best_value', 'history', 'runtime_sec'
    """
    random.seed(random_seed)
    np.random.seed(random_seed)

    all_allocs = generate_allocations(qs, n)
    if len(all_allocs) <= n_init:
        # Fall back to brute-force if search space is tiny
        from allocation_bruteforce import brute_force_optimize

        return brute_force_optimize(
            distributions, qs, n, k, num_trials=num_trials_per_eval, random_seed=random_seed
        )

    # Randomly choose initial allocations
    init_allocs = random.sample(all_allocs, n_init)
    X = []
    y = []
    history = []

    start_time = time.time()

    for alloc in init_allocs:
        mean_topk, stderr = simulate_topk_sum(
            distributions, alloc, k, num_trials=num_trials_per_eval, random_seed=random_seed
        )
        X.append(list(alloc))
        y.append(mean_topk)
        history.append({"allocation": alloc, "mean": mean_topk, "stderr": stderr, "source": "init"})

    X_arr = np.array(X, dtype=float)
    y_arr = np.array(y, dtype=float)
    gp = SimpleGaussianProcess(length_scale=1.0, sigma_f=1.0, sigma_n=1e-3)
    gp.fit(X_arr, y_arr)

    tried = set(init_allocs)

    for it in range(n_iter):
        # Evaluate acquisition (UCB) on all untried allocations
        candidates = [alloc for alloc in all_allocs if alloc not in tried]
        if not candidates:
            break
        cand_arr = np.array(candidates, dtype=float)
        mu, var = gp.predict(cand_arr)
        std = np.sqrt(var)
        ucb = mu + beta * std
        best_idx = int(np.argmax(ucb))
        next_alloc = candidates[best_idx]

        mean_topk, stderr = simulate_topk_sum(
            distributions, next_alloc, k, num_trials=num_trials_per_eval, random_seed=random_seed
        )
        history.append(
            {
                "allocation": next_alloc,
                "mean": mean_topk,
                "stderr": stderr,
                "source": f"bo_iter_{it}",
            }
        )

        # Update GP
        tried.add(next_alloc)
        X_arr = np.vstack([X_arr, np.array(next_alloc, dtype=float)])
        y_arr = np.concatenate([y_arr, np.array([mean_topk])])
        gp.fit(X_arr, y_arr)

    # Determine best seen
    best_record = max(history, key=lambda rec: rec["mean"])
    runtime = time.time() - start_time
    return {
        "best_allocation": best_record["allocation"],
        "best_value": best_record["mean"],
        "history": history,
        "runtime_sec": runtime,
        "num_evals": len(history),
    }


def example_bayes_opt_two_normals() -> None:
    """Small demo: same setup as brute force, but with Bayesian optimization."""
    from distributions import make_distribution

    d1 = make_distribution("normal", {"mu": 0.0, "sigma": 2.0})
    d2 = make_distribution("normal", {"mu": 1.0, "sigma": 1.0})

    qs = [5, 5]
    n = 5
    k = 2

    res = bayesian_optimize_allocation(
        [d1, d2],
        qs,
        n,
        k,
        num_trials_per_eval=5000,
        random_seed=0,
        n_init=3,
        n_iter=10,
        beta=2.0,
    )
    print("Bayesian optimization example:")
    print("Best allocation:", res["best_allocation"])
    print("Best value (E[top-k]):", res["best_value"])
    print("Runtime (sec):", res["runtime_sec"])
    print("Evaluations:", res["num_evals"])
