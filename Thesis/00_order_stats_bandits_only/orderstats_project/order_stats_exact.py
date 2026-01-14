"""Exact order-statistic utilities for the normal/lognormal families.

These functions provide the analytical baselines (i.i.d. formulas plus
heterogeneous dynamic programming) required by the project plan in
`cursor_prompt.txt`."""

import math
from typing import Callable, List

import numpy as np

from distributions import Distribution

# --------------------------------------
# Exact order statistic calculations
# --------------------------------------

def iid_order_stat_cdf(x: float, n: int, k: int, F: Callable[[float], float]) -> float:
    """CDF of k-th order statistic for i.i.d. sample of size n with CDF F.

    P(X_(k) <= x) = sum_{j=k}^n C(n,j) F(x)^j (1-F(x))^{n-j}.

    Parameters
    ----------
    x : float
    n : int
    k : int
    F : callable returning CDF at x
    """
    if not (1 <= k <= n):
        raise ValueError("k must be in 1..n")
    Fx = F(x)
    p = 0.0
    for j in range(k, n + 1):
        p += math.comb(n, j) * (Fx ** j) * ((1.0 - Fx) ** (n - j))
    return p


def iid_order_stat_pdf(x: float, n: int, k: int, F: Callable[[float], float], f: Callable[[float], float]) -> float:
    """PDF of k-th order statistic for i.i.d. sample of size n with CDF F and PDF f.

    f_{X_(k)}(x) = n! /[(k-1)!(n-k)!] * F(x)^{k-1} * (1-F(x))^{n-k} * f(x).
    """
    if not (1 <= k <= n):
        raise ValueError("k must be in 1..n")
    Fx = F(x)
    coeff = math.factorial(n) / (math.factorial(k - 1) * math.factorial(n - k))
    return coeff * (Fx ** (k - 1)) * ((1.0 - Fx) ** (n - k)) * f(x)


def heterogeneous_kth_cdf_dp(x: float, cdfs: List[Callable[[float], float]], k: int) -> float:
    """Exact CDF of k-th order statistic for independent non-identical variables via DP.

    We compute distribution of Y = # {i: X_i <= x}. Then P(X_(k) <= x) = P(Y >= k).

    This is O(n^2) in the number of variables, where n = len(cdfs).
    """
    n = len(cdfs)
    if not (1 <= k <= n):
        raise ValueError("k must be in 1..n")
    # DP[j] = P(exactly j variables <= x) after processing some prefix.
    P = [0.0] * (n + 1)
    P[0] = 1.0
    for F in cdfs:
        p = F(x)
        # update backwards
        for j in range(n, 0, -1):
            P[j] = P[j] * (1.0 - p) + P[j - 1] * p
        P[0] *= (1.0 - p)
    return sum(P[k:])


def heterogeneous_kth_cdf(x: float, distributions: List[Distribution], k: int) -> float:
    """Wrapper using Distribution.cdf for heterogeneous_kth_cdf_dp."""
    cdfs = [d.cdf for d in distributions]
    return heterogeneous_kth_cdf_dp(x, cdfs, k)


def heterogeneous_max_cdf(x: float, distributions: List[Distribution]) -> float:
    """CDF of maximum of independent non-identical variables.

    P(max <= x) = prod_i F_i(x).
    """
    p = 1.0
    for d in distributions:
        p *= d.cdf(x)
    return p


def heterogeneous_min_cdf(x: float, distributions: List[Distribution]) -> float:
    """CDF of minimum of independent non-identical variables.

    P(min <= x) = 1 - prod_i (1 - F_i(x)).
    """
    p = 1.0
    for d in distributions:
        p *= (1.0 - d.cdf(x))
    return 1.0 - p


if __name__ == "__main__":
    # Sanity Check
    print("--- Running Sanity Checks for order_stats_exact.py ---")
    from distributions import make_distribution

    # 1. i.i.d. case
    d = make_distribution("normal", {"mu": 0.0, "sigma": 1.0})
    n = 5
    k = 3
    x_eval = 0.5
    exact_p = iid_order_stat_cdf(x_eval, n, k, d.cdf)

    # MC check
    num_trials = 50000
    count = 0
    for _ in range(num_trials):
        sample = d.sample(n)
        sample.sort()
        # k-th largest? "order statistic k" usually means k-th smallest in stats literature,
        # but prompt implies "top-k". The file implements "iid_order_stat_cdf" using standard stats def:
        # X_(1) <= X_(2) <= ... <= X_(n).
        # X_(k) is k-th smallest.
        # Wait, formula is sum_{j=k}^n C(n,j) F(x)^j (1-F)^... => P(at least k are <= x)
        # which corresponds to P(X_(k) <= x) where X_(k) is k-th smallest (standard).
        # The "top-k" usually refers to sum of largest k.
        # Let's stick to standard definition for this function test.
        val_k = sample[k-1] # k-th smallest
        if val_k <= x_eval:
            count += 1
    mc_p = count / num_trials
    print(f"i.i.d. Normal(0,1), n={n}, k={k} (smallest), x={x_eval}")
    print(f"  Exact CDF: {exact_p:.5f}")
    print(f"  MC Est:    {mc_p:.5f}")
    assert abs(exact_p - mc_p) < 0.01, "i.i.d. check failed!"

    # 2. Heterogeneous case
    d1 = make_distribution("normal", {"mu": 0.0, "sigma": 1.0})
    d2 = make_distribution("normal", {"mu": 2.0, "sigma": 1.0})
    dists = [d1, d2]
    # Max CDF (k=2 for n=2, if k is k-th smallest, then k=n is max)
    # P(max <= x) = P(X_1 <= x) * P(X_2 <= x)
    # heterogeneous_kth_cdf_dp with k=2 should match heterogeneous_max_cdf
    x_eval = 1.5
    dp_max = heterogeneous_kth_cdf(x_eval, dists, k=2)
    direct_max = heterogeneous_max_cdf(x_eval, dists)
    print(f"Heterogeneous n=2, k=2 (max), x={x_eval}")
    print(f"  DP Result:     {dp_max:.5f}")
    print(f"  Product Form:  {direct_max:.5f}")
    assert abs(dp_max - direct_max) < 1e-9, "Heterogeneous max check failed!"

    print("--- Sanity Checks Passed ---")
