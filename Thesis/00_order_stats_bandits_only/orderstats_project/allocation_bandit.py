"""Bandit-style heuristics for the heavy-tail vs moderate-arm toy scenario.

This module supports the cursor_prompt goal of contrasting sequential decision
rules with order-statistic objectives. It includes baseline strategies and
benchmarking helpers to highlight how mean-regret tuning can underperform when
the true target is maximizing the expected maximum reward (top-k with k=1).
"""

import random
from typing import Callable, List, Dict, Any

try:
    import numpy as np  # type: ignore[import]
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError("allocation_bandit.py requires numpy; please install it.") from exc

from distributions import Distribution


def heavy_tail_vs_moderate_example_draw_A() -> float:
    """Sample from the heavy-tail arm: 100 with probability 0.1, else 0."""
    return 100.0 if random.random() < 0.1 else 0.0


def heavy_tail_vs_moderate_example_draw_B() -> float:
    """Sample from the moderate arm: uniform on [5, 15]."""
    return random.uniform(5.0, 15.0)


def strategy_all_B(n: int) -> float:
    """Pull only the moderate arm for n draws and report the maximum reward."""
    draws = [heavy_tail_vs_moderate_example_draw_B() for _ in range(n)]
    return max(draws) if draws else 0.0


def strategy_half_half(n: int) -> float:
    """Split the budget evenly between arms (⌊n/2⌋ draws for each arm)."""
    draws = []
    for _ in range(n // 2):
        draws.append(heavy_tail_vs_moderate_example_draw_A())
    for _ in range(n - n // 2):
        draws.append(heavy_tail_vs_moderate_example_draw_B())
    return max(draws) if draws else 0.0


def strategy_greedy_mean(n: int) -> float:
    """Greedy bandit that always pulls the arm with the highest empirical mean."""
    draws = []
    # initial one sample from each
    rA = heavy_tail_vs_moderate_example_draw_A()
    rB = heavy_tail_vs_moderate_example_draw_B()
    sumA, cntA = rA, 1
    sumB, cntB = rB, 1
    draws.extend([rA, rB])

    for _ in range(n - 2):
        meanA = sumA / cntA
        meanB = sumB / cntB
        if meanA >= meanB:
            r = heavy_tail_vs_moderate_example_draw_A()
            sumA += r
            cntA += 1
        else:
            r = heavy_tail_vs_moderate_example_draw_B()
            sumB += r
            cntB += 1
        draws.append(r)
    return max(draws) if draws else 0.0


def strategy_epsilon_greedy(n: int, epsilon: float = 0.1) -> float:
    """Epsilon-greedy strategy: explore w.p. epsilon, else exploit max mean."""
    draws = []
    # Initialize
    rA = heavy_tail_vs_moderate_example_draw_A()
    rB = heavy_tail_vs_moderate_example_draw_B()
    sumA, cntA = rA, 1
    sumB, cntB = rB, 1
    draws.extend([rA, rB])

    for _ in range(n - 2):
        if random.random() < epsilon:
            # Explore
            if random.random() < 0.5:
                arm = 'A'
            else:
                arm = 'B'
        else:
            # Exploit
            meanA = sumA / cntA
            meanB = sumB / cntB
            arm = 'A' if meanA >= meanB else 'B'
        
        if arm == 'A':
            r = heavy_tail_vs_moderate_example_draw_A()
            sumA += r
            cntA += 1
        else:
            r = heavy_tail_vs_moderate_example_draw_B()
            sumB += r
            cntB += 1
        draws.append(r)
    return max(draws) if draws else 0.0


def strategy_threshold(n: int, threshold: float = 20.0) -> float:
    """Greedy strategy that maximizes P(X >= threshold)."""
    draws = []
    # Initialize
    rA = heavy_tail_vs_moderate_example_draw_A()
    rB = heavy_tail_vs_moderate_example_draw_B()
    
    # Track successes (draw >= threshold)
    succA = 1 if rA >= threshold else 0
    succB = 1 if rB >= threshold else 0
    cntA, cntB = 1, 1
    draws.extend([rA, rB])

    for _ in range(n - 2):
        probA = succA / cntA
        probB = succB / cntB
        
        if probA >= probB:
            # If tied (e.g. both 0), this defaults to A which is good for heavy tails
            # but we might want to random tie break. 
            # Let's stick to simple >= prefer A.
            r = heavy_tail_vs_moderate_example_draw_A()
            if r >= threshold:
                succA += 1
            cntA += 1
        else:
            r = heavy_tail_vs_moderate_example_draw_B()
            if r >= threshold:
                succB += 1
            cntB += 1
        draws.append(r)
    return max(draws) if draws else 0.0


def strategy_optimal_mixture(n: int) -> float:
    """Oracle-like strategy that allocates 90% of draws to arm A."""
    nA = int(round(0.9 * n))
    nA = min(max(nA, 0), n)
    nB = n - nA
    draws = []
    for _ in range(nA):
        draws.append(heavy_tail_vs_moderate_example_draw_A())
    for _ in range(nB):
        draws.append(heavy_tail_vs_moderate_example_draw_B())
    return max(draws) if draws else 0.0


def run_bandit_comparison(n: int = 10, trials: int = 50000, random_seed: int = 0) -> Dict[str, Any]:
    """Estimate the mean top-1 reward for each heuristic via Monte Carlo."""
    random.seed(random_seed)
    results = {
        "allB": [],
        "greedy": [],
        "eps_greedy": [],
        "threshold": [],
        "half": [],
        "optimum": []
    }
    for _ in range(trials):
        results["allB"].append(strategy_all_B(n))
        results["greedy"].append(strategy_greedy_mean(n))
        results["eps_greedy"].append(strategy_epsilon_greedy(n, epsilon=0.1))
        results["threshold"].append(strategy_threshold(n, threshold=50.0))
        results["half"].append(strategy_half_half(n))
        results["optimum"].append(strategy_optimal_mixture(n))

    summary = {}
    for name, vals in results.items():
        arr = np.array(vals, dtype=float)
        summary[name] = {
            "mean_max": float(arr.mean()),
            "std": float(arr.std(ddof=1)),
        }
    return summary


def example_bandit() -> None:
    """Convenience CLI helper to print the default comparison summary."""
    summary = run_bandit_comparison(n=10, trials=20000, random_seed=0)
    print("Bandit-style strategy comparison (top-1 objective):")
    for name, stats in summary.items():
        print(f"{name:12s}: mean max ≈ {stats['mean_max']:.3f}, std ≈ {stats['std']:.3f}")
