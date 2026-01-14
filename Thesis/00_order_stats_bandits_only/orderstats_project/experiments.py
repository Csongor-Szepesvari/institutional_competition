"""Experiment orchestration and plotting for allocation/order-stat studies.

Implements the workflow sketched in `cursor_prompt.txt` and the thesis plan.
Includes:
- Two-normal baseline comparison
- Bandit strategy comparison
- Efficiency frontier (Time vs Regret)
- Scalability (Time vs Num Arms)
- Sensitivity analysis
- NN Surrogate evaluation
"""

import argparse
import time
import json
import os
from typing import List, Dict, Any

try:
    import numpy as np
    import matplotlib.pyplot as plt
except ImportError:
    print("Warning: numpy or matplotlib not found.")
    np = None
    plt = None

from distributions import make_distribution
from allocation_bruteforce import brute_force_optimize
from allocation_bo import bayesian_optimize_allocation
from allocation_bandit import run_bandit_comparison

# Try importing NN surrogate
try:
    import torch
    import nn_surrogate
except ImportError:
    torch = None
    nn_surrogate = None


def experiment_two_normal_compare(q: int = 5, n: int = 5, k: int = 2) -> Dict[str, Any]:
    """Compare brute-force vs Bayesian optimization on the 2-normal example."""
    print("\n--- Experiment: Two Normal Baseline ---")
    d1 = make_distribution("normal", {"mu": 0.0, "sigma": 2.0})
    d2 = make_distribution("normal", {"mu": 1.0, "sigma": 1.0})
    distributions = [d1, d2]
    qs = [q, q]

    print("Running brute-force optimization...")
    brute = brute_force_optimize(distributions, qs, n, k, num_trials=8000, random_seed=0)
    print("Brute force best allocation:", brute["best_allocation"], "value:", brute["best_value"])

    print("Running Bayesian optimization...")
    bo = bayesian_optimize_allocation(
        distributions, qs, n, k,
        num_trials_per_eval=8000, random_seed=0,
        n_init=3, n_iter=10, beta=2.0,
    )
    print("Bayesian best allocation:", bo["best_allocation"], "value:", bo["best_value"])

    # Plot
    if plt:
        xs = []
        ys = []
        for alloc, mean_val, stderr in brute["results"]:
            xs.append(alloc[0])
            ys.append(mean_val)
        xs = np.array(xs)
        ys = np.array(ys)
        order = np.argsort(xs)
        xs = xs[order]
        ys = ys[order]

        plt.figure()
        plt.plot(xs, ys, marker="o", label="Brute Force Surface")
        plt.axhline(y=bo["best_value"], color='r', linestyle='--', label="BO Found Max")
        plt.xlabel("Allocation x1 (to N(0,2))")
        plt.ylabel("Estimated E[top-k]")
        plt.title("Brute-force E[top-k] vs allocation (2 normals)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("two_normals_bruteforce_curve.png")
        plt.close()
        print("Saved plot: two_normals_bruteforce_curve.png")

    return {"brute": brute, "bo": bo}


def experiment_bandit_strategies() -> Dict[str, Any]:
    """Run the heavy-tail vs moderate bandit comparison."""
    print("\n--- Experiment: Bandit Strategies ---")
    summary = run_bandit_comparison(n=10, trials=30000, random_seed=0)
    names = list(summary.keys())
    means = [summary[name]["mean_max"] for name in names]

    if plt:
        plt.figure(figsize=(10, 6))
        idx = np.arange(len(names))
        plt.bar(idx, means, alpha=0.7, color='orange')
        plt.xticks(idx, names, rotation=45)
        plt.ylabel("Average max over n draws")
        plt.title("Bandit strategies vs top-1 objective")
        plt.tight_layout()
        plt.savefig("bandit_strategies_comparison.png")
        plt.close()
        print("Saved plot: bandit_strategies_comparison.png")

    return summary


def experiment_variance_sensitivity() -> None:
    """Vary heavy-tail arm variance and track optimal allocation."""
    print("\n--- Experiment: Variance Sensitivity ---")
    sigmas = [1.0, 2.0, 5.0, 10.0, 20.0]
    n = 10
    k = 1
    
    d2 = make_distribution("normal", {"mu": 1.0, "sigma": 1.0})
    
    allocs_x1 = []
    vals = []
    
    for sigma in sigmas:
        d1 = make_distribution("normal", {"mu": 0.0, "sigma": sigma})
        dists = [d1, d2]
        qs = [n, n]
        
        res = brute_force_optimize(dists, qs, n, k, num_trials=5000, random_seed=123)
        best_x1 = res["best_allocation"][0]
        
        allocs_x1.append(best_x1)
        vals.append(res["best_value"])
        print(f"Sigma={sigma}, Optimal x1={best_x1}, Val={res['best_value']:.3f}")
        
    if plt:
        fig, ax1 = plt.subplots()
        
        color = 'tab:red'
        ax1.set_xlabel('Sigma (Heavy Tail)')
        ax1.set_ylabel('Optimal Allocation to Heavy Tail', color=color)
        ax1.plot(sigmas, allocs_x1, marker='o', color=color)
        ax1.tick_params(axis='y', labelcolor=color)
        
        ax2 = ax1.twinx()
        color = 'tab:blue'
        ax2.set_ylabel('E[Max] Value', color=color)
        ax2.plot(sigmas, vals, marker='s', linestyle='--', color=color)
        ax2.tick_params(axis='y', labelcolor=color)
        
        plt.title("Sensitivity of Optimal Allocation to Variance")
        plt.tight_layout()
        plt.savefig("variance_sensitivity.png")
        plt.close()
        print("Saved plot: variance_sensitivity.png")


def experiment_efficiency_frontier() -> None:
    """Compare NN, BO, and Brute Force on Time vs Regret."""
    if torch is None or nn_surrogate is None:
        print("Skipping Efficiency Frontier (PyTorch missing).")
        return
        
    print("\n--- Experiment: Efficiency Frontier ---")
    
    # 1. Train NN Surrogate (Small but functional)
    print("Training NN surrogate for comparison...")
    model = nn_surrogate.DeepSetsAllocator(input_dim=2, hidden_dim=32)
    # Train on variable arms 2-5
    X_train, Y_train, M_train = nn_surrogate.generate_training_data(
        num_samples=50, n_total=10, k=1, min_arms=2, max_arms=4, mc_trials=500
    )
    nn_surrogate.train_surrogate(model, X_train, Y_train, M_train, epochs=30, batch_size=8, lr=0.005)
    model.eval()
    
    # 2. Evaluation Set
    num_test = 10
    n_total = 10
    k = 1
    num_arms = 3
    
    # Generate test cases manually to control solving
    test_cases = []
    for i in range(num_test):
        dists = []
        params = []
        for _ in range(num_arms):
            mu = np.random.uniform(-1, 2)
            sigma = np.random.uniform(0.5, 3)
            dists.append(make_distribution("normal", {"mu": mu, "sigma": sigma}))
            params.append([mu, sigma])
        test_cases.append((dists, params))
        
    methods = ["Brute Force", "BO (20 iter)", "NN Surrogate"]
    results = {m: {"time": 0.0, "regret": 0.0} for m in methods}
    
    print("Evaluating methods...")
    qs = [n_total] * num_arms
    
    for i, (dists, params) in enumerate(test_cases):
        # --- Ground Truth (Brute Force High Precision) ---
        # We assume Brute Force with high trials is 0 regret
        t0 = time.time()
        gt_res = brute_force_optimize(dists, qs, n_total, k, num_trials=2000, random_seed=i)
        bf_time = time.time() - t0
        gt_val = gt_res["best_value"]
        
        results["Brute Force"]["time"] += bf_time
        results["Brute Force"]["regret"] += 0.0 # By definition
        
        # --- BO ---
        t0 = time.time()
        bo_res = bayesian_optimize_allocation(
            dists, qs, n_total, k, num_trials_per_eval=1000, n_iter=20, random_seed=i
        )
        bo_time = time.time() - t0
        results["BO (20 iter)"]["time"] += bo_time
        results["BO (20 iter)"]["regret"] += max(0.0, gt_val - bo_res["best_value"])
        
        # --- NN ---
        t0 = time.time()
        # Prepare input
        inp = torch.tensor([params], dtype=torch.float32)
        mask = torch.ones((1, num_arms), dtype=torch.float32)
        with torch.no_grad():
            logits = model(inp, mask)
            probs = torch.softmax(logits, dim=1).numpy()[0]
        
        # Convert to allocation
        raw = probs * n_total
        alloc = np.round(raw).astype(int)
        diff = n_total - np.sum(alloc)
        alloc[np.argmax(alloc)] += diff # patch
        if np.any(alloc < 0): alloc = np.zeros(num_arms, int); alloc[0] = n_total
        
        # Evaluate
        from order_stats_approx import simulate_topk_sum
        nn_val, _ = simulate_topk_sum(dists, tuple(alloc), k, num_trials=2000)
        nn_time = time.time() - t0
        
        results["NN Surrogate"]["time"] += nn_time
        results["NN Surrogate"]["regret"] += max(0.0, gt_val - nn_val)
        
        print(f"  Case {i+1}: GT={gt_val:.2f}, BO={bo_res['best_value']:.2f}, NN={nn_val:.2f}")

    # Average
    for m in methods:
        results[m]["time"] /= num_test
        results[m]["regret"] /= num_test
        
    # Plot
    if plt:
        plt.figure()
        colors = {'Brute Force': 'black', 'BO (20 iter)': 'blue', 'NN Surrogate': 'red'}
        for m in methods:
            plt.scatter(results[m]["time"], results[m]["regret"], 
                        label=m, color=colors[m], s=100)
            
        plt.xscale('log')
        plt.xlabel("Avg Wall-clock Time (s) [Log Scale]")
        plt.ylabel("Avg Regret")
        plt.title("Efficiency Frontier: Accuracy vs Speed")
        plt.legend()
        plt.grid(True, which="both", ls="-")
        plt.tight_layout()
        plt.savefig("efficiency_frontier.png")
        plt.close()
        print("Saved plot: efficiency_frontier.png")


def experiment_scalability() -> None:
    """Measure inference time scaling with number of arms."""
    if torch is None or nn_surrogate is None:
        print("Skipping Scalability (PyTorch missing).")
        return
        
    print("\n--- Experiment: Scalability ---")
    model = nn_surrogate.DeepSetsAllocator(input_dim=2, hidden_dim=32)
    model.eval()
    
    arm_counts = [5, 10, 20, 50, 100, 200]
    times = []
    
    # Warmup
    _ = model(torch.randn(1, 5, 2))
    
    for m in arm_counts:
        inp = torch.randn(1, m, 2)
        
        t_start = time.time()
        # Run 100 times to get stable average
        for _ in range(100):
            with torch.no_grad():
                _ = model(inp)
        t_avg = (time.time() - t_start) / 100.0
        times.append(t_avg * 1000) # ms
        print(f"Arms={m}, Time={t_avg*1000:.3f} ms")
        
    if plt:
        plt.figure()
        plt.plot(arm_counts, times, marker='o', color='purple')
        plt.xlabel("Number of Arms (m)")
        plt.ylabel("Inference Time (ms)")
        plt.title("NN Surrogate Scalability (Deep Sets)")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("scalability.png")
        plt.close()
        print("Saved plot: scalability.png")


def run_all_experiments() -> None:
    """Run all experiments."""
    start = time.time()
    
    experiment_two_normal_compare()
    experiment_bandit_strategies()
    experiment_variance_sensitivity()
    experiment_efficiency_frontier()
    experiment_scalability()
    
    elapsed = time.time() - start
    print(f"\nAll experiments completed in {elapsed:.2f} seconds.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run order-statistics experiments.")
    parser.add_argument(
        "--experiment",
        type=str,
        default="all",
        choices=["all", "two_normals", "bandit", "variance", "efficiency", "scalability"],
        help="Which experiment to run."
    )
    args = parser.parse_args()

    if args.experiment == "all":
        run_all_experiments()
    elif args.experiment == "two_normals":
        experiment_two_normal_compare()
    elif args.experiment == "bandit":
        experiment_bandit_strategies()
    elif args.experiment == "variance":
        experiment_variance_sensitivity()
    elif args.experiment == "efficiency":
        experiment_efficiency_frontier()
    elif args.experiment == "scalability":
        experiment_scalability()


if __name__ == "__main__":
    main()
