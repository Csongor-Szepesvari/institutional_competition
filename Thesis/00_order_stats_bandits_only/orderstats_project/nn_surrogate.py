"""Neural network surrogate for predicting optimal allocations.

Implements a Deep Sets-style equivariant architecture using PyTorch.
The model takes a set of distribution parameters {(mu_i, sigma_i)}
and predicts the optimal allocation probability distribution.
"""

import time
import random
import os
import json
from typing import List, Tuple, Dict, Any, Optional, Union

try:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
except ImportError:
    # Graceful fallback
    np = None  # type: ignore
    torch = None # type: ignore
    nn = None # type: ignore
    optim = None # type: ignore

from distributions import make_distribution
from allocation_bruteforce import brute_force_optimize

class DeepSetsAllocator(nn.Module):
    """Equivariant Deep Sets architecture for allocation prediction.
    
    f(x_i, X) = rho(phi(x_i), pool({phi(x_j)}))
    
    Inputs:
        x: (batch_size, num_arms, input_dim)
        mask: (batch_size, num_arms) [Optional] - 1.0 for valid arms, 0.0 for padding
    """
    def __init__(self, input_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.config = {"input_dim": input_dim, "hidden_dim": hidden_dim}
        
        # phi: Encodes individual distribution params
        self.phi = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # rho: Decodes combined context + individual embedding
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1) # Logit for this arm
        )
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x shape: (B, N, D)
        B, N, D = x.shape
        
        # 1. Encode each element
        x_flat = x.view(-1, D)
        h = self.phi(x_flat) # (B*N, H)
        h = h.view(B, N, -1) # (B, N, H)
        
        # 2. Global context (Mean pooling with mask support)
        if mask is not None:
            # mask shape: (B, N) -> (B, N, 1)
            mask_expanded = mask.unsqueeze(-1)
            h_masked = h * mask_expanded
            
            sum_h = torch.sum(h_masked, dim=1, keepdim=True) # (B, 1, H)
            counts = torch.sum(mask_expanded, dim=1, keepdim=True).clamp(min=1.0)
            global_context = sum_h / counts # (B, 1, H)
        else:
            global_context = torch.mean(h, dim=1, keepdim=True) # (B, 1, H)
            
        global_context = global_context.repeat(1, N, 1) # (B, N, H)
        
        # 3. Decode
        combined = torch.cat([h, global_context], dim=2) # (B, N, 2H)
        combined_flat = combined.view(-1, combined.shape[-1])
        logits_flat = self.rho(combined_flat) # (B*N, 1)
        logits = logits_flat.view(B, N)       # (B, N)
        
        if mask is not None:
            # Mask out padding in logits (set to large negative value)
            logits = logits.masked_fill(mask == 0, -1e9)
            
        return logits

def generate_training_data(
    num_samples: int = 100,
    n_total: int = 5,
    k: int = 1,
    min_arms: int = 2,
    max_arms: int = 5,
    mc_trials: int = 1000,
    random_seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic training data with variable number of arms.
    
    Returns:
        inputs: (num_samples, max_arms, 2) - Padded
        targets: (num_samples, max_arms) - Padded probabilities
        masks: (num_samples, max_arms) - 1.0 for valid, 0.0 for padded
    """
    if torch is None:
        raise ImportError("PyTorch not found.")
        
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    inputs = np.zeros((num_samples, max_arms, 2), dtype=np.float32)
    targets = np.zeros((num_samples, max_arms), dtype=np.float32)
    masks = np.zeros((num_samples, max_arms), dtype=np.float32)
    
    print(f"Generating {num_samples} samples (arms={min_arms}-{max_arms})...")
    
    for i in range(num_samples):
        num_arms = random.randint(min_arms, max_arms)
        
        # Random distributions
        dists = []
        params = []
        for _ in range(num_arms):
            mu = np.random.uniform(-1.0, 2.0)
            sigma = np.random.uniform(0.5, 3.0)
            dists.append(make_distribution("normal", {"mu": mu, "sigma": sigma}))
            params.append([mu, sigma])
            
        # Solve
        qs = [n_total] * num_arms
        res = brute_force_optimize(
            dists, qs, n_total, k, num_trials=mc_trials, random_seed=i
        )
        
        best_alloc = res["best_allocation"]
        target_prob = np.array(best_alloc, dtype=float) / n_total
        
        # Fill arrays
        inputs[i, :num_arms, :] = np.array(params)
        targets[i, :num_arms] = target_prob
        masks[i, :num_arms] = 1.0
        
        if (i+1) % 50 == 0:
            print(f"  Generated {i+1}/{num_samples}")
            
    return inputs, targets, masks

def train_surrogate(
    model: nn.Module,
    inputs: np.ndarray,
    targets: np.ndarray,
    masks: Optional[np.ndarray] = None,
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 1e-3
) -> List[float]:
    """Train the model using KL Divergence loss."""
    if torch is None:
        raise ImportError("PyTorch not found.")
        
    # Convert to tensors
    x_train = torch.tensor(inputs)
    y_train = torch.tensor(targets)
    if masks is not None:
        m_train = torch.tensor(masks)
        dataset = TensorDataset(x_train, y_train, m_train)
    else:
        dataset = TensorDataset(x_train, y_train)
        
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.KLDivLoss(reduction='batchmean')
    
    history = []
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            
            if len(batch) == 3:
                bx, by, bm = batch
                logits = model(bx, mask=bm)
            else:
                bx, by = batch
                logits = model(bx)
            
            log_probs = torch.log_softmax(logits, dim=1)
            
            # KLDivLoss expects log_probs as input and probabilities as target
            # We need to be careful with padding in target: if target is 0, KL is 0 provided log_prob is handled?
            # Standard KLDiv: y * (log(y) - log(pred)). If y=0, 0*... = 0.
            # But predicted probabilities on padded regions should be handled.
            # The mask in forward ensures logits are -1e9, so log_prob is ~ -20.
            # If target is 0, loss contribution is 0.
            
            loss = criterion(log_probs, by)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(loader)
        history.append(avg_loss)
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
            
    return history

def save_model(model: DeepSetsAllocator, path: str = "nn_surrogate.pth") -> None:
    """Save model weights and configuration."""
    data = {
        "state_dict": model.state_dict(),
        "config": model.config
    }
    torch.save(data, path)
    print(f"Model saved to {path}")

def load_model(path: str = "nn_surrogate.pth") -> DeepSetsAllocator:
    """Load model from disk using saved configuration."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model path {path} not found.")
        
    data = torch.load(path)
    config = data["config"]
    model = DeepSetsAllocator(**config)
    model.load_state_dict(data["state_dict"])
    model.eval()
    print(f"Model loaded from {path} (config={config})")
    return model

def demo_nn_surrogate() -> None:
    """Demonstrate variable-size training."""
    if torch is None:
        print("PyTorch not installed.")
        return

    print("--- NN Surrogate Demo (Variable Size) ---")
    # 1. Generate Data
    X, Y, M = generate_training_data(
        num_samples=50, n_total=10, k=2, min_arms=2, max_arms=4, mc_trials=200
    )
    
    # 2. Train
    model = DeepSetsAllocator(input_dim=2, hidden_dim=32)
    train_surrogate(model, X, Y, M, epochs=30, batch_size=8)
    
    # 3. Save/Load
    save_model(model, "demo_model.pth")
    loaded_model = load_model("demo_model.pth")
    
    # 4. Eval
    print("\nEvaluating on a 3-arm case:")
    # Arm 0: N(2, 1) [Good mean]
    # Arm 1: N(0, 5) [High variance -> Good for top-k]
    # Arm 2: N(-2, 0.5) [Bad]
    test_params = np.array([[[2.0, 1.0], [0.0, 5.0], [-2.0, 0.5]]], dtype=np.float32)
    test_mask = np.ones((1, 3), dtype=np.float32)
    
    with torch.no_grad():
        logits = loaded_model(torch.tensor(test_params), mask=torch.tensor(test_mask))
        probs = torch.softmax(logits, dim=1).numpy()[0]
        
    print(f"Params: {test_params[0]}")
    print(f"Probs:  {probs}")

if __name__ == "__main__":
    demo_nn_surrogate()
