"""Distribution primitives (normal/lognormal) used across the project.

These helpers centralize sampling and CDF evaluations so the rest of the
order-statistics pipeline can focus on allocations and optimization logic,
as laid out in `cursor_prompt.txt`."""

import math
import random
from typing import Tuple, Callable, Dict, Any, List

import numpy as np

# -----------------------------
# Basic distribution utilities
# -----------------------------

def normal_sample(mu: float, sigma: float, size: int = 1) -> np.ndarray:
    """Sample from N(mu, sigma^2)."""
    return np.random.normal(mu, sigma, size)


def lognormal_sample(mu: float, sigma: float, size: int = 1) -> np.ndarray:
    """Sample from LogNormal(exp(mu), sigma). mu, sigma are underlying normal parameters."""
    return np.random.lognormal(mean=mu, sigma=sigma, size=size)


def normal_cdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    """Normal CDF using error function."""
    z = (x - mu) / (sigma * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(z))


def lognormal_cdf(x: float, mu: float, sigma: float) -> float:
    """Lognormal CDF via normal CDF of log(x)."""
    if x <= 0:
        return 0.0
    return normal_cdf(math.log(x), mu, sigma)


# -----------------------------
# Distribution registry
# -----------------------------

class Distribution:
    """Simple wrapper describing a parametric distribution and its methods.

    Attributes
    ----------
    kind : str
        'normal' or 'lognormal'.
    params : dict
        Parameters, e.g. {'mu': 0.0, 'sigma': 1.0}.
    """

    def __init__(self, kind: str, **params: Any) -> None:
        self.kind = kind
        self.params = params

    def sample(self, size: int = 1) -> np.ndarray:
        if self.kind == "normal":
            return normal_sample(self.params["mu"], self.params["sigma"], size=size)
        elif self.kind == "lognormal":
            return lognormal_sample(self.params["mu"], self.params["sigma"], size=size)
        else:
            raise ValueError(f"Unknown distribution kind: {self.kind}")

    def cdf(self, x: float) -> float:
        if self.kind == "normal":
            return normal_cdf(x, self.params["mu"], self.params["sigma"])
        elif self.kind == "lognormal":
            return lognormal_cdf(x, self.params["mu"], self.params["sigma"])
        else:
            raise ValueError(f"Unknown distribution kind: {self.kind}")

    def __repr__(self) -> str:
        return f"Distribution(kind={self.kind!r}, params={self.params!r})"


def make_distribution(kind: str, params: Dict[str, Any]) -> Distribution:
    """Factory for Distribution objects."""
    return Distribution(kind, **params)


def sample_from_family(family: str, params_list: List[Dict[str, Any]], sizes: List[int]) -> np.ndarray:
    """Convenience: draw concatenated samples from multiple distributions of same family.

    Parameters
    ----------
    family : {'normal', 'lognormal'}
    params_list : list of param dicts
    sizes : list of ints, same length as params_list
    """
    assert len(params_list) == len(sizes)
    samples = []
    for params, n in zip(params_list, sizes):
        d = Distribution(family, **params)
        samples.append(d.sample(size=n))
    if not samples:
        return np.array([])
    return np.concatenate(samples)
