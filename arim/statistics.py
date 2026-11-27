"""Patient-level statistics from the frozen NLST runner.
Use exactly the predeclared patient-composite input; no pointwise resampling.
The extracted sign-flip implementation was validated for n=10 (not a general large-n routine).
"""
import numpy as np
from scipy.stats import norm
BOOT_N=20000
BOOT_SEED=20261124

def bca_ci(x: np.ndarray, seed: int = BOOT_SEED, nboot: int = BOOT_N):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return (np.nan, np.nan)
    if n == 1 or np.allclose(x, x[0]):
        return (float(np.mean(x)), float(np.mean(x)))
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, n, size=(nboot, n))].mean(axis=1)
    z0 = norm.ppf(np.clip(np.mean(boot < x.mean()), 1/(2*nboot), 1-1/(2*nboot)))
    jack = np.array([np.delete(x, i).mean() for i in range(n)])
    delta = jack.mean() - jack
    den = 6 * np.sum(delta**2) ** 1.5
    acc = np.sum(delta**3) / den if den > 0 else 0.0
    out = []
    for a in (0.025, 0.975):
        z = norm.ppf(a)
        adj = norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))
        out.append(float(np.quantile(boot, np.clip(adj, 0, 1))))
    return tuple(out)

def exact_signflip(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan")
    signs = (((np.arange(1 << n, dtype=np.uint16)[:, None] >> np.arange(n)) & 1).astype(np.int8) * 2 - 1).astype(np.int8)
    stats = (signs.astype(np.float64) * x).mean(axis=1)
    return float(np.mean(np.abs(stats) >= abs(float(x.mean())) - 1e-15))
