"""Scale-free ACG scoring and fixed ARIM comparison shapes.

These functions implement the equations used by the final nested ACG
comparisons. They do not fit a model and do not use observed residuals to
construct a point prediction.
"""
from __future__ import annotations
import numpy as np

LOG_UNIFORM = -float(np.log(4.0*np.pi))

def normalize_trace3(matrix: np.ndarray) -> np.ndarray:
    a = np.asarray(matrix, dtype=float)
    if a.shape != (3, 3) or not np.isfinite(a).all():
        raise ValueError("matrix must be finite 3x3")
    a = (a + a.T) / 2
    tr = float(np.trace(a))
    if tr <= 0:
        raise ValueError("matrix must have positive trace")
    return 3.0*a/tr

def acg_logpdf(scatter: np.ndarray, direction: np.ndarray) -> float:
    """Normalized ACG log density per steradian for a nonzero direction."""
    s = (np.asarray(scatter, float) + np.asarray(scatter, float).T)/2
    u = np.asarray(direction, float)
    if s.shape != (3,3) or u.shape != (3,) or not np.isfinite(s).all() or not np.isfinite(u).all():
        raise ValueError("expected finite 3x3 scatter and 3-vector")
    nu = float(np.linalg.norm(u))
    if nu <= 0: raise ValueError("direction must be nonzero")
    u = u/nu
    w = np.linalg.eigvalsh(s)
    if w[0] <= 0: raise ValueError("ACG scatter must be positive definite")
    sign, logdet = np.linalg.slogdet(s)
    q = float(u @ np.linalg.solve(s,u))
    return float(LOG_UNIFORM - .5*logdet - 1.5*np.log(q))

def motion_shape(displacement: np.ndarray, alpha: float) -> np.ndarray:
    """Trace-3 K2/M motion shape; zero motion yields Uniform."""
    d = np.asarray(displacement,float)
    if d.shape != (3,) or not np.isfinite(d).all() or alpha < 0:
        raise ValueError("expected finite 3-vector and nonnegative alpha")
    norm = float(np.linalg.norm(d))
    if norm <= 1e-12: return np.eye(3)
    u = d/norm
    return normalize_trace3(np.eye(3) + float(alpha)*np.outer(u,u))

def equal_weight_composite(*shapes: np.ndarray) -> np.ndarray:
    """Fixed equal-weight scatter average followed by trace-3 normalization."""
    if not shapes: raise ValueError("at least one shape is required")
    return normalize_trace3(np.mean([np.asarray(s,float) for s in shapes],axis=0))

def nested_shapes(global_shape: np.ndarray, motion: np.ndarray,
                  j_shape: np.ndarray | None = None,
                  h_shape: np.ndarray | None = None) -> dict[str,np.ndarray]:
    """Return the prespecified G, GM, GMJ and optional GMJH compositions."""
    out={"G":normalize_trace3(global_shape),
         "GM":equal_weight_composite(global_shape,motion)}
    if j_shape is not None:
        out["GMJ"]=equal_weight_composite(global_shape,motion,j_shape)
        if h_shape is not None:
            out["GMJH"]=equal_weight_composite(global_shape,motion,j_shape,h_shape)
    return out
