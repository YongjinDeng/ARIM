"""Core directional functions extracted from the frozen study implementation.
The caller supplies already computed physical features J, Hpos, and d.
No CT preprocessing, feature extraction, registration or radial models are included.
"""
import numpy as np
from scipy.special import logsumexp
LOGU=-float(np.log(4*np.pi))

def k5_shape(d:np.ndarray,J:np.ndarray,Hpos:np.ndarray,par:dict)->np.ndarray:
        p=par;noise_var=float(p['noise_sigma_hu'])**2
        j=np.asarray(J,float)/noise_var;j=(j+j.T)/2
        h=np.asarray(Hpos,float);h=(h+h.T)/2
        dn=np.linalg.norm(d);u=np.asarray(d,float)/dn if dn>1e-12 else np.zeros(3)
        P=np.eye(3)+(float(p['beta'])/float(p['c_eff']))*np.outer(u,u)
        invp=np.linalg.inv(P);lam=float(p['kappa'])*j+float(p['kappa_H'])*h/float(p['hbar'])
        post=np.linalg.inv(invp+lam);bias=post@(float(p['gamma'])**2*invp+lam)@post
        return 3* bias/np.trace(bias)

def acg_score(S: np.ndarray, u: np.ndarray) -> float:
    S = (np.asarray(S, float) + np.asarray(S, float).T) / 2
    w, V = np.linalg.eigh(S)
    if not np.isfinite(w).all() or w[0] <= 0:
        return np.nan
    coeff = V.T @ np.asarray(u, float)
    q = float(np.sum(coeff * coeff / w))
    return float(LOGU - 0.5 * np.log(w).sum() - 1.5 * np.log(q))

def fibonacci_sphere(n: int) -> np.ndarray:
    if n < 4: raise ValueError("Use at least four sphere directions")
    i=np.arange(n,dtype=float);z=1.-2.*(i+.5)/n;phi=np.pi*(3.-np.sqrt(5.))*i
    return np.c_[np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z]

def conditional_score(K, u, rho_mm, n=4096):
    """Frozen K5 angular log density, using the realized radius only for evaluation."""
    K=np.asarray(K,float);u=np.asarray(u,float);inv=np.linalg.inv(K)
    dirs=fibonacci_sphere(n)
    obs=-4*np.log1p(rho_mm*rho_mm*float(u@inv@u)/5.)
    q=np.einsum('ki,ij,kj->k',dirs,inv,dirs)
    raw=-4*np.log1p(rho_mm*rho_mm*q/5.)
    return float(obs-(logsumexp(raw)-np.log(len(raw)))+LOGU)
