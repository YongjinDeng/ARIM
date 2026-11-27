"""Deployment-side ARIM-v3 point density and norm-risk interface.

This module consumes only image/registration-visible inputs. A residual vector
is accepted only by `score_residual` for evaluation/scoring; it is not used to
form the model's mean, shape, or risk predictions.
"""
from __future__ import annotations
from pathlib import Path
import json,joblib
import numpy as np
from scipy.special import gammaln,logsumexp
from scipy.stats import f,norm

class ARIMV3:
    def __init__(self, model_json: str|Path, algorithm: str):
        p=Path(model_json);self.spec=json.loads(p.read_text(encoding='utf-8'));self.root=p.parent
        self.alg=algorithm;self.par=self.spec['algorithm_models'][algorithm]
        self.rad=joblib.load(self.root/self.par['radial_joblib'])
        self.dirs=self._sphere(int(self.spec['directions']['normalizer_nodes']))
    @staticmethod
    def _sphere(n:int)->np.ndarray:
        i=np.arange(n,dtype=float);z=1-2*(i+.5)/n;phi=np.pi*(3-np.sqrt(5))*i
        return np.c_[np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z]
    def _radial_parameters(self,features:dict)->tuple[float,float]:
        r=self.rad;kind=r['kind']
        if kind=='R-lin_HGBfeatures':
            x=np.array([features[k] for k in self.par['feature_names']],float);x=np.where(np.isfinite(x),x,r['mu'])
            z=np.r_[1.,(x-r['mu'])/r['sd']];s=float(np.exp(np.clip(z@r['beta'],-3,3)))
            return s,float(r['nu'])
        x=np.array([features[k] for k in self.par['feature_names']],float)[None,:]
        x=r['imputer'].transform(x);x=r['scaler'].transform(x);x=r['spline'].transform(x)[0]
        z=np.r_[1.,(x-r['mu'])/r['sd']];s=float(np.exp(np.clip(z@r['beta'],-3,3)))
        return s,float(r['nu'])
    def _radial_logpdf(self,rho:float,s:float,nu:float)->float:
        if rho<=0:
            return float(gammaln((nu+3)/2)-gammaln(nu/2)-1.5*np.log(nu*np.pi)-3*np.log(s))
        q=(rho/s)**2
        from scipy.stats import f as fdist
        return float(np.log(2*rho)-2*np.log(s)-np.log(3)+fdist.logpdf(q/3,3,nu))
    def _k5(self,d:np.ndarray,J:np.ndarray,Hpos:np.ndarray)->np.ndarray:
        p=self.par;noise_var=float(p['noise_sigma_hu'])**2
        j=np.asarray(J,float)/noise_var;j=(j+j.T)/2
        h=np.asarray(Hpos,float);h=(h+h.T)/2
        dn=np.linalg.norm(d);u=np.asarray(d,float)/dn if dn>1e-12 else np.zeros(3)
        P=np.eye(3)+(float(p['beta'])/float(p['c_eff']))*np.outer(u,u)
        invp=np.linalg.inv(P);lam=float(p['kappa'])*j+float(p['kappa_H'])*h/float(p['hbar'])
        post=np.linalg.inv(invp+lam);bias=post@(float(p['gamma'])**2*invp+lam)@post
        return 3* bias/np.trace(bias)
    def score_residual(self,features:dict,d:np.ndarray,J:np.ndarray,Hpos:np.ndarray,e:np.ndarray)->dict:
        """Return full 3D log density and its radial/directional decomposition."""
        e=np.asarray(e,float);d=np.asarray(d,float);rho=float(np.linalg.norm(e));s,nu=self._radial_parameters(features);lr=self._radial_logpdf(rho,s,nu)
        K=self._k5(d,J,Hpos);inv=np.linalg.inv(K)
        if rho==0:
            logp=lr
            return dict(rho_mm=0.,radial_logp=-np.inf,conditional_direction_logp=-float(np.log(4*np.pi)),jacobian_term=np.inf,logp=logp,zero_residual=True,nu_radial=nu,s_radial=s,K=K)
        u=e/rho;obs=-4*np.log1p(rho*rho*float(u@inv@u)/5.)
        q=np.einsum('ki,ij,kj->k',self.dirs,inv,self.dirs);raw=-4*np.log1p(rho*rho*q/5.)
        logz=float(logsumexp(raw)-np.log(len(raw)))
        ldir=float(obs-logz-np.log(4*np.pi));jac=-2*np.log(rho)
        return dict(rho_mm=rho,radial_logp=lr,conditional_direction_logp=ldir,jacobian_term=float(jac),logp=float(lr+ldir+jac),zero_residual=False,nu_radial=nu,s_radial=s,K=K)
    def norm_risk(self,features:dict,tau_mm:float)->float:
        """Predict P(||e||>tau); by construction it uses only the radial edge."""
        s,nu=self._radial_parameters(features)
        if self.rad['kind']=='R-NGB_LogNormal':
            mu=float(features['_radim_mu']);sig=float(features['_radim_sigma'])
            return float(norm.sf((np.log(tau_mm)-mu)/sig))
        return float(f.sf(tau_mm*tau_mm/(3*s*s),3,nu))

