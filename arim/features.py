"""Reusable local-feature routines extracted from the frozen ARIM code.

Image/landmark registration adapters are deliberately not hidden here:
callers must provide explicit physical spacing, array-axis order and feature
locations. Original implementations: src/arim_x1_score_external.py and
scripts/arim_e7_landscape.py in the frozen study archive.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi

def tensor_at_xyz(gradients_zyx, point_xyz_mm, spacing_xyz_mm, array_shape_zyx,
                  sigma_int_mm=4.0):
    """Frozen local physical structure tensor, returned in xyz component order."""
    sp=np.asarray(spacing_xyz_mm,float)
    if sp.shape!=(3,) or np.any(~np.isfinite(sp)) or np.any(sp<=0):
        raise ValueError("spacing_xyz_mm must contain three positive values")
    p=(np.asarray(point_xyz_mm,float)/sp)[::-1]
    shape=np.asarray(array_shape_zyx,int)
    spzyx=sp[::-1]
    rad=np.ceil((3*sigma_int_mm+3.)/spzyx).astype(int)
    lo=np.maximum(0,np.floor(p).astype(int)-rad)
    hi=np.minimum(shape,np.floor(p).astype(int)+rad+2)
    if np.any(hi<=lo): raise ValueError("point does not overlap image")
    sl=tuple(slice(int(a),int(b)) for a,b in zip(lo,hi))
    axes=np.ogrid[tuple(slice(int(a),int(b)) for a,b in zip(lo,hi))]
    w=np.ones(tuple(hi-lo),np.float32)
    for a in range(3):
        w*=np.exp(-.5*((axes[a]-p[a])*spzyx[a]/sigma_int_mm)**2)
    jzyx=np.zeros((3,3),float)
    for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)):
        q=ndi.gaussian_filter(gradients_zyx[a][sl]*gradients_zyx[b][sl],
                              sigma_int_mm/spzyx,mode="nearest")
        val=float(np.sum(q*w)/np.sum(w))
        jzyx[a,b]=jzyx[b,a]=val
    return jzyx[::-1,::-1]

def mind_probe_design(step_mm=1.0):
    """Frozen 27-position cubic probe design, including its center."""
    h=float(step_mm)
    if h<=0: raise ValueError("step_mm must be positive")
    d=np.array([(x,y,z) for x in (-h,0.,h)
                for y in (-h,0.,h) for z in (-h,0.,h)],float)
    return d

def fit_mind_landscape(deltas_xyz_mm, losses):
    """Fit the frozen local quadratic and return raw and positive-spectrum Hessians."""
    d=np.asarray(deltas_xyz_mm,float); y=np.asarray(losses,float)
    if d.ndim!=2 or d.shape[1]!=3 or y.shape!=(len(d),) or len(d)<10:
        raise ValueError("need paired N x 3 offsets and N losses")
    x=np.column_stack([np.ones(len(d)),d[:,0],d[:,1],d[:,2],
        .5*d[:,0]**2,.5*d[:,1]**2,.5*d[:,2]**2,
        d[:,0]*d[:,1],d[:,0]*d[:,2],d[:,1]*d[:,2]])
    b=np.linalg.lstsq(x,y,rcond=None)[0]
    grad=b[1:4]
    h=np.array([[b[4],b[7],b[8]],[b[7],b[5],b[9]],[b[8],b[9],b[6]]])
    eig,v=np.linalg.eigh((h+h.T)/2)
    hpos=(v*np.maximum(eig,0.))@v.T
    rmse=float(np.sqrt(np.mean((y-x@b)**2)))
    return {"coefficients":b,"gradient":grad,"hessian":h,"eigenvalues":eig,
            "hessian_positive":hpos,"fit_rmse":rmse,
            "negative_eigenvalue_count":int(np.sum(eig<0)),
            "negative_eigenvalue_mass":float(np.abs(eig[eig<0]).sum())}
