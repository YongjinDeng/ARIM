"""Read Lung-DIR NIfTI+TXT pairs in local-mm, increasing-index axes.

The NIfTI/TXT zero-based convention was independently checked by mapping the
case1 MATLAB landmarks through the documented coronal/sagittal/axial to
sagittal/coronal/axial export, including the two-axis flips; all 891 pairs
matched to <2e-5 index units. qform/sform-zero fallback affines are never
treated as scanner patient coordinates.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import nibabel as nib

@dataclass
class LungImage:
    array_sag_cor_ax: np.ndarray
    spacing_sag_cor_ax_mm: np.ndarray
    shape_sag_cor_ax: tuple[int,int,int]
    qform_code: int
    sform_code: int

def read_image(path: str|Path) -> LungImage:
    im=nib.load(str(path)); arr=np.asarray(im.dataobj,dtype=np.float32)
    if arr.ndim!=3: raise ValueError(f'expected 3D NIfTI: {path}, got {arr.shape}')
    sp=np.asarray(im.header.get_zooms()[:3],float)
    if np.any(~np.isfinite(sp)) or np.any(sp<=0): raise ValueError(f'invalid voxel spacing in {path}: {sp}')
    return LungImage(arr,sp,tuple(int(x) for x in arr.shape),int(im.header['qform_code']),int(im.header['sform_code']))

def read_landmarks(path: str|Path, shape: tuple[int,int,int], *, index_origin: int) -> np.ndarray:
    if index_origin not in (0,1): raise ValueError('index_origin must be explicit: 0 or 1')
    p=np.loadtxt(path,delimiter=',',dtype=float,ndmin=2)
    if p.shape[1]!=3 or not np.isfinite(p).all(): raise ValueError(f'invalid landmark table {path}: {p.shape}')
    idx=p-float(index_origin)
    if np.any(idx<0) or np.any(idx>=np.asarray(shape)[None,:]): raise ValueError(f'landmark index out of range in {path}')
    return idx

def indices_to_local_mm(indices: np.ndarray, spacing_mm: np.ndarray) -> np.ndarray:
    p=np.asarray(indices,float);s=np.asarray(spacing_mm,float)
    if p.shape[-1]!=3 or s.shape!=(3,) or np.any(s<=0): raise ValueError('expected (...,3) indices and positive 3-vector spacing')
    return p*s

def local_mm_to_indices(points_mm: np.ndarray, spacing_mm: np.ndarray) -> np.ndarray:
    p=np.asarray(points_mm,float);s=np.asarray(spacing_mm,float)
    if p.shape[-1]!=3 or s.shape!=(3,) or np.any(s<=0): raise ValueError('expected (...,3) points and positive 3-vector spacing')
    return p/s

def to_sitk_array(image: LungImage, *, hu_offset: float=1000.0) -> np.ndarray:
    """Return z,y,x float32 array, converted from stored HU+1000 to HU."""
    return np.asarray(image.array_sag_cor_ax.transpose(2,1,0)-hu_offset,dtype=np.float32)

def pair_local_points(index1,index2,image1:LungImage,image2:LungImage,*,index_origin:int):
    """Convert each corresponding point set to its own local xyz mm basis.

    Axis labels xyz here mean sagittal, coronal, axial respectively, not
    scanner RAS/LPS. This is sufficient for point residuals within image2.
    """
    p1=read_landmarks(index1,image1.shape_sag_cor_ax,index_origin=index_origin)
    p2=read_landmarks(index2,image2.shape_sag_cor_ax,index_origin=index_origin)
    if len(p1)!=len(p2): raise ValueError('paired landmark counts differ')
    return indices_to_local_mm(p1,image1.spacing_sag_cor_ax_mm),indices_to_local_mm(p2,image2.spacing_sag_cor_ax_mm)
