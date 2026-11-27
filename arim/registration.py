"""Public adapters for the frozen Lung-DIR registration implementations.

Inputs are arrays and local physical coordinates in an explicit xyz basis.
This module does not infer scanner RAS/LPS geometry or pair landmarks.
"""
from __future__ import annotations
from pathlib import Path
import re
import numpy as np
from scipy import ndimage as ndi

def _resample_grid(array_zyx, spacing_zyx, grid_mm, output_shape):
    mat=np.diag(float(grid_mm)/np.asarray(spacing_zyx,float))
    return ndi.affine_transform(np.asarray(array_zyx,float),mat,offset=0.,
        output_shape=tuple(output_shape),order=1,mode="nearest",prefilter=False)

def _downscale(array):
    x=np.clip(np.asarray(array,dtype=np.float32),-1000.,300.)
    x=ndi.gaussian_filter(x,.5,mode="nearest")
    return (x+1000.)/1300.

def run_ilk_local(fixed_zyx, moving_zyx, fixed_spacing_xyz_mm,
                  moving_spacing_xyz_mm, fixed_points_xyz_mm,
                  *, grid_mm=4.0, radius=4, num_warp=5):
    """Run the study's 4-mm optical-flow iLK adapter on local-mm arrays.

    Returns predicted coordinates and the sampled displacement. Coordinates
    are local xyz (sagittal, coronal, axial for the Lung-DIR adapter), not
    scanner RAS/LPS. No target landmarks or residuals are used.
    """
    from skimage.registration import optical_flow_ilk
    f=np.asarray(fixed_zyx,dtype=np.float32)-1000.
    m=np.asarray(moving_zyx,dtype=np.float32)-1000.
    sf=np.asarray(fixed_spacing_xyz_mm,float); sm=np.asarray(moving_spacing_xyz_mm,float)
    p=np.asarray(fixed_points_xyz_mm,float)
    if f.ndim!=3 or m.ndim!=3 or p.ndim!=2 or p.shape[1]!=3:
        raise ValueError("expected zyx 3D images and N x 3 local-xyz points")
    if sf.shape!=(3,) or sm.shape!=(3,) or np.any(sf<=0) or np.any(sm<=0):
        raise ValueError("spacing must be positive xyz millimetres")
    spf=sf[::-1]; spm=sm[::-1]
    outshape=tuple((np.floor((np.asarray(f.shape)-1)*spf/grid_mm).astype(int)+1).tolist())
    fg=_downscale(_resample_grid(f,spf,grid_mm,outshape))
    mg=_downscale(_resample_grid(m,spm,grid_mm,outshape))
    flow=optical_flow_ilk(fg,mg,radius=radius,num_warp=num_warp,
                          gaussian=True,prefilter=True,dtype=np.float32)
    grid=(p/grid_mm)[:,::-1]
    disp_zyx=np.stack([ndi.map_coordinates(flow[k],grid.T,order=1,mode="nearest",
        prefilter=False) for k in range(3)],axis=1)*grid_mm
    disp_xyz=disp_zyx[:,::-1]
    return {"predicted_xyz_mm":p+disp_xyz,"displacement_xyz_mm":disp_xyz,
            "flow_zyx":flow,"grid_spacing_mm":float(grid_mm)}

def _itk_image(array_zyx, spacing_xyz_mm):
    import itk
    image=itk.image_from_array(np.asarray(array_zyx,dtype=np.float32))
    image.SetSpacing(tuple(float(x) for x in spacing_xyz_mm))
    image.SetOrigin((0.,0.,0.))
    image.SetDirection(itk.matrix_from_array(np.eye(3)))
    return image

def _write_points(path: Path, points_xyz_mm):
    p=np.asarray(points_xyz_mm,float)
    with path.open("w",encoding="ascii") as f:
        f.write(f"point\n{len(p)}\n")
        for row in p: f.write("%.9f %.9f %.9f\n"%tuple(row))

def _parse_transformix_points(path: Path):
    pts=[]
    for line in path.read_text(encoding="utf-8",errors="replace").splitlines():
        m=re.search(r"OutputPoint\s*=\s*\[([^]]+)\]",line)
        if m: pts.append([float(x) for x in m.group(1).split()])
    out=np.asarray(pts,float)
    if out.ndim!=2 or out.shape[1]<3: raise RuntimeError("Transformix outputpoints.txt has no mapped points")
    return out[:,:3]

def run_elastix_cascade_local(fixed_zyx, moving_zyx, spacing_xyz_mm,
                              fixed_points_xyz_mm, parameter_files,
                              output_dir, *, fixed_mask_zyx=None):
    """Run the frozen three-stage Elastix/Transformix chain on local-mm data.

    Supply the exact study parameter files in affine, B-spline 1, B-spline 2
    order. The complete returned parameter object is passed to Transformix.
    This is a local-basis adapter; scanner-coordinate conversion is external.
    """
    import itk
    pars=[Path(p).resolve() for p in parameter_files]
    if len(pars)!=3 or not all(p.is_file() for p in pars):
        raise ValueError("three existing parameter files (affine, bspline1, bspline2) are required")
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    fixed=_itk_image(fixed_zyx,spacing_xyz_mm); moving=_itk_image(moving_zyx,spacing_xyz_mm)
    mask=None
    if fixed_mask_zyx is not None:
        mask=itk.image_from_array(np.asarray(fixed_mask_zyx,dtype=np.uint8))
        mask.SetSpacing(tuple(float(x) for x in spacing_xyz_mm))
        mask.SetOrigin((0.,0.,0.)); mask.SetDirection(itk.matrix_from_array(np.eye(3)))
    transform_object=None
    for stage,par_file in enumerate(pars):
        po=itk.ParameterObject.New(); po.AddParameterFile(str(par_file))
        if stage==2: po.SetParameter("ErodeMask",["false"]*5)
        reg=itk.ElastixRegistrationMethod.New(fixed,moving)
        reg.SetParameterObject(po); reg.SetOutputDirectory(str(out/f"stage{stage}"))
        reg.SetLogToConsole(False); reg.SetLogToFile(True)
        if transform_object is not None: reg.SetInitialTransformParameterObject(transform_object)
        if stage==2 and mask is not None: reg.SetFixedMask(mask)
        reg.UpdateLargestPossibleRegion()
        transform_object=reg.GetTransformParameterObject()
    ptsdir=out/"transformix_points"; ptsdir.mkdir(exist_ok=True)
    point_file=ptsdir/"fixed_points.pts"; _write_points(point_file,fixed_points_xyz_mm)
    tx=itk.TransformixFilter.New(moving)
    tx.SetTransformParameterObject(transform_object)
    tx.SetFixedPointSetFileName(str(point_file)); tx.SetOutputDirectory(str(ptsdir))
    tx.SetLogToConsole(False); tx.SetLogToFile(True); tx.UpdateLargestPossibleRegion()
    mapped=_parse_transformix_points(ptsdir/"outputpoints.txt")
    return {"mapped_xyz_mm":mapped,"transform_parameter_object":transform_object,
            "output_dir":str(out)}
