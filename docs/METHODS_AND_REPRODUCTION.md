# Methods and reproduction scope

## Directional shapes and densities

The frozen K5 shape is trace-normalized and built from the motion prior, the local structure tensor J, and the positive-spectrum matching-loss Hessian H+. Its exact implementation is in arim/directional.py and the original ARIM-v3 scoring implementation is retained in arim/arim_v3.py. K5 is a directional shape, not a physical covariance.

The radius-conditioned K5 angular kernel is proportional to (1 + (rho^2/5) q)^(-4), where q = u^T K^(-1) u. Its normalizer is evaluated on the fixed 4096-direction Fibonacci quadrature in the frozen scorer. The K5-ACG-RAW model evaluates the normalized ACG density using the frozen K5 shape; this is a radius-free alternative law and is not claimed to be the exact marginalization of the conditional K5 kernel.

The final nested comparison uses fixed equal-weight scatter compositions G, GM, GMJ and, where H is eligible, GMJH. These are fixed mathematical baselines; this code does not fit them on an evaluation cohort.

## Feature and registration adapters

arim/features.py contains the frozen physical structure-tensor and local quadratic MIND-landscape fitting routines. arim/lungdir_adapter.py reads Lung-DIR NIfTI/TXT data in the dataset's documented local basis. arim/registration.py exposes the study's local-mm iLK and three-stage Elastix/Transformix adapters. For Elastix, supply the exact affine, B-spline 1 and B-spline 2 parameter files in that order.

The adapters intentionally require explicit image arrays, spacing and local coordinates. They do not assume scanner orientation from an absent or zero NIfTI affine. They do not select landmarks by looking at residuals. Users must map provider coordinates to the stated basis using provider documentation and validate the mapping before running registration.

The study's historical pipeline scripts used machine-specific project and data paths. Those orchestration scripts are not published as if they were portable. The callable adapters are source-derived; their clean-install image-to-result chain has not been validated on every supported platform.

## Statistics

arim/statistics.py provides patient-level paired inference routines. Supply one paired effect per independent patient to exact_signflip and bca_ci. Landmark rows are not independent bootstrap units.

## Scope and limits

This curated source release includes the scoring and reusable feature/registration functions and frozen model assets. It excludes CT, DICOM, landmark coordinates, restricted patient-level rows, full checkpoints, historical review archives and cohort-specific results. Provider downloads, original locked parameter files, and compatible external imaging libraries are required for complete image-to-paper regeneration. No claim of full end-to-end reproduction is made from a clean checkout alone.
