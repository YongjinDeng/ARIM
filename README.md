# ARIM: same shape, different directional law

This repository contains the released mathematical and scoring code for the ARIM lung-CT registration-error study. It implements the frozen K5 directional shape, radius-conditioned K5 angular scoring, the radius-free K5-ACG-RAW scoring rule, fixed Uniform/motion/global/local ACG comparisons, local J/H feature routines, the study's iLK and three-stage Elastix adapters, patient-level inference helpers, and synthetic examples.

The final scientific model is **K5-ACG-RAW**: the ACG density is evaluated using the frozen K5 shape matrix. It is a theory-motivated, radius-free alternative angular law; it is **not** the exact marginal direction distribution of the radius-conditioned K5 kernel. The original locked COPDgene K5 P1 result was negative. Later COPDgene ACG findings are post hoc exploratory. NLST was evaluated with the frozen candidate, but complete patient-identity non-overlap with Lung-DIR could not be verified.

## Reproduction boundary

The package can reproduce the mathematical scoring functions, synthetic checks, and the published analyses from compatible point-level feature/prediction tables. It includes the frozen K5 directional parameters and the ARIM-v3 radial scoring assets. The image/registration adapters expose the study's implementation, but full CT-to-paper reproduction requires provider-supplied images and landmarks, the exact frozen registration parameter files, compatible ITK/Elastix installations, and cohort-specific image-coordinate metadata. This repository does **not** include restricted or large medical images, patient-level coordinates, full intermediate feature tables, or all study result archives. It therefore does **not** claim that a clean checkout alone reproduces the complete end-to-end cohort pipeline.

The Lung-DIR reader retains its documented local sagittal-coronal-axial basis and does not reinterpret qform/sform-zero files as scanner RAS/LPS coordinates. Users must establish and document the correct coordinate mapping for their data before registration or scoring. Never use observed residuals to form a prediction.

## Installation and tests

The release was tested with Python 3.12, NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.9.1, and joblib 1.5.3.

Core functions:

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
~~~

Optional registration dependencies:

~~~bash
python -m pip install -r requirements-registration.txt
~~~

Elastix requires a compatible ITKElastix build and the study's three parameter files in affine, B-spline 1, B-spline 2 order. The adapters take arrays and explicit local physical spacing; they do not discover, download, or pair clinical data.

## Minimal synthetic demonstration

~~~bash
python examples/synthetic_demo.py
~~~

The example evaluates normalized ACG/K5 densities on synthetic directions and writes only synthetic output. It is not a clinical result and is not used to estimate or modify any model parameter.

## Study versions and data

- Scientific freeze source: commit a81fe5a359f48e4aad54b9f47c7a4540807f2c10, tag arim-final-candidate-freeze-20261124.
- This GitHub repository is a curated release extraction, not a copy of the private study repository or its Git history.
- DIR-Lab/COPDgene access: https://www.dir-lab.com/ (provider terms apply).
- Lung-DIR: https://doi.org/10.5281/zenodo.8200423.
- NLST Lung250M-4B: https://github.com/multimodallearning/Lung250M-4B (provider terms apply).

For each cohort, use provider-provided files and cite the source. Do not upload patient coordinates, medical images, or restricted data to this repository.

## Citation

See CITATION.cff. The manuscript and its frozen model version are the scientific reference.
