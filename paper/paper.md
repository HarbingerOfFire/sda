---
title: 'SDA: An open-source Python library for stellar candidate detection, PSF photometry, and image reconstruction'
tags:
  - Python
  - astronomy
  - stellar photometry
  - source detection
  - image reconstruction
authors:
  - name: Malachi Syfrett
    orcid: 0009-0002-8247-3452
    affiliation: "1"
affiliations:
  - name: Department of Physics, New Mexico State University, United States
    index: 1
date: 20 December 2026
bibliography: paper.bib
---

# Summary

Astronomical images contain information about the positions and brightnesses of stars, but extracting a usable catalog requires distinguishing stellar images from noise, estimating their brightnesses, and accounting for the background. Star Detection Algorithm (SDA) is an open-source Python library for investigating these tasks in calibrated optical images. It identifies candidate positions, fits models of stellar light distributions, estimates aperture fluxes, and reconstructs the image from the fitted sources and estimated sky. Users can compare independent Gabor and Fourier-domain candidate lists, inspect which proposed sources survive fitting and selection, and assess the reconstructed image against the input. SDA is distributed as an installable Python package, with a versioned software archive [@sda2026]. It operates locally without requiring access to an astronomical catalog or online service for detection.

# Statement of need

Research groups studying optical star fields often need more than a list of detected peaks. Candidate selection, photometric measurement, and image modeling interact: a promising filter response may not correspond to a viable stellar fit, while an aggressive quality selection can remove real but faint or blended sources. For researchers exploring source-detection methods, intermediate catalogs and fit diagnostics make these trade-offs observable rather than hiding them in a single final list.

SDA was developed for an independent investigation of candidate filtering and raw-image photometry using telescope observations. Its intended users are researchers and students investigating stellar-source detection, fitted flux measurement, and reconstruction in calibrated images. Rather than estimate brightness from the transformed detection image, it explicitly separates proposal generation from measurement on the original integrated-count pixels. This permits examination of how changing selection or quality criteria affects both the catalog and the reconstructed image. It also allows a user to supply a field-specific measured photometric zero point without changing the candidate selection. The library does not perform instrument calibration, establish a limiting magnitude from detection counts alone, or replace a complete crowded-field reduction pipeline.

# State of the field

Established source-extraction tools include SExtractor [@bertin1996], SEP [@barbary2016], and Photutils [@photutils]. DAOPHOT provides a mature approach to stellar profile fitting in crowded fields [@stetson1987]. These tools address many of the underlying tasks and are appropriate baselines rather than competitors that need to be replaced. Matched-filter approaches also have a principled role in astronomical detection when the signal and noise models are known [@zackay2017].

SDA's contribution is the particular coupling of two independent filter-response catalogs to a constrained raw-image fitting cohort, explicit proposal lineage and quality diagnostics, and reconstruction from the same fitted models. The investigation originally required agreement between Gabor and Fourier responses; retaining both candidate lists made it possible to evaluate that restriction rather than assume it improved detection. This controlled comparison and the ability to reconstruct alternative subsets of models motivated a separate experimental library rather than a modification to the source-extraction APIs of SEP or Photutils. SDA is not a general deblender, and its Fourier convolution of a gradient-derived image should not be interpreted as an optimal multi-exposure estimator. Researchers requiring sophisticated background models, joint crowded-field fitting, or mature survey processing should continue to consider established packages.

# Software design

The library applies Sobel gradients and median filtering to create a detection image. Gabor responses and Fourier-domain convolution with a stellar template generate independent position lists. The released configuration uses FFT-origin proposals, retaining Gabor support as metadata rather than requiring it. A position gate limits the displacement between the detection-stage fit and its seed. This choice preserves proposal identity while preventing displaced fits from silently defining unrelated candidates.

Photometric fits use a circular Moffat profile [@moffat1969] on the calibrated image after estimating a coarse background. A bounded free-center fit is attempted first and a fixed-center retry is available. Local pixels are assigned to the nearest proposal instead of jointly fitting overlapping sources. This deliberately simpler strategy makes model ownership and reconstruction explicit but is limited in crowded or saturated fields. Pixel-integrated profile models supply fractional-aperture fluxes and a rendering of the selected or all numerical fits. Background-only flux covariance gives a conditional signal-to-noise measure; the default selection requires this value to be at least three. The uncertainty model is not a full detector-noise or calibration error budget.

The core package depends on NumPy and SciPy and supports two-dimensional arrays directly. Optional FITS access uses Astropy [@astropy2022]. Detection, fitting, calibration metadata, and output objects are separated from repository-only research scripts that compare against Gaia positions, test injection recovery, and replay historical configurations. The package is usable without WCS, a zero point, or a remote catalog. Ordinary arrays must represent finite integrated image counts; the software does not convert arbitrary count-rate images into that representation.

# Research impact statement

SDA has been used by its developer in research on measured stellar-field images, including NGC 7790, NGC 2419, and SA 98. The reference-field study evaluated changes to candidate selection, numerical fitting, and quality thresholds using a preserved input image; the latter two observed fields were then used in a frozen-configuration external catalog evaluation. The historical validation documentation identifies the released reference configuration and its simulation and injection experiments. For example, in the reference image 3,303 models met the default quality selection, of which 3,142 associated one-to-one with Gaia DR3 positions within two pixels [@gaia2023]. This is positional association, not verified detection purity.

A fixed-configuration test of 288 injected sources on that image recovered 162 with the selected SDA configuration, compared with 144 using SEP and 201 using direct Photutils DAOFIND. These fixed operating points are not equivalent thresholds or matched false-detection rates; the placements and profiles are conditional on the original development field. The comparisons motivate documenting the trade-off between retaining a source and reporting a viable flux estimate, rather than asserting general superiority over existing detectors. An extended technical report and a separate reproducibility archive containing the frozen inputs and benchmark scripts are in preparation; the permanent data identifier and public replay instructions must be added before submission of this paper. The software archive is already identified separately [@sda2026]. No external adoption or published science application is claimed at this time.

# AI usage disclosure

OpenAI ChatGPT (including GPT-6.2 for the current publication-preparation work) was used to assist with code generation and refactoring, test development, documentation, numerical analysis and replay scripts, preparation of data-derived figures, and manuscript drafting and editing. The source observations and archived diagnostics, not AI-generated measurements, supply the reported numerical evidence. Earlier model identifiers and versions must be checked against the author's development records; this draft does not claim that all historical model versions have been established. The author supplied the original research problem, observations and design objectives, and performed local regression runs during iterative development. Before submission, the author must personally review, edit and validate all AI-assisted materials, confirm the core design decisions and the complete disclosure, and take responsibility for the submitted work.

# Acknowledgements

The author is affiliated with the Department of Physics, New Mexico State University; this research was conducted independently of the university and received no external financial funding. The author thanks the owner of Dimension Point Observatory (DPO; V42) for providing access to its telescopes at no cost. The observatory support was in-kind. The research uses Gaia data from the European Space Agency [@gaia2016], processed by the Gaia Data Processing and Analysis Consortium (DPAC), whose work is supported by national institutions participating in the Gaia Multilateral Agreement.

# References
