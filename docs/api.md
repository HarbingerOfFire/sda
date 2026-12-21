# Public API

Install the package as described in the [README](../README.md). Import public objects from `sda`; internal underscore-prefixed modules and `research/` scripts are not a stable package API.

## Entry points

| Interface | Input | Output |
|---|---|---|
| `detect_stars(image, *, config=None, calibration=None, exposure_seconds=None)` | Finite real 2-D array of integrated counts | `DetectionResult` |
| `detect_fits(path, *, hdu=None, config=None, calibration=None, exposure_seconds=None)` | FITS path, optional HDU index/name; requires Astropy | `DetectionResult` |

FITS access uses the first 2-D image HDU by default. The image is not mutated. Positions have zero-based x=column, y=row convention. Invalid configuration, incompatible aperture radii, invalid image arrays, and explicitly rate-valued FITS units are rejected. Absence of a units keyword is not proof of count units; the caller must check normalization.

## Configuration and calibration

`DetectionConfig` is an immutable dataclass. Common fields:

- `minimum_snr` defaults to 3 (conditional aperture-flux SNR); use `None` to select every numerically accepted raw-image model.
- `background_sigma` is in integrated counts. If omitted, it is estimated from available background residuals; archived reference comparisons should use the measured value in the validation record.
- `fit_max_nfev=500` sets the numerical fit budget.
- `edge_margin=0` and `aperture_radius_pixels=4.0` are the released defaults. Changing either changes the effective footprint or measured flux.
- `saturation_level` is optional; do not infer physical saturation from the largest observed pixel.
- `psf_fwhm`, `psf_beta`, `psf_size`, Gabor/FFT thresholds and matching fields affect proposals; see the dataclass source for the complete validated defaults.

`PhotometricCalibration(exposure_seconds, zero_point, zero_point_random_error_mag, aperture_radius_pixels=4.0)` takes a measured aperture-based V zero point for integrated counts divided by exposure time. Match its aperture radius to the detection config. Without a zero point no calibrated magnitude is reported. Exposure alone enables counts per second, not a calibrated magnitude.

## Outputs

- `DetectionResult.stars`: quality-selected `Star` models; `models`: all numerically accepted models. `positions` contains selected x,y pairs; `len(result)` is the selected count.
- `proposals`, `fit_attempts`, `gabor_candidates`, `fft_candidates` retain proposal and fit lineage; a Gabor match is a reported feature, not a required veto.
- `Star` includes center, FWHM, amplitude, fit method, aperture and rendered-model flux, conditional uncertainty, SNR, quality flags and optional V magnitude. An incomplete/invalid aperture may lack a valid aperture-flux estimate.
- `to_rows(include_all=False)` produces dictionaries for catalog export. `reconstruct(include_all=False, include_background=True)` renders selected or all models at input dimensions and optionally adds the sky estimate once. These methods do not modify the catalog.
- `background`, `background_sigma` and `background_sigma_source` document the background treatment; the noise model is conditional, not a full covariance or detector response model.

Run the [offline synthetic-field example](../examples/synthetic_field.py) to check the installed API without observational files. The observed-field validation and scientific limitations are in [validation.md](validation.md); repository-only research protocols are in [research_workflow.md](research_workflow.md).
