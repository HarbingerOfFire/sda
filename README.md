# Star Detection Algorithm (SDA)

SDA is an experimental Python library for stellar detection and raw-image
PSF photometry. It independently computes Gabor and FFT candidates, then
uses the validated FFT gate-1 selection and circular Moffat raw-image fits
with a conditional aperture-flux SNR threshold of 3.

## Install

Python 3.10 or newer. From a local repository checkout:

```sh
python -m pip install .
python -m pip install ".[fits]"     # optional FITS support
```

The distribution is `pmd-sda` (version 0.1.0), imported as `sda`.
It is not published to a public package registry. NumPy and SciPy are the
only required runtime dependencies; Astropy is optional. The wheel contains
only the `sda` package, not reference data or research workflows.

## Detect stars

```python
from sda import detect_fits, detect_stars

result = detect_fits("image.fits")  # first 2D HDU, or specify hdu="SCI"
# result = detect_stars(image)    # finite real 2D NumPy counts array

print(len(result.stars))
print(result.positions)          # (N, 2), zero-based (x=column, y=row)
for star in result.stars:
    print(star.x, star.y, star.fwhm_px, star.aperture_flux_counts)

catalog = result.to_rows()       # plain dictionaries
model = result.reconstruct()    # stars + estimated sky
stellar = result.reconstruct(include_background=False)
```

Detection is offline, does not modify input pixels, and does not require
Gaia, WCS, calibration files or diagnostics. FITS exposure metadata is
optional; explicitly rate-valued units are rejected. Array inputs and FITS
with no declared units must represent integrated image counts.

## Configure or calibrate

```python
from sda import DetectionConfig, PhotometricCalibration, detect_fits

config = DetectionConfig(minimum_snr=3, background_sigma=13.423392411674794)
# Example calibration for the archived 30-second reference image only.
calibration = PhotometricCalibration(
    exposure_seconds=30.0,
    zero_point=20.818984791870342,
    zero_point_random_error_mag=0.0024449013327880664,
    aperture_radius_pixels=4.0,
)
result = detect_fits("ref/ref.fits", config=config, calibration=calibration)
```

- `result.stars`: selected quality catalog; `result.models`: all numerical
  raw fits; `result.fit_attempts`: successes/rejections and diagnostics;
  `result.proposals`: gate-1 lineage.
- `result.gabor_candidates` and `result.fft_candidates` expose the
  independent candidate positions. Gabor support is recorded per star,
  not required for selection.
- `DetectionConfig(minimum_snr=None)` selects all numerical fits;
  `to_rows(include_all=True)` and `reconstruct(include_all=True)`
  explicitly use all models.
- If background sigma is unspecified, SDA estimates it from unmasked
  background residuals. The reference regression uses its measured sigma.
- Without a measured zero point, magnitude fields are `None`; an exposure
  alone supplies counts/second. Flux uncertainties are conditional on
  background-only covariance and do not include all systematic effects.

## Reproduce the science

Install the research extra and run from the repository root:

```sh
python -m pip install ".[research]"
python -m unittest discover -s tests -v
python -m research.verify_library --input ref/ref.fits --detections diagnostics/pr6_detection --calibration diagnostics/pr5_calibration/calibration.json --pr10 diagnostics/pr10_raw --pr11 diagnostics/pr11_injection --output diagnostics/pr13_library
```

The regression verifies source fingerprints, ordered candidates and
raw-fit attempts, photometry, quality flags, selected IDs and rendered
stellar flux. Expected archived reference counts: **4,072 Gabor, 4,415 FFT,
3,997 gate-1, 3,498 numerical raw models, 3,303 selected**.

Historical commands now run as modules; e.g. `python -m research.detect`
for the original intersection baseline, and
`python -m research.injection_recovery` for PR11 validation.
See [research protocols](docs/research_workflow.md) for all arguments and
archived workflows, and [validation evidence](docs/validation.md) for the
scientific results and limitations.

## Layout

- `sda/`: installable detection, fitting, photometry and reconstruction.
- `research/`: repository-only calibration, legacy baselines, Gaia,
  benchmarks and validation tools (not installed in the wheel).
- `tests/`: regression and public API tests.
- `docs/`: experimental results and reproducibility protocols.
- `ref/`, `test/`, `recon/`, `zp/`: unchanged research data.

This is a reproducible single-field research baseline, not a validated
survey pipeline. Crowding, unavailable gain/saturation, conditional
uncertainty coverage, and independent-field generalization remain
limitations. No release license or registry publication is established.
