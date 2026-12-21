# Star Detection Algorithm (SDA)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25373095.svg)](https://doi.org/10.5281/zenodo.25373095)

SDA is an experimental Python library for stellar detection and raw-image
PSF photometry. It independently computes Gabor and FFT candidates, then
uses the validated FFT gate-1 selection and circular Moffat raw-image fits
with a conditional aperture-flux SNR threshold of 3.

## Install

Python 3.10 or newer. Install the published stable wheel directly:

```sh
python -m pip install https://github.com/HarbingerOfFire/sda/releases/download/2026.12.18.stable/pmd_sda-2026.12.18-py3-none-any.whl
```

From a local repository checkout:

```sh
python -m pip install .
python -m pip install ".[fits]"     # optional FITS support
```

The distribution is `pmd-sda` (version 2026.12.18), imported as `sda`.
The first [stable Git release](https://github.com/HarbingerOfFire/sda/releases/tag/2026.12.18.stable) is `2026.12.18.stable` (December 18, 2026).
It is not published to a public package registry. NumPy and SciPy are the
only required runtime dependencies; Astropy is optional. The wheel contains
only the `sda` package and distribution metadata, not reference data or research workflows.

## Versioning

SDA uses calendar release tags in the form `YYYY.MM.DD.<channel>`, based
on the actual release date in the maintainer's local time zone.
For example, the stable tag `2026.12.18.stable` maps to Python distribution
version `2026.12.18`. The stable suffix is omitted in package metadata
because it is not a PEP 440 version suffix; Git tags retain the full date
and channel. For example, a future January 9 release has tag
`2027.01.09.stable` and normalized package version `2027.1.9`.

```python
import sda

print(sda.__release_tag__)  # 2026.12.18.stable
print(sda.__version__)      # 2026.12.18
```

Pin an installation to that exact release:

```sh
python -m pip install "pmd-sda @ git+https://github.com/HarbingerOfFire/sda.git@2026.12.18.stable"
```

## License and academic citation

SDA source code and associated software documentation are available under the
[MIT License](LICENSE). Use, modification and redistribution, including
commercial use, are permitted subject to the license's notice-retention
condition. The license does not grant additional rights to observational
FITS files, reference catalogs or third-party data; those retain their
respective rights and terms.

**Please cite SDA whenever it contributes to academic research, publications,
presentations or theses.** Include the exact release tag or commit used,
and use the repository's [citation metadata](CITATION.cff). This is a
scholarly attribution request, not an additional legal restriction on the
MIT license. The permanent software archive for `2026.12.18.stable` is
[Zenodo DOI 10.5281/zenodo.25373095](https://doi.org/10.5281/zenodo.25373095). Please cite this version-specific software DOI when using
this release. A software-paper citation may be added when published.

```bibtex
@software{syfrett_sda_2026,
  author  = {Syfrett, Malachi},
  title   = {Star Detection Algorithm (SDA)},
  year    = {2026},
  version = {2026.12.18.stable},
  doi     = {10.5281/zenodo.25373095},
  url     = {https://doi.org/10.5281/zenodo.25373095}
}
```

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
python -m research.verify_library --input ref/ref.fits --detections diagnostics/pr6_detection --calibration diagnostics/pr5_calibration/calibration.json --pr10 diagnostics/pr10_raw --pr11 diagnostics/pr11_injection --output diagnostics/release_2026_12_18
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

## Documentation and publication

- [Public API reference](docs/api.md) and [offline synthetic-field example](examples/synthetic_field.py).
- [Contributing and support](CONTRIBUTING.md); run the synthetic example and tests before proposing changes.
- [JOSS software-paper draft](paper/paper.md) and [readiness checklist](docs/joss_readiness.md). The paper is in preparation; no journal submission or acceptance is implied.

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
limitations. The software is released and cited via Zenodo; a software paper and separate
technical report are in preparation. It is not published to a package registry.
