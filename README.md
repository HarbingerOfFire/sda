# Star Detection Algorithm (SDA)

Research prototype for detecting stellar candidates from FITS imagery using independent **Gabor-response** and **FFT-domain PSF matched-filter** approaches, followed by candidate agreement and Moffat PSF fitting.

## Workflow map

| Task | Entry point | Input | Output |
| --- | --- | --- | --- |
| Detect candidates | `detect.py` | `ref/ref.fits` | Gabor, FFT, matched and fitted star counts; diagnostic plot |
| Construct synthetic Gaia field | `gaia_recon.py` | `ref/ref.fits`, catalog query | `recon/` catalog, synthetic FITS and figures |
| Derive photometric zero point | `zero_point.py` | `ref/ref.fits` and Gaia DR3 | `zp/` calibration CSV and plots |
| Estimate threshold-limited magnitude | `sig_lim.py` | `ref/ref.fits`, zero point, noise model | SNR/magnitude table |

Supporting modules: `kernel.py` (Gabor and PSF models), `psf_fit.py` (profile fitting), `gradient_median.py` (gradient preprocessing), and `util.py` (FITS and robust statistics).

Data directories `ref/` and `test/` contain reference/test images. `recon/` and `zp/` currently hold checked-in outputs. This PR does **not** move or delete these files, rename modules, change detection thresholds, or claim new experimental results.

## Install and run

From the repository root, with Python 3 and the libraries in `requirements.txt` installed:

```sh
python detect.py
python zero_point.py
python sig_lim.py
python gaia_recon.py
```

Run commands separately; these are scripts with hardcoded settings, not a unified pipeline. Gaia-related scripts require network access and usable FITS celestial WCS. Start with `python detect.py` to review the existing detection methods. Running all scripts is **not** necessary for the initial detection benchmark.

## Scientific cautions and next experiments

- `detect.py` computes Gabor and FFT candidates separately, then **requires a match** for the final list. Report the two independent counts as well as the intersection; do not interpret the intersection as total stars visible.
- It currently performs FFT matched filtering on the gradient-preprocessed image, not on unmodified raw photometric flux. Treat its detection amplitudes as filter responses, not directly as calibrated flux.
- The photometric zero point is based on `flux / EXPTIME`, whereas the limiting-magnitude helper treats input flux in ADU. Verify matching units and exposure normalization before interpreting the expected catalog count.
- `sig_lim.py` contains provisional constants for zero point, SNR threshold and effective PSF area. Its magnitude limit is an analytic approximation, not a measured completeness function.
- Use a conventional baseline such as DAOStarFinder and injection/recovery experiments to measure completeness, purity, centroid error, and sensitivity to crowded fields.
- Synthetic Gaia field reconstruction uses a simplified PSF model and requires assumptions about catalog depth, photometric transformation and noise. Do not treat it as independent proof of observed detectable-star counts.

The repository is a research prototype, not a validated astronomical survey pipeline.
