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

## Modular detection diagnostics

Run from the repository root:

```sh
python detect.py --no-show --output diagnostics/baseline
python detect.py --no-show --edge-margin 8 --output diagnostics/edge8
```

Default thresholds and matching/fitting order are preserved. The edge margin filters both candidate lists before matching; zero disables this experiment. It does not guarantee that fitted centroids remain inside the margin. Use distinct output directories to avoid overwriting runs.

Each run writes Gabor, FFT, matched, fitted and final CSV catalogs (zero-based x/y pixel coordinates), four overlays, and run.json containing configuration, counts and computational stage timings. Fitted amplitudes refer to the preprocessed image, not calibrated photometry. Computational runtime excludes CSV/plot generation and interactive viewing.

Reference regression counts from the prior execution: Gabor 4072, FFT 4415, matched 1746, final 1334. These are provisional counts for the same input and environment, not ground truth. Compare the default run first; only then compare edge-margin experiments. No photometric calibration changes are included.

## Candidate-matching optimization and fit diagnostics

The default matcher uses a SciPy cKDTree spatial index, followed by the
original inclusive Euclidean radius test. It retains the Gabor coordinates
and order (including duplicates); multiple Gabor candidates may match the
same FFT candidate. Use `--matching-method brute-force` to run the original
nested comparison with the same downstream fitting and exports. The edge
margin remains zero by default; the detection thresholds, Moffat guesses,
bounds, fit budget and deduplication rules are unchanged.

```sh
python -m unittest discover -s tests -v
python detect.py --no-show --output diagnostics/pr3_baseline
python detect.py --no-show --edge-margin 8 --output diagnostics/pr3_edge8
python benchmark_matching.py diagnostics/baseline --repeats 3
python benchmark_matching.py diagnostics/edge8 --repeats 3
```

Use the previous PR #2 output directories for the benchmark commands. The
benchmark replays the saved Gabor/FFT CSVs with both matchers, checks the
entire ordered matched-coordinate list against `matched.csv`, and reports
each matching-only timing and its median. This avoids rerunning FITS
preprocessing, fitting or plots. To compare full pipeline timings with the
same instrumented fitter, also run:

```sh
python detect.py --no-show --matching-method brute-force --output diagnostics/pr3_brute
```

Expected full-pipeline regression counts on the original reference image
and environment:

| Configuration | Gabor | FFT | Matched | Fitted | Final |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 4072 | 4415 | 1746 | 1743 | 1334 |
| Edge margin 8 | 3544 | 3860 | 1683 | 1683 | 1282 |

Check the ordered matched/fitted/final catalogs against PR #2 (not just
counts). On the same input and software environment they should be
numerically identical; investigate differences before merging. Compare
matching-only timings separately from whole-pipeline timings. Rerun
benchmarks if timing variability is material.

All runs additionally write `fit_diagnostics.csv` (one row per matched
candidate in matching order, including failures). Its zero-based
`candidate_index` identifies the row of `matched.csv` excluding the header.
It records input pixel coordinates, elapsed fit-call seconds, status,
SciPy termination code (`ier`), solver-reported function evaluations
(`nfev`), covariance finiteness and termination/error message.
Failed attempts have blank fields when SciPy did not return those
measurements. A successful numerical termination or finite covariance is
not a validated stellar detection or a calibrated uncertainty. No fit
rejection rules were added. SciPy 1.9 or newer is required for the optional
full fit output.

The existing `run.json` records the matching method and NumPy/SciPy
versions, and adds a fit summary with status counts, median, 95th-percentile
and maximum attempt duration, and count of returned nonfinite covariances.
Existing star catalogs and overlay formats are unchanged.

## PSF evaluation-budget experiment

The PR #3 diagnostics for the reference field showed three baseline fits at
input y=3 pixels reaching the solver evaluation limit. They consumed about
8.30 seconds (41.8% of summed per-attempt fitting time); the largest
successful solver-reported `nfev` was 232. Edge margin 8 excluded these
failures, but also changed the set of detections. These observations motivate
a controlled budget experiment, not a new default or a scientific edge mask.

The new `--fit-max-nfev` flag sets the bounded Moffat solver's per-candidate
evaluation limit. Its default remains 10000; other solver settings, candidate
thresholds, edge margin, fitted tuple and deduplication remain unchanged.
The evaluation limit is not a wall-clock timeout. A lower budget may prevent
legitimate sources from converging.

Run from the repository root:

```sh
python -m unittest discover -s tests -v
python detect.py --no-show --fit-max-nfev 10000 --output diagnostics/pr4_10000
python detect.py --no-show --fit-max-nfev 1000 --output diagnostics/pr4_1000
python detect.py --no-show --fit-max-nfev 500 --output diagnostics/pr4_500
python detect.py --no-show --fit-max-nfev 250 --output diagnostics/pr4_250
python compare_fit_budgets.py diagnostics/pr4_10000 diagnostics/pr4_1000 diagnostics/pr4_500 diagnostics/pr4_250
```

Use the same FITS input, software versions and configuration except the
budget and output directory. First compare the new 10000 control against
the saved PR #3 baseline if available:

```sh
python compare_fit_budgets.py diagnostics/pr3_baseline diagnostics/pr4_10000
```

The baseline reference counts remain 4072 Gabor, 4415 FFT, 1746 matched,
1743 fitted and 1334 final. The comparator requires identical ordered CSV
rows and successful-candidate indices, and checks fit status, termination
and covariance flags; it also reports fit time, total compute time,
failed-fit duration and maximum successful `nfev`. It exits nonzero if
differences are found, even when catalog counts agree. Old PR #3 runs did
not record the budget; their limit is treated as 10000. The new budget is
recorded in the `run.json` configuration. Fit summary fields additionally
report failed-attempt duration and maximum successful `nfev`.

After comparing the baseline runs, repeat a promising budget over the
edge-margin-8 configuration (with its own 10000 control) and additional
images before considering any default change. Repeat timings when needed;
single-run timing differences are not controlled performance estimates.
Finite covariances and numerical termination are not scientific accuracy
or completeness measurements.
