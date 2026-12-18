# Star Detection Algorithm (SDA)

Research prototype for detecting stellar candidates from FITS imagery using independent **Gabor-response** and **FFT-domain PSF matched-filter** approaches, followed by candidate agreement and Moffat PSF fitting.

## Installable Python library (PR12)

SDA now exposes an offline Python API. Install from a local checkout using
Python 3.10 or newer:

```sh
python -m pip install .
```

For FITS support (Astropy is optional), use:

```sh
python -m pip install ".[fits]"
```

For the historical research scripts, install `".[research]"` or the existing
`requirements.txt`. The distribution name is **pmd-sda**, import name
**sda**, and the proposed initial version is **0.1.0**. This builds a normal
wheel; no public package registry release or licensing claim is made by
this PR. The original FITS files, Gaia catalogs, diagnostics, tests and
research scripts are not bundled in the wheel.

### Basic API

```python
from sda import detect_stars

# image is a finite 2D NumPy array of integrated image counts.
result = detect_stars(image)

print(len(result.stars))
print(result.positions)  # N x 2, zero-based x (column), y (row)
for star in result.stars:
    print(star.x, star.y, star.fwhm_px, star.aperture_flux_counts)

model_image = result.reconstruct()
stellar_only = result.reconstruct(include_background=False)
catalog = result.to_rows()  # plain dictionaries, suitable for a DataFrame
```

For FITS files:

```python
from sda import detect_fits

result = detect_fits("ref/ref.fits")
# Optionally select an HDU: detect_fits("image.fits", hdu="SCI")
```

SDA defaults to the first 2D image HDU, validates integrated-count units
where documented, and uses a positive saturation header level if available.
Exposure metadata is optional. No catalog lookup, file exports, plots or
network access happen during detection. Missing calibration is **not** a
reason to reject an otherwise significant flux detection.

### Configuration and calibrated photometry

```python
from sda import DetectionConfig, PhotometricCalibration, detect_fits

# Reference-field settings measured in PR5/PR11; these are not generic
# calibration constants for other images.
config = DetectionConfig(background_sigma=13.423392411674794)
calibration = PhotometricCalibration(
    exposure_seconds=30.0,
    zero_point=20.818984791870342,
    zero_point_random_error_mag=0.0024449013327880664,
    aperture_radius_pixels=4.0,
)
result = detect_fits("ref/ref.fits", config=config, calibration=calibration)
for star in result.stars:
    print(star.v_model, star.v_error_conditional, star.conditional_snr)
```

- Default selection: the validated FFT-only candidate pipeline, original
  legacy fits/deduplication, 1-pixel centroid gate, independent raw-image
  circular Moffat fits, and conditional aperture-flux SNR >= 3. The
  independent Gabor and FFT proposals remain available as
  `result.gabor_candidates` and `result.fft_candidates` and Gabor support is
  recorded per raw star; Gabor agreement is not a mandatory gate.
- `result.stars` contains quality-selected `Star` records; `result.models`
  contains every numerically accepted raw model, including low-significance
  or incomplete-aperture cases. `result.fit_attempts` includes rejected
  proposals (with status and diagnostic metadata); `result.proposals`
  preserves candidate lineage. All catalog positions are zero-based.
- `DetectionConfig(minimum_snr=None)` exposes all numerical models as
  stars. `result.to_rows(include_all=True)` and
  `result.reconstruct(include_all=True)` intentionally use every numerical
  model rather than the quality-selected subset.
- Unless explicitly set, noise sigma is estimated via MAD of the
  unmasked original-image background residual. The archived reference
  experiment used the explicitly supplied PR5 sigma. Detection accepts only
  finite, real, 2D numeric arrays; it does not silently mask NaNs, debias
  rate-valued images, or mutate input data. A degenerate estimated noise
  level with candidates requires an explicit positive sigma.
- An exposure alone provides rate measurements; a zero point, its random
  uncertainty and matching aperture are needed for V magnitudes. Without
  calibration, magnitude fields are `None`. Flux uncertainty is conditional
  on the background-only covariance, not a complete detector noise model.
  Reconstruction sums the finite raw-image PSFs and optionally adds sky once;
  it does not add local fitting offsets or perform joint deblending.

### Reproduce the archived reference result

With PR6, PR10, PR11 diagnostics and original reference FITS files available:

```sh
python -m unittest discover -s tests -v
python verify_library.py --input ref/ref.fits --detections diagnostics/pr6_detection --calibration diagnostics/pr5_calibration/calibration.json --pr10 diagnostics/pr10_raw --pr11 diagnostics/pr11_injection --output diagnostics/pr12_library
```

The owner regression checks source fingerprints, ordered Gabor/FFT positions,
raw-fit attempts, raw-model parameters and photometry, PR11 quality flags,
selected candidate IDs, and all-model rendered flux. Expected counts for
this particular archived FITS: 4,072 Gabor proposals, 4,415 FFT proposals,
3,997 gate-1 proposals, 3,498 numerical raw models, and **3,303 selected
stars** (conditional SNR >= 3). An independent field is still needed
before claiming universal detection performance.

See [the validation record](docs/validation.md) for the experimental
evidence and limits on publication claims.

### Project layout

- `sda/`: installable offline detector, PSF models, array preprocessing,
  candidate lineage, conditional photometry and public API.
- Root research commands: historical benchmark, photometric calibration,
  Gaia, and validation workflows, kept at their prior paths for
  reproducibility. The numerical algorithms live in the package; legacy
  module imports are compatibility aliases, and historical PR11 validation
  calls the same pipeline as the new public API.
- `tests/`: legacy regression tests and package/API tests.
- `ref/`, `test/`, `recon/`, `zp/`: existing research data and outputs,
  excluded from the installable distribution.

The following sections document the historical experimental workflow;
`detect.py` remains the original intersection baseline for comparison,
not the new API default.

## Workflow map

| Task | Entry point | Input | Output |
| --- | --- | --- | --- |
| Detect candidates | `detect.py` | `ref/ref.fits` | Gabor, FFT, matched and fitted star counts; diagnostic plot |
| Construct synthetic Gaia field | `gaia_recon.py` | `ref/ref.fits`, catalog query | `recon/` catalog, synthetic FITS and figures |
| Derive photometric zero point | `zero_point.py` | `ref/ref.fits` and Gaia DR3 | Calibration CSV, JSON and plots |
| Estimate threshold-limited magnitude | `sig_lim.py` | FITS, calibration JSON or audited legacy CSV, noise model | SNR/magnitude table and limits.json |
| Count eligible catalog stars | `expected_stars.py` | FITS WCS, limits.json, Gaia DR3 | Projected Gaia CSV and expected_stars.json |

Supporting modules: `kernel.py` (Gabor and PSF models), `psf_fit.py` (profile fitting), `gradient_median.py` (gradient preprocessing), and `util.py` (FITS and robust statistics).

Data directories `ref/` and `test/` contain reference/test images. `recon/` and `zp/` currently hold checked-in outputs. This PR does **not** move or delete these files, rename modules, change detection thresholds, or claim new experimental results.

## Install and run

From the repository root, with Python 3 and the libraries in `requirements.txt` installed:

```sh
python detect.py
python zero_point.py
python sig_lim.py
python expected_stars.py
python gaia_recon.py
```

Run commands separately. For the calibrated catalog-count workflow, run zero_point.py, then sig_lim.py, then expected_stars.py. Gaia-related scripts require network access and usable FITS celestial WCS. Start with `python detect.py` to review the existing detection methods. Running all scripts is **not** necessary for the initial detection benchmark.

## Scientific cautions and next experiments

- `detect.py` computes Gabor and FFT candidates separately, then **requires a match** for the final list. Report the two independent counts as well as the intersection; do not interpret the intersection as total stars visible.
- It currently performs FFT matched filtering on the gradient-preprocessed image, not on unmodified raw photometric flux. Treat its detection amplitudes as filter responses, not directly as calibrated flux.
- The photometric zero point and limiting magnitude both use aperture flux divided by exposure seconds. The default aperture-noise model is an analytic approximation, not a measured completeness function. Explicitly rate-valued images are rejected; a missing BUNIT still requires the integrated-count assumption.
- The original synthetic reconstruction remains a separate legacy workflow with its original color transformation and magnitude cutoff; use `expected_stars.py` for the consistent calibrated population count.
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

## Photon-count normalization and catalog population (PR #5)

The calibration is defined on background-subtracted aperture counts per
second, not total integrated counts. The limiting-flux model uses

```text
sigma_F = sigma_background * sqrt(A_noise)
F_limit = SNR * sigma_F
V_limit = ZP - 2.5 * log10(F_limit / exposure_seconds)
```

Here the background sigma is global, sigma-clipped on the raw image.
The default effective noise area is the geometric area of the same
aperture used for the zero point (radius 4 px, area about 50.27 px).
This assumes independent pixel noise. An alternative effective noise area
can be supplied for the **same aperture-flux scale**; do not silently
substitute a total-PSF flux convention. The default selected SNR is now 5
(rather than the old exploratory SNR 1); the full table includes both.

### Fast offline validation with the existing calibration CSV

```sh
python -m unittest discover -s tests -v
python sig_lim.py --calibration-csv zp/jc_v_calibration_stars.csv --snr 5 --output diagnostics/pr5_legacy
```

The saved calibration CSV has 809 selected standards; its algebra agrees
with the counts/s convention at 30 seconds, with median ZP 20.81898479 mag.
The seeded bootstrap standard deviation of the median is about 0.002445 mag
(scatter among standards about 0.04705 mag). The legacy CSV option checks
the flux, instrumental magnitude, color conversion and individual ZP
identities against the current image exposure. Its image identity and
aperture radius cannot be recovered from that CSV alone; it is an explicit
provisional reuse, assuming the existing 4 px aperture unless overridden.

### Fresh calibration, then expected catalog population

```sh
python zero_point.py --output diagnostics/pr5_calibration
python sig_lim.py --calibration diagnostics/pr5_calibration/calibration.json --snr 5 --output diagnostics/pr5_limits
python expected_stars.py --limits diagnostics/pr5_limits/limits.json --output diagnostics/pr5_expected
```

The fresh zero point writes the previous plots/CSV plus calibration.json,
including the actual FITS SHA-256 fingerprint, aperture, exposure, flux
convention, and bootstrap median random uncertainty. It no longer falls
back to 1 second when exposure metadata are missing. Use an explicit
`--exposure-seconds` on both calibration and limit commands if necessary.
Default outputs are under diagnostics rather than overwriting the
checked-in zp files. The median model is used, not the fitted color-term
model.

The limiting-magnitude script writes limits.json, including counts and
counts/s, all SNR thresholds and propagated **conditional** magnitude
uncertainty. The bootstrap resamples already-selected standards; it does
not capture standard selection or shared systematics. Optional
`--background-sigma-error`, `--noise-area-error` and
`--systematic-mag-error` include independent user-supplied uncertainty
components. Missing terms are identified, not claimed to be zero.
Source Poisson noise, background-annulus uncertainty, correlated noise,
spatial noise variations and passband/transformation systematics are not
modeled by the simple background-only formula. The SNR value is not a
calibrated effective threshold for the Gabor/FFT detector.

The catalog workflow requires an online Gaia DR3 query and celestial WCS.
It queries the enclosing sky region to a conservative G ceiling:
V_limit + conditional error + `--g-padding` (default 1 mag).
The existing V polynomial gives V > G throughout the allowed BP-RP
range [0,3], so this ceiling retains all eligible sources at the
central and faint V limits. An independent SELECT COUNT(*) query with
the identical WHERE clause must agree with the number of rows retrieved,
before any projection or photometric cuts. A result that is silently
truncated by a server cap is rejected even if ADQL TOP was larger.
The code then projects and selects the actual image footprint
(optionally `--edge-margin 8`). It uses the same
existing Johnson V conversion as zero_point.py, and the calibration's
BP-RP range [0,3]. It reports eligible counts at V_limit and its conditional
plus/minus magnitude shifts, together with exclusions for missing colors
or colors outside that range within the retrieved G range. Both queries
and the projected CSV are saved for
reproducibility. A count sensitivity interval is not a statistical
confidence interval or a prediction that every source is detectable.
Gaia incompleteness, saturation, blends, proper motion/epoch differences
and uncertain magnitude transformations remain limitations.

For an apples-to-apples diagnostic of the previous provisional 23.2 px
noise area and SNR 1, explicitly set `--noise-area 23.2 --snr 1` with a
verified calibration. For 30 seconds the exposure correction alone is
+3.692803 mag relative to treating integrated counts as counts/s. Do not
reuse the old truncated synthetic catalog at V=16.2925 as a complete
population at a deeper corrected limiting magnitude.

Before considering scientific comparisons, check the calibration output,
limit table and Gaia population counts. Injection/recovery and coordinate
crossmatching are separate next experiments.

If rerunning an earlier count, specify a new output directory to retain
the old diagnostics. For example:

```sh
python expected_stars.py --limits diagnostics/pr5_limits/limits.json --output diagnostics/pr5_expected_verified
```

The reported expected and retrieved row counts must match. The initial
uncut reference query returned exactly 50000 rows despite TOP 50001;
its catalog count is provisional until the count-verified query succeeds.

## Saved-catalog SDA–Gaia crossmatching (PR #6)

Compare the independent Gabor and FFT candidate lists, their intersection,
the fitted list, and the final deduplicated list against the **count-verified**
Gaia footprint from PR #5. This analysis uses zero-based (x, y) pixel
coordinates. It makes no changes to detection, fitting, or calibration.

Each stage is matched independently against **all** sources in the
retrieved Gaia footprint (including fainter and color-ineligible sources).
A sparse assignment maximizes the number of one-to-one associations, then
minimizes total Euclidean separation, subject to an inclusive radius.
There is no many-to-one reuse or greedy assignment. Equally optimal or
ambiguous matches do not establish the physical counterpart.

The initial radius is 2 pixels; the default sensitivity sweep is 0.5,
1, 1.5, 2 and 3 px. Change these with `--radius` and `--radii`; the primary
radius is always included in the sweep. The comparison clips both sides
to the same footprint using the larger recorded edge margin, or a
larger explicit `--edge-margin`. Sources whose fitted centroids leave
that common footprint are excluded and counted.

### Replay existing catalogs without rerunning the detector

```sh
python -m unittest discover -s tests -v
python crossmatch.py --detections diagnostics/pr4_500 --gaia diagnostics/pr5_expected_verified --limits diagnostics/pr5_limits/limits.json --allow-legacy-detections --output diagnostics/pr6_baseline
python crossmatch.py --detections diagnostics/pr3_edge8 --gaia diagnostics/pr5_expected_verified --limits diagnostics/pr5_limits/limits.json --allow-legacy-detections --output diagnostics/pr6_edge8
```

Use the actual locations of the saved runs; use a new output directory
for every analysis. The legacy flag explicitly assumes the detection
catalog was produced from the same FITS image at the recorded path,
since old detection run.json files did not include a FITS fingerprint.
The script checks the Gaia query count, magnitude limits, catalog
row counts, source IDs and footprint, and cross-checks the Gaia and
calibration fingerprints. It cannot establish historical detector
image identity from its path alone.

### Provenance-verified reference rerun

New detect.py runs record the FITS SHA-256 and image shape without
changing the detector or including hashing in computational timing.
For a stronger scientific comparison, rerun the known-equivalent
500-evaluation configuration and crossmatch without the legacy flag:

```sh
python detect.py --no-show --fit-max-nfev 500 --output diagnostics/pr6_detection
python crossmatch.py --detections diagnostics/pr6_detection --gaia diagnostics/pr5_expected_verified --limits diagnostics/pr5_limits/limits.json --output diagnostics/pr6_verified
```

Expect 4072 Gabor, 4415 FFT, 1746 matched, 1743 fitted, and 1334 final
detections on the original reference image, with the same ordered
catalogs as PR #4. No detector threshold or default budget changed.

### Outputs and interpretation

- `stage_summary.csv` and `radius_sweep.csv`: association counts, eligible
  bright-reference recovery counts, candidate ambiguity, separation
  percentiles and signed median x/y offsets.
- `crossmatch.json`: input catalog hashes, image provenance, common
  footprint, radius settings, magnitude limits and stage summaries.
- Each stage subdirectory contains `matches.csv`, `unmatched_detections.csv`,
  `unmatched_gaia.csv`, and `recovery_by_magnitude.csv` in one-magnitude
  bins up to the selected bright-reference limit. Gaia source IDs remain
  integer strings; detection indices are original zero-based CSV row indices.

Association fraction = matched detections / all in-footprint detections.
Bright catalog recovery = matched eligible sources at or above the
brightness threshold (V <= limit) / all eligible bright Gaia sources.
A detection associated with a fainter or color-ineligible Gaia source is
reported separately, not counted as a recovered bright reference. The
assignment is recomputed at each radius. Recovery is additionally
reported at the brighter/fainter conditional limiting-magnitude bounds
using the same assignments. Undefined fractions for empty denominators
are blank/null, not zero.

Observed reference replay at 2 px (historical FITS identity assumed):

| Stage | Detections | Gaia associations | Bright-source associations | Bright denominator |
|---|---:|---:|---:|---:|
| Gabor | 4072 | 1370 | 1312 | 4224 |
| FFT | 4415 | 3408 | 3178 | 4224 |
| Matched | 1746 | 1264 | 1236 | 4224 |
| Fitted | 1743 | 1268 | 1240 | 4224 |
| Final | 1334 | 1236 | 1215 | 4224 |

This is **not ground-truth completeness or purity**. Catalog incompleteness,
proper motions/epoch differences, chance and ambiguous associations,
blending, saturation, spatial noise and the provisional magnitude model
all affect the association metrics. In particular, the median signed
offset is diagnostic only: no shifts are fitted or applied here.
Injection/recovery, a chance-match control, WCS/epoch validation and
additional fields are later steps. Do not choose a match radius solely
to maximize the association fraction.

## Offline astrometric diagnostics (PR #7)

Use the saved **provenance-verified** PR #6 run, PR #5 calibration CSV/JSON,
Gaia footprint and limiting-magnitude JSON. No FITS reread or Gaia query is
needed. The audit rejects mismatched FITS hashes, calibration CSV hashes,
detection catalog/run hashes, mismatched limits and non-reproducible PR #6
association identities. Keep the original input files; do not resave the CSVs.

```sh
python -m unittest discover -s tests -v
python astrometry.py --detections diagnostics/pr6_detection --gaia diagnostics/pr5_expected_verified --limits diagnostics/pr5_limits/limits.json --calibration diagnostics/pr5_calibration --crossmatch diagnostics/pr6_verified --output diagnostics/pr7_audit
```

The audit distinguishes two comparisons: raw-image DAOStarFinder centroids
from the photometric calibration versus Gaia WCS pixels, and SDA centroid
positions versus those raw centroids for shared Gaia source IDs. The selected
photometric standards are **not independent astrometric ground truth**:
they were already quality-selected and Gaia-matched. Examine the quadrant
summaries for possible WCS spatial structure; a translation cannot diagnose
a distortion, epoch mismatch, or coordinate-convention error by itself.

- `anchor_residuals.csv`: one row per shared source/stage (including raw DAO);
  signed detection-minus-Gaia and detection-minus-raw offsets, association
  ambiguity and split. `residual_summary.csv` aggregates median signed offsets,
  median and 90th percentile radial separations. `spatial_residuals.csv` uses
  four fixed image quadrants.
- `offset_validation.csv`: all common calibration IDs are split once by seed
  (default 851) into training and held-out sets. SDA fits a median translation
  using only training anchors with mutually unique PR #6 radius neighbors;
  raw DAO uses its already-selected common standards. The held-out residuals
  use fixed, originally matched source pairs. At least 10 usable anchors in
  each subset are required; otherwise translation and validation are blank.
  The translation is the negative training median bias. The
  `train_bias_*` columns give componentwise 95% bootstrap intervals for the
  *bias*, not the signed translation. Positive paired improvement means
  smaller separation; its 95% interval resamples both subsets independently
  and refits the translation (default 2000 repeats).
- `offset_rematch.csv`: exploratory one-to-one association before/after
  applying a training-only translation, with the same kept detections and
  Gaia denominator in each comparison. Detections crossing the original
  footprint under translation are removed from both arms. Report recovery
  for all sources and for all held-out calibration IDs, including those
  previously unmatched. This is not a new default benchmark or a full
  independent validation of the WCS.
- `chance_controls.csv`, `chance_summary.csv`: compare the unshifted catalog
  with 16 fixed displacements in eight directions at 10 and 20 times the
  existing radius (20 and 40 px at 2 px). Wrap within the common rectangular
  footprint to preserve source counts and photometry. The range and median
  describe these correlated controls, not a calibrated false-positive rate;
  wrapping introduces seams and the local density and clustering can matter.
- `source_recovery.csv` and `stage_transitions.csv`: Gaia ID-level membership
  and retained/lost/gained reference counts for all and bright subsets.
  Independent stage assignments can change identities; these transitions
  are not a reconstruction of detector-candidate lineage.
- `astrometry.json`: exact input SHA-256 fingerprints, split settings,
  image/footprint and limitations.

The bootstrap intervals are conditional on the selected stars and fixed
pairs. They do not model correlated WCS, epoch/proper-motion or selection
systematics. For a convergence check repeat the same command with
`--bootstrap-repeats 4000 --output diagnostics/pr7_audit_4000`; compare
interval endpoints rather than refitting a different seed/split.
All other outputs should be numerically unchanged. Never overwrite the
original catalogs. No threshold, radius, WCS, or detector default changes.

## Controlled candidate-selection comparison (PR #8)

Keep the existing detector and its default behavior. This separate benchmark
reuses the exact PR #6 candidate lists and original selection radius; every
arm uses the saved fit budget (500 in the verified reference run), original
preprocessed image, original Moffat fit, and existing deduplication. The
primary Gaia association radius, radius sweep, footprint and bright-reference
denominator are inherited from the verified PR #6 crossmatch. No translation
from PR #7 is applied.

| Arm | Selected seeds |
|---|---|
| intersection | Original ordered Gabor rows with at least one FFT neighbor |
| fft_only | Every FFT row, original order |
| union_all | FFT rows followed by every Gabor row; retain duplicate/overlapping seeds initially |
| fft_supplemented | FFT rows followed by Gabor rows with no FFT neighbor within the original selection radius |

The union is intentionally an unrestricted concatenation rather than a
pre-fit deduplication. The supplemented arm avoids obvious overlapping
Gabor seeds but still adds Gabor-only candidates. Stable amplitude ties in
the unchanged final deduplicator follow the seed order (FFT first for
FFT-based arms). Do not interpret the union's lower candidate association
fraction as a false-positive rate: two seeds for one star are counted twice
in its input denominator but one-to-one association can use that star once.

### Full reference-field experiment

Run from the repository root with the original diagnostic folders and FITS:

```sh
python -m unittest discover -s tests -v
python selection_benchmark.py --detections diagnostics/pr6_detection --gaia diagnostics/pr5_expected_verified --limits diagnostics/pr5_limits/limits.json --calibration diagnostics/pr5_calibration --crossmatch diagnostics/pr6_verified --input ref/ref.fits --output diagnostics/pr8_full
```

The image and the catalogs must match the original hashes. The original
intersection's seed order must match exactly. Its refitted ordered
parameters must agree with the saved fitted/final catalogs (`rtol=atol=1e-9`),
and fit attempt identities/statuses and primary-radius association pairs
must reproduce, before evaluating later arms. If a control fails, stop and
inspect the intersection outputs; do not interpret incomplete outputs as
a completed comparison. This can take several minutes because each arm is
fit independently.

For a fast offline preview (no FITS or astropy needed), replace
`--input ref/ref.fits --output diagnostics/pr8_full` with
`--prefit-only --output diagnostics/pr8_prefit`. This mode exports only
selected-stage evaluation; it does not predict final catalog performance.
The verified reference inputs give:

| Arm | Selected seeds | Associations | Bright recovered / 4224 |
|---|---:|---:|---:|
| intersection | 1746 | 1264 | 1236 |
| fft_only | 4415 | 3408 | 3178 |
| union_all | 8487 | 3583 | 3293 |
| fft_supplemented | 6741 | 3503 | 3242 |

### Outputs and comparison rules

- Each arm has `selected.csv` (original origin catalog and row index);
  full mode also writes `fit_diagnostics.csv`, `fitted.csv` and `final.csv`.
  Every successful fit and retained final row has the original selected
  candidate index. Fit failures remain in the attempt table.
- `stage_summary.csv`: counts, association/recovery proxies, centroid
  residuals and conditional bright/faint limit sensitivities; report
  evaluation-footprint exclusions separately.
- `radius_sweep.csv`, `magnitude_recovery.csv`: repeat evaluation at the
  existing radii and examine brightness dependence.
- `chance_controls.csv`, `chance_summary.csv`: identical 16 displaced Gaia
  controls from PR #7 applied independently to every evaluated arm/stage.
- `associations.csv`, `source_recovery.csv`, `source_transitions.csv`:
  matched source IDs and selected-seed identities, pairwise retained/lost/gained
  Gaia IDs relative to the control and across the stages of each strategy.
  These Gaia-ID changes compare independent assignments, not detector lineage.
- `fit_quality.csv`: success/failure counts, maximum successful evaluations
  and nonfinite covariances. Review fit failures before claiming a fixed
  budget is adequate for the extra seeds.
- `timings.csv`: selection, fitting, and deduplication times per arm; all
  exclude original candidate generation, shared preprocessing, I/O and
  evaluation. The shared preprocessing time is logged separately. These
  are single-run measurements and do not establish end-to-end speedups.
- `selection_benchmark.json`: validation status, exact input hashes,
  saved settings and limitations. It is written only after completion.

Compare the **final**, not merely selected, association fraction and bright
recovery, their sensitivity across radii/magnitude bounds, source-ID
transitions, displaced control counts and fit quality/cost. Report the
tradeoff instead of automatically choosing an arm. If the extra seeds
produce many failed or budget-limited fits, investigate those before
changing the production detector. The reference image was already inspected
and is not an independent validation field; do not claim generalizable
completeness/purity, an empirically calibrated limiting magnitude, or an
absolute false-positive rate. A further held-out field or injection/recovery
experiment is still needed before publication claims.

## FFT fit-quality and centroid refinement audit (PR #9)

The PR8 full benchmark showed that FFT-only greatly improves bright-source
recovery, but 415 bright associations disappeared between the selected and
fitted stages (90 new associations appeared). The existing Moffat fit starts
at the cutout maximum and is not constrained to remain near the seed.
This experiment asks whether large shifts are useful refinement or
potential miscentering. It does **not** change the fitter, apply an offset
to the WCS, or replace the default intersection detector.

Use the verified PR5/PR6 diagnostic directories and completed PR8 run.
The script rechecks all prior input fingerprints and the FFT-only seed
order, attempt lineage, original final deduplication, and saved PR8
selected/fitted/final primary-radius association identities.

### Position-only experiment, optionally retry the failed fits

```sh
python -m unittest discover -s tests -v
python fit_quality_benchmark.py --detections diagnostics/pr6_detection --gaia diagnostics/pr5_expected_verified --limits diagnostics/pr5_limits/limits.json --calibration diagnostics/pr5_calibration --crossmatch diagnostics/pr6_verified --pr8 diagnostics/pr8_full --input ref/ref.fits --output diagnostics/pr9_full
```

Omit `--input ref/ref.fits` and choose a different output directory for a
fast, entirely offline position-only replay. Supplying the original
fingerprinted FITS also retries only the original FFT fits that exhausted
their evaluation budget. No Gaia network query is needed.

The fixed cohort contains the original PR8 FFT-only final IDs whose seed
and fitted positions are both inside the common footprint (3997 of the
4014 reference final rows). All five position arms have exactly the same
candidate IDs, order and denominator; no new deduplication is applied.

| Position arm | Coordinates |
|---|---|
| fitted_control | Original fitted centroid |
| seed_positions | Original FFT seed |
| gate_0p5 | Fitted if displacement <= 0.5 px, otherwise seed |
| gate_1 | Fitted if displacement <= 1 px, otherwise seed |
| gate_2 | Fitted if displacement <= 2 px, otherwise seed |

The gates are simple exploratory displacement sensitivity checks, not
calibrated decision rules. They never use Gaia labels to select coordinates.
These are **position-only** catalogs: a seed fallback must not inherit a
Moffat fit's parameters or be used directly for image reconstruction.
Compare Gaia association, bright reference recovery, radius and magnitude
sensitivities, displaced controls, and the fixed raw DAO anchor pairs.
The anchors are the original unambiguous FFT seed-to-Gaia associations
with a raw DAO standard and membership in the fixed cohort. The paired
bootstrap is conditional on this previously selected sample, not an
independent astrometric truth or spatially correlated uncertainty model.
Repeat with `--bootstrap-repeats 4000` and another output directory to
check interval convergence. The proximity-based Gabor-support groups use
whole-catalog associations, not separate reassignments or a purity claim.

If the optional original FITS is supplied, retry budget-exhausted fits at
the saved budget, twice and four times that budget (500, 1000 and 2000 for
the reference field). The original failed status/message must reproduce
at the first budget. The retry arms add only converged fits to the original
fitted list, preserving seed order, then run the original deduplicator
again. Retry comparisons use the full original FFT final catalog as their
control, not the fixed position cohort. No new default budget is chosen.
A parameter stability count uses equality within rtol=atol=1e-9 for
successful retries at both higher budgets. Numerical convergence is not
physical quality.

Outputs:
- `seed_fit_diagnostics.csv`: all FFT seed identities and fit displacement,
  geometric Moffat FWHM, axis ratio, numerical outcomes, Gabor support,
  dedup retention, and saved stage association identities.
- The five position CSVs: x/y and source of centroid, not fit parameters.
- `summary.csv`, `radius_sweep.csv`, `magnitude_recovery.csv`,
  `associations.csv`, `transitions.csv`, `chance_controls.csv` and
  `chance_summary.csv`: evaluation and identity changes.
- `raw_anchor_summary.csv`: fixed-pair median and p90 separation,
  conditional 95% paired bootstrap intervals and improved/worsened/unchanged
  counts. Positive paired improvement means closer to the raw centroid.
- `support_summary.csv`: Gabor-supported versus unsupported association
  fractions conditional on each catalog's existing global assignment.
- Optional `retry_attempts.csv`, `retry_summary.csv` and retry fit catalogs:
  original exhausted seeds, statuses, evaluations, covariances, timing,
  parameters, numerical stability and separate deduplicated results.
- `fit_quality_benchmark.json`: precise input hashes, mode, cohort and
  uncertainty settings. No production configuration change.

The reference field is already inspected. A gate with more Gaia associations
is not necessarily better astrometry; fitted centroids may agree more
closely with raw calibrators even when the seed is closer to Gaia. Do not
optimize solely to Gaia matches. Confirm the preferred strategy using an
independent field or injection/recovery before publication or default changes.

## Raw-image fitting and reconstruction (PR #10)

This is a separate experimental reconstruction of the **observed** image
from the PR9 gate-1 position proposals, not the legacy Gaia synthetic field.
It verifies the original FITS fingerprint, PR5–PR9 input fingerprints and
gate-1 candidate IDs/coordinates; it does not use Gaia source IDs to fit,
select or render stars. The existing detector and legacy reconstruction
entry points remain unchanged.

```sh
python -m unittest discover -s tests -v
python raw_reconstruction.py --input ref/ref.fits --detections diagnostics/pr6_detection --gaia diagnostics/pr5_expected_verified --limits diagnostics/pr5_limits/limits.json --calibration diagnostics/pr5_calibration --crossmatch diagnostics/pr6_verified --pr8 diagnostics/pr8_full --pr9 diagnostics/pr9_full --output diagnostics/pr10_raw
```

No Gaia network query or fresh detection run is required. The expected
input is 3997 gate-1 position proposals on the reference field; accepted
raw fit counts and associations are **not** known before the full run.
Allow time for independent raw fits, aperture uncertainty calculations,
rendering and evaluation.

### Model and units

- Estimate background with 128-pixel tile medians excluding circular
  6-pixel regions around all proposals; interpolate tile values across the
  image. Use the global unmasked median when a tile lacks valid pixels.
- Fit a simple **circular Moffat** to original integrated pixel counts after
  subtracting this background, using per-source amplitude and FWHM
  (1.2–6 px), fixed beta=3, and a local residual constant. Integrate the
  model over pixels with 3×3 midpoint quadrature. Fit only finite pixels
  assigned to the nearest candidate within its clipped 15×15 stamp.
- Initialized at the PR9 gate-1 proposal, the free centroid is bounded
  +/-1 px per axis from the original FFT seed and must meet the 1-pixel
  radial guard. An invalid free fit is refitted at the proposal with
  position fixed; the same saved evaluation budget (500) applies **per
  attempt**, so fallback can consume another budget. Reject nonconvergence,
  nonpositive amplitude, width boundaries, insufficient/no core pixels,
  or pixels above a known saturation header level. Unknown saturation is
  unassessed; this is not a calibrated star/non-star filter.
- Estimate analytic infinite circular Moffat flux and the model flux in the
  **same four-pixel aperture** used by PR5. The latter sums pixel-integrated
  model counts with exact fractional circle/pixel overlap. Compare 3×3
  versus 5×5 quadrature at the saved fitted parameters. Edge-incomplete
  apertures report no calibrated magnitude. The zero point uses aperture
  counts divided by exposure seconds; never apply it to total PSF flux.
- Conditional fit covariance uses independent background-only noise
  (verified PR5 sigma), full-rank Jacobian and no active parameter bounds.
  Propagate amplitude, width and centroid covariance through the aperture
  model by finite differences; fixed-center covariance is conditional on
  that center. Add the calibrated zero-point random error in quadrature.
  Missing/invalid covariance produces a blank uncertainty. Photon noise,
  correlated pixels, saturation without a known level, blending, sky and
  fixed PSF shape systematics are not modeled.
- Sum accepted positive stellar models on clipped +/-25-pixel rendering
  stamps. Add the smooth background **once**; do not sum per-source local
  constants. Infinite analytic total flux, finite rendered flux and
  four-pixel aperture flux are separate quantities. Stamp wings and edge
  clipping remove some flux. No simultaneous deblending is attempted.

### Outputs

`diagnostics/pr10_raw/tables/` contains:

- `raw_fit_attempts.csv`: every proposal's acceptance/rejection, original
  seed/proposal, Gabor flag, neighboring distance, finite pixels, attempts,
  evaluations, residual RMS and covariance availability.
- `raw_models.csv`: accepted original-image model parameters, displacement,
  aperture and analytic total counts, rendered counts, calibrated
  magnitude and conditional flux/magnitude uncertainties when defined.
- `anchor_photometry.csv`, `anchor_summary.csv`: fixed original
  unambiguous FFT seed calibration anchors, accepted/missing measurements,
  model/reference aperture flux ratios, V residuals and raw centroid
  separation. Conditional median bootstrap intervals at 2000 and 4000 draws
  check convergence. These are comparisons against the same selected
  photometric calibration sample, not independent validation.
- `stage_summary.csv`, `radius_sweep.csv`, `associations.csv`,
  `magnitude_recovery.csv`, `transitions.csv`, `chance_controls.csv` and
  `chance_summary.csv`: three arms (all gate-1 proposals, gate-1 positions
  of accepted fit IDs, and accepted raw model positions). The accepted-ID
  comparison separates rejection effects from centroid refinement.
- `background_tiles.csv`, `residual_summary.csv`: background estimates,
  background-only versus reconstructed residual RMS, median, MAD and
  absolute p90 on identical finite pixels and common unmasked background.
- `reconstruction.png`: original, reconstructed and signed residual map on
  common display scales.
- `raw_reconstruction.json`: hashes, settings, acceptance, uncertainty
  availability, aperture quadrature sensitivity, anchor counts and caveats.

`images/` contains four original-coordinate FITS maps: `background.fits`,
`stellar.fits`, `reconstructed.fits`, and `residual.fits` (original minus
model). These are floating integrated-count maps. For review, archive just
the tables directory (including its preview) rather than the large FITS
files, while retaining the FITS locally.

### Validation scope

This is a bounded baseline, not a calibrated survey reconstruction.
Inspect the residual image, crowded/edge/saturated regions, acceptance
fraction, calibration-star flux residuals and conditional uncertainties
before adopting the model. A lower residual RMS can reflect fitted noise,
not necessarily true sources. An independent test field and/or controlled
injection/recovery is essential before publication claims. No detector
default or empirical completeness limit is changed.

## PR11: Full-pipeline injection/recovery and quality-sensitivity audit

This is an experimental validation command, **not a change to the detector or
reconstruction defaults**. It reuses the verified PR5–PR10 reference data.
Run it on the **original** FITS, not the reconstructed or residual image.

```sh
python -m unittest discover -s tests -v
python injection_recovery.py --input ref/ref.fits --detections diagnostics/pr6_detection --gaia diagnostics/pr5_expected_verified --limits diagnostics/pr5_limits/limits.json --calibration diagnostics/pr5_calibration --crossmatch diagnostics/pr6_verified --pr8 diagnostics/pr8_full --pr9 diagnostics/pr9_full --pr10 diagnostics/pr10_raw --output diagnostics/pr11_injection
```

Use a fresh output directory. The full command reruns the original image
and four altered images (both legacy intersection and FFT/gate-1/raw
fitting), so expect several times the PR10 runtime plus the detector/refit
time. No network query or additional FITS file is required. It first checks
the PR5–PR10 input fingerprints and requires reproduction of the archived
Gabor, FFT, original final, gate-1 and raw-fit identities/parameters. A
baseline mismatch is a blocker, not an invitation to bypass verification.
A completed run writes `injection_recovery.json` only after all trials and
simulation controls finish. Partial trial CSVs are not a complete run.

### Frozen experiment

- Default 4 independent seeded batches of 72 stars (288 total). Six
  input Johnson-V magnitudes 14.5, 15.5, 16.5, 17.0, 17.8, 18.3; each
  magnitude has 3 stars per shape/crowding cell per trial. Subpixel positions
  and widths are randomized. Isolated and near-neighbor strata are balanced:
  isolated is at least 12 px from all original control positions;
  near-neighbor is 4.5–8 px from an accepted original raw model, at least
  4.1 px from every control position. All placements avoid known projected
  Gaia positions within 3.5 px, edges and other injection stamps (52 px
  Chebyshev separation). Failure to populate any cell aborts the experiment.
  Undetected sources or catalog astrometric errors may still affect a placement.
- Inject into a copy of original integrated counts before Sobel/median
  preprocessing, with 11×11 midpoint pixel integration, 7×7 numerical
  convergence comparison, ±25 px stamps and exact circular aperture weights.
  Normalize to the same exposure and aperture-based calibrated zero point.
  Circular controls have beta=3; elliptical stress profiles have axis
  ratios 1.2–1.5, beta 2.3–4 and random angle. Both vary geometric mean FWHM
  from 2.5–3.5 px. No fitter parameters or positions are supplied from truth.
- Default **no additional source shot noise** because gain is not verified.
  The actual reference image retains its observed background/noise;
  if the gain is known, optionally specify `--gain ELECTRONS_PER_COUNT`
  to Poisson-sample injected source counts. Known saturation levels veto
  placements; absence of a header saturation level means unassessed.
  The injected magnitude is the expected noiseless aperture magnitude
  even in the optional Poisson arm.
- Compare Gabor seeds, FFT seeds, original intersection after fitting and
  deduplication, FFT gate-1, all numerical raw fits, and the raw fits satisfying
  conditional flux SNR ≥3, ≥5 or ≥10. A raw fit must have a complete
  aperture, finite positive flux/error and finite calibrated magnitude/error
  to pass any SNR arm. Covariance is background-only and conditional;
  positive numerical fits are not synonymous with reliable detections.
- At a fixed inclusive 2-pixel radius, first perform maximum-cardinality
  one-to-one association of the altered catalog to the unmodified control.
  Existing detections cannot receive injection credit; only new detections
  are matched one-to-one to injected truth. Raw SNR arms share the **same**
  raw assignments; a baseline detection promoted across a threshold is
  not a new detection. Report recovered/lost controls and new unattributed
  detections, not a claim that unassociated real-sky detections are false.
- Separately run two 384×384 truth-known 36-star Gaussian-noise simulations
  and their matched noise-only controls. These supply an operational
  unmatched-detection fraction at 2 px and noise-only detection counts
  under the simplified model, **not astronomical contamination estimates**.
- Report conditional Wilson 95% intervals for recovery fractions, compare
  first half vs all trials at fixed magnitude and stage, and bootstrap
  recovered-star median flux ratios, V residuals and positional errors at
  2,000/4,000 draws. Finite sample and shared field correlations limit these
  intervals. Root-find no limiting magnitude: use the measured binned
  recovery and uncertainty; if the transition is undersampled, add trials
  (same seed, `--trials 8`, fresh output) rather than tuning post hoc.

### Outputs and owner review

- `reference_quality_flags.csv`, `reference_quality_summary.csv`,
  `reference_magnitude_recovery.csv`, `reference_radius_sweep.csv`,
  `reference_chance_summary.csv`: original accepted model strength flags and
  SNR-arm Gaia comparisons using the original common footprint and displaced
  control; Gaia association/recovery are proxies, not truth.
- `injection_truth.csv`, `injection_outcomes.csv`: all injected truth,
  recovered/missed IDs at each stage, provenance, centroid residuals, flux
  ratios/magnitude residuals and conditional flux error/pull where available.
- `catalog_changes.csv`: paired counts, promotions, retained/lost and new
  unmatched changes. `recovery_summary.csv`: pooled and magnitude-binned
  recovery with Wilson intervals, split by crowding and shape, flux/position
  metrics for recovered sources. `trial_convergence.csv` compares first half
  against full sample (report the actual difference, not an automatic pass).
- `photometry_bootstrap.csv`: conditional median intervals and convergence
  for recovered raw-fit arms. `synthetic_controls.csv`: simulated truth and
  noise-only counts. `injection_recovery.json`: complete run, fingerprints,
  seed, configuration, versions, flags and quadrature check.

Archive only the `diagnostics/pr11_injection` directory and send the
terminal log. Before deciding a final configuration, require the baseline
to reproduce PR10 (3,997 proposals / 3,498 accepted on the reference run),
all planned injections and outcome denominators, unique one-to-one
assignments and monotone SNR-arm recovery. Review the radius-specific Gaia
proxy results, brightness/crowding/profile dependence, measured flux
error and conditional error coverage, sample-size sensitivity, numerical
quadrature and bootstrap changes. Do not claim independent-field
generalization, complete photometric errors or real-image purity from this
one field. An independent real field remains valuable before generalizing
the paper's claims.
