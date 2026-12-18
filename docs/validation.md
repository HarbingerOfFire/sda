# SDA experimental validation record

The December 2026 reference-field experiments establish a reproducible
single-image baseline, not a general-purpose survey accuracy claim. The
proposed library selection is the FFT gate-1 / raw circular Moffat pipeline
with a conditional aperture-flux SNR threshold of 3. Gabor remains an
independently measured feature. The original intersection detector remains
available as the historical comparison.

## Reference field (30 s, 2048 × 2048)

PR10 and PR11 archived diagnostics reproduce 4,072 Gabor candidates,
4,415 FFT candidates, 1,334 original intersection final detections,
3,997 fixed-cohort FFT gate-1 proposals, and 3,498 raw numerical models.
Use the same original FITS fingerprint, calibration aperture (4 px),
conditional background sigma (13.423392411674794 counts) and configuration
when attempting to reproduce these results.

| Arm | Models | Gaia associations (2 px) | Eligible bright sources recovered |
|---|---:|---:|---:|
| All raw | 3498 | 3186 | 2989 / 4224 |
| Conditional SNR >= 3 | 3303 | 3142 | 2971 / 4224 |
| Conditional SNR >= 5 | 3133 | 3017 | 2909 / 4224 |
| Conditional SNR >= 10 | 2326 | 2273 | 2238 / 4224 |

Gaia associations are positional proxies, not true precision. The estimated
V <= 17.818 eligible-catalog count is conditional on the calibration and
color domain, not the number individually resolvable.

## PR11: 288 paired injections on the same image

| Arm | Recovered / 288 |
|---|---:|
| Gabor candidates | 95 |
| FFT candidates | 174 |
| Original intersection final | 85 |
| FFT gate-1 | 165 |
| Raw models | 163 |
| Raw SNR >= 3 | 162 |
| Raw SNR >= 5 | 157 |
| Raw SNR >= 10 | 134 |

The SNR >= 3 arm recovered 162/288 (56.25%, approximate conditional 95%
Wilson interval 50.48–61.86%). The same arm retained 162/163 recovered raw
fits, and 3142/3186 Gaia associations. Conditional median centroid error
was 0.07256 px (90th percentile 0.36112 px), median model-to-true aperture
flux ratio 0.99192 (conditional 95% bootstrap interval 0.98201–0.99581),
median absolute fractional aperture flux error 3.39%, and median V error
+0.00881 mag. Only 80/162 conditional flux pulls were within nominal
one-sigma, so the uncertainties do not constitute a fully calibrated
measurement-noise model.

| Injected V | Isolated recovered / 24 | Near-neighbor recovered / 24 |
|---:|---:|---:|
| 14.5 | 24 | 22 |
| 15.5 | 24 | 17 |
| 16.5 | 24 | 11 |
| 17.0 | 24 | 8 |
| 17.8 | 6 | 0 |
| 18.3 | 2 | 0 |

At V=17.8 the combined SNR>=3 recovery changed from 4.17% (first two trials)
to 12.50% (all four), and the full conditional Wilson interval is
5.86–24.70%. The combined sampled recovery crosses 50% between V=17.0 and
17.8. Do not infer a more precise completeness magnitude from these bins.
If the paper needs improved faint-end precision, run the existing injection
command with the same seed, --trials 8, and a fresh output directory.
Sampling more trials is not an independent-field experiment.

The two simplified PR11 truth-known simulation controls had 52/72 raw
recoveries and 60 unmatched numerical detections; SNR>=3 retained 52/72
with zero unmatched detections and zero noise-only detections in these
specific controls. Do not claim zero real-image contamination.

## Scientific limits and next steps

- Real-field placement excluded known original positions and was balanced
  by magnitude, crowding and profile; it is not an unbiased draw of sky
  sources. Recovery depends on the field and matching radius.
- Source shot noise was not added because the detector gain is not
  verified; saturation level was unknown. The actual original sky
  background remained. Conditional flux covariance ignores correlated
  errors, full photon noise, blending and PSF/background systematics.
- Circular fixed-beta raw PSFs and nearest-proposal pixel ownership are
  limited for blended or saturated/bright stars. Neither residual RMS
  reduction nor catalog association proves purity.
- The selected configuration is provisional for this reference field.
  Independent astronomical field validation, empirical uncertainty coverage,
  and publication figures remain the appropriate scientific next steps.
- PR12 and PR13 are installable-library refactors and final configuration
  selection, not new empirical experiments. The owner ran the PR13
  regression (111 unit tests passed, including the real FITS wrapper);
  the selected catalog and regression JSON were byte-identical to PR12,
  with 3,303 selected models. The proposed 2026.12.18.stable release
  changes release metadata and licensing, not the numerical pipeline.
