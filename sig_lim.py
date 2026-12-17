"""Estimate aperture-flux, background-limited Johnson V thresholds."""
import argparse
import json
from pathlib import Path

import numpy as np

from photometry import (APERTURE_RADIUS, COLOR_MIN, COLOR_MAX, FLUX_BASIS, exposure_seconds,
                        image_sha256, legacy_calibration, limiting_magnitude,
                        positive, require_integrated_counts)


def read_image(path):
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                return np.asarray(hdu.data, dtype=float), hdu.header.copy()
    raise ValueError("No 2D image found in FITS file")


def load_calibration(path, fingerprint, exptime):
    data = json.loads(Path(path).read_text())
    if data["flux_basis"] != FLUX_BASIS or data["calibration_model"] != "median_no_color_term":
        raise ValueError("Calibration does not use the supported aperture counts/s median model")
    if (data["color_min"], data["color_max"]) != (COLOR_MIN, COLOR_MAX):
        raise ValueError("Calibration and Gaia count color domains differ")
    if data["image_sha256"] != fingerprint:
        raise ValueError("Calibration FITS fingerprint does not match the input image")
    if not np.isclose(data["exposure_seconds"], exptime, rtol=0, atol=1e-9):
        raise ValueError("Calibration exposure does not match the input image exposure")
    return dict(data, image_identity_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="ref/ref.fits")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--calibration", help="Fresh calibration.json from zero_point.py")
    calibration.add_argument("--calibration-csv", help="Explicit legacy CSV; image identity unverified")
    parser.add_argument("--legacy-aperture-radius", type=float, default=APERTURE_RADIUS,
                        help="Assumed radius of legacy calibration aperture, pixels")
    parser.add_argument("--exposure-seconds", type=float)
    parser.add_argument("--snr", type=float, default=5.0)
    parser.add_argument("--noise-area", type=float,
                        help="Effective noise area in pixels for the same aperture flux; default pi*r^2")
    parser.add_argument("--background-sigma-error", type=float,
                        help="Optional independent 1-sigma error on background sigma in image units")
    parser.add_argument("--noise-area-error", type=float,
                        help="Optional independent 1-sigma uncertainty on effective noise area, pixels")
    parser.add_argument("--systematic-mag-error", type=float,
                        help="Optional additional independently estimated magnitude uncertainty")
    parser.add_argument("--output", default="diagnostics/limits")
    args = parser.parse_args()

    try:
        from astropy.stats import sigma_clipped_stats

        image, header = read_image(args.input)
        require_integrated_counts(header)
        exptime, exposure_source = exposure_seconds(header, args.exposure_seconds)
        fingerprint = image_sha256(args.input)
        if args.calibration_csv:
            data = legacy_calibration(args.calibration_csv, exptime, args.legacy_aperture_radius)
            print("WARNING: legacy CSV algebra verified, but its image identity and aperture are assumed.")
        else:
            data = load_calibration(args.calibration or "diagnostics/calibration/calibration.json",
                                    fingerprint, exptime)
        radius = positive(data["aperture_radius_pixels"], "calibration aperture radius")
        area = positive(args.noise_area if args.noise_area is not None else np.pi * radius**2,
                        "noise area")
        snr = positive(args.snr, "selected SNR")
        pixels = image[np.isfinite(image)]
        if not len(pixels):
            raise ValueError("Image contains no finite pixels")
        _, median, sigma = sigma_clipped_stats(pixels, sigma=3.0, maxiters=10)
        sigma = positive(sigma, "background sigma")
        thresholds = sorted(set([1., 2., 3., 5., 8., 10., 15., snr]))
        results = [limiting_magnitude(data["zero_point"], exptime, sigma, area, value,
                                     data["zero_point_random_error_mag"],
                                     args.background_sigma_error, args.noise_area_error,
                                     args.systematic_mag_error)
                   for value in thresholds]
        result = next(row for row in results if row["snr"] == snr)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Limiting magnitude calculation failed: {exc}\n")

    print(f"Exposure: {exptime:.6g} s ({exposure_source})")
    print(f"Zero point (aperture counts/s): {data['zero_point']:.5f} mag")
    print(f"Bootstrap median ZP random error: {data['zero_point_random_error_mag']:.5f} mag")
    print(f"Image BUNIT: {header.get('BUNIT', 'unspecified; integrated counts assumed')}")
    print(f"Background median: {median:.4f}; sigma: {sigma:.4f} image units/pixel")
    print(f"Calibration aperture radius: {radius:.3f} px; noise area: {area:.3f} px")
    print(f"{'SNR':>5} {'Flux (counts)':>16} {'Counts/s':>12} {'V limit':>11} {'Cond. error':>12}")
    for row in results:
        print(f"{row['snr']:5.1f} {row['limiting_flux_counts']:16.4f} "
              f"{row['limiting_flux_counts_per_second']:12.4f} "
              f"{row['limiting_magnitude']:11.4f} {row['conditional_uncertainty_mag']:12.4f}")
    print(f"Selected SNR {snr:g}: V = {result['limiting_magnitude']:.4f} "
          f"+/- {result['conditional_uncertainty_mag']:.4f} mag (conditional)")
    print("Background-only model; not a measured SDA detection or completeness threshold.")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(image_path=str(args.input), image_sha256=fingerprint,
                   image_shape=list(image.shape), bunit=str(header.get("BUNIT", "")),
                   exposure_seconds=exptime, exposure_source=exposure_source,
                   calibration=data, noise_area_pixels=area,
                   noise_area_basis="user_effective_area" if args.noise_area is not None else "geometric_aperture",
                   background_median=float(median), background_sigma=sigma,
                   noise_model="background_only_independent_pixels",
                   selected=result, thresholds=results,
                   omitted_uncertainties=[name for name, value in (
                       ("background sigma estimation/spatial variation", args.background_sigma_error),
                       ("effective noise area", args.noise_area_error),
                       ("additional magnitude systematics", args.systematic_mag_error))
                       if value is None],
                   limitations=["source Poisson noise, correlated pixels and annulus uncertainty not modeled",
                                "Gaia transformation/passband systematics not established",
                                "not an empirical detection completeness function"])
    path = output / "limits.json"
    path.write_text(json.dumps(summary, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
