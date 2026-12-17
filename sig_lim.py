"""
Estimate astronomical image background noise and limiting magnitudes.

Install:
    pip install astropy numpy

Assumes the image data and photometric zero point use compatible
flux units. Background noise is estimated from the full image
using sigma-clipped statistics.
"""

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats


# ---------------- USER SETTINGS ----------------

IMAGE_PATH = r"ref/ref.fits"

ZERO_POINT = 20.81898

# Main threshold to highlight in the output
SNR_THRESHOLD = 1.0

# Effective noise area of the PSF, in pixels
EFFECTIVE_PSF_PIXELS = 23.2

# Thresholds to calculate
SNR_THRESHOLDS = [1, 2, 3, 5, 8, 10, 15]

# ------------------------------------------------


def estimate_limiting_magnitude(
    image_path,
    zero_point,
    snr_threshold=5.0,
    effective_psf_pixels=20.0,
    snr_thresholds=None,
):
    # Open FITS image
    with fits.open(image_path, memmap=True) as hdul:
        image = None

        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                image = np.asarray(hdu.data, dtype=float)
                break

        if image is None:
            raise ValueError("No 2D image found in FITS file.")

        # Exclude invalid pixels
        valid = image[np.isfinite(image)]

        if valid.size == 0:
            raise ValueError("Image contains no valid pixels.")

        # Robust background estimate
        _, median, background_sigma = sigma_clipped_stats(
            valid,
            sigma=3.0,
            maxiters=10,
        )

    if not np.isfinite(background_sigma) or background_sigma <= 0:
        raise ValueError(
            "Estimated background noise is zero or invalid."
        )

    if effective_psf_pixels <= 0:
        raise ValueError("Effective PSF pixels must be positive.")

    if snr_threshold <= 0:
        raise ValueError("SNR_THRESHOLD must be positive.")

    if snr_thresholds is None:
        snr_thresholds = [1, 2, 3, 5, 8, 10, 15]

    # Approximate point-source flux uncertainty
    flux_noise = background_sigma * np.sqrt(effective_psf_pixels)

    def magnitude_for_snr(snr):
        limiting_flux = snr * flux_noise

        # Assumes m = ZERO_POINT - 2.5*log10(flux)
        limiting_magnitude = (
            zero_point - 2.5 * np.log10(limiting_flux)
        )

        return limiting_flux, limiting_magnitude

    print("\n--- Image Background Analysis ---")
    print(f"Image dimensions:       {image.shape}")
    print(f"Background median:      {median:.4f} ADU/pixel")
    print(f"Background noise sigma: {background_sigma:.4f} ADU/pixel")
    print(f"Effective PSF pixels:   {effective_psf_pixels:.2f}")
    print(f"Flux noise:             {flux_noise:.4f} ADU")
    print(f"Zero point:             {zero_point:.5f}")
    print()
    print("--- Limiting Magnitudes by SNR ---")
    print(f"{'SNR':>6} {'Limiting Flux (ADU)':>22} {'Magnitude Limit':>20}")
    print("-" * 52)

    results = {}

    for snr in snr_thresholds:
        if snr <= 0:
            raise ValueError("All SNR thresholds must be positive.")

        limiting_flux, limiting_magnitude = magnitude_for_snr(snr)
        results[snr] = {
            "limiting_flux": limiting_flux,
            "limiting_magnitude": limiting_magnitude,
        }

        print(
            f"{snr:>6.1f} "
            f"{limiting_flux:>22.4f} "
            f"{limiting_magnitude:>20.4f}"
        )

    # Highlight the configured threshold
    selected_flux, selected_magnitude = magnitude_for_snr(
        snr_threshold
    )

    print("\n--- Selected Threshold ---")
    print(f"Detection SNR:          {snr_threshold:.1f}")
    print(f"Limiting flux:          {selected_flux:.4f} ADU")
    print(f"Limiting magnitude:     {selected_magnitude:.4f}")
    print(
        f"Keep catalog stars with magnitudes <= "
        f"{selected_magnitude:.4f}"
    )

    return selected_magnitude, results


if __name__ == "__main__":
    estimate_limiting_magnitude(
        image_path=IMAGE_PATH,
        zero_point=ZERO_POINT,
        snr_threshold=SNR_THRESHOLD,
        effective_psf_pixels=EFFECTIVE_PSF_PIXELS,
        snr_thresholds=SNR_THRESHOLDS,
    )