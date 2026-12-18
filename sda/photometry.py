"""Core image-count, exposure and aperture-flux helpers.

Fluxes are integrated, background-subtracted image counts (not counts/s).
The zero point is defined for the same aperture flux divided by exposure time.
"""
import numpy as np


FLUX_BASIS = "integrated_aperture_counts_per_second"
APERTURE_RADIUS = 4.0
EXPOSURE_KEYS = ("EXPTIME", "EXPOSURE", "EXP_TIME", "ITIME")


def positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def nonnegative(value, name):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def exposure_seconds(header, override=None):
    """Read the integrated exposure in seconds; do not silently assume 1 s."""
    if override is not None:
        return positive(override, "exposure override"), "override"
    for key in EXPOSURE_KEYS:
        if key in header:
            try:
                return positive(header[key], key), key
            except (TypeError, ValueError):
                continue
    raise ValueError("No valid exposure keyword; supply --exposure-seconds explicitly")


def require_integrated_counts(header):
    """Reject common explicitly rate-valued BUNIT spellings."""
    unit = str(header.get("BUNIT", "")).lower().replace(" ", "")
    if any(token in unit for token in ("/s", "s-1", "s^-1", "s**-1", "sec-1", "sec^-1", "sec**-1", "/second")):
        raise ValueError("Rate-valued BUNIT is incompatible with integrated-count calibration")


def instrumental_magnitude(flux, exptime):
    exptime = positive(exptime, "exposure seconds")
    flux = np.asarray(flux, dtype=float)
    if not np.isfinite(flux).all() or np.any(flux <= 0):
        raise ValueError("aperture flux must be finite and positive")
    return -2.5 * np.log10(flux / exptime)
