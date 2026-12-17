"""Shared aperture-flux calibration and background-limited magnitude helpers.

Fluxes are integrated, background-subtracted image counts (not counts/s).
The zero point is defined for the same aperture flux divided by exposure time.
"""
import csv
import hashlib
from pathlib import Path

import numpy as np


FLUX_BASIS = "integrated_aperture_counts_per_second"
APERTURE_RADIUS = 4.0
COLOR_MIN, COLOR_MAX = 0.0, 3.0
EXPOSURE_KEYS = ("EXPTIME", "EXPOSURE", "EXP_TIME", "ITIME")
BOOTSTRAP_SEED = 851
BOOTSTRAP_REPEATS = 5000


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


def image_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def instrumental_magnitude(flux, exptime):
    exptime = positive(exptime, "exposure seconds")
    flux = np.asarray(flux, dtype=float)
    if not np.isfinite(flux).all() or np.any(flux <= 0):
        raise ValueError("aperture flux must be finite and positive")
    return -2.5 * np.log10(flux / exptime)


def gaia_to_johnson_v(g, bp_rp):
    """Use the existing zero_point.py polynomial, not a new transformation."""
    c = np.asarray(bp_rp, dtype=float)
    return np.asarray(g, dtype=float) - (
        -0.02704 + 0.01424 * c - 0.21560 * c**2 + 0.01426 * c**3
    )


def summarize_zero_point(values, repeats=BOOTSTRAP_REPEATS, seed=BOOTSTRAP_SEED):
    """Bootstrap the median of the already-selected calibration standards."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("At least two finite calibration zero points are required")
    rng = np.random.default_rng(seed)
    medians = np.array([np.median(rng.choice(values, size=len(values), replace=True))
                        for _ in range(repeats)])
    return {
        "zero_point": float(np.median(values)),
        "zero_point_scatter_mag": float(np.std(values, ddof=1)),
        "zero_point_random_error_mag": float(np.std(medians, ddof=1)),
        "bootstrap_median_interval_68_mag": np.percentile(medians, [16, 84]).tolist(),
        "bootstrap_repeats": repeats,
        "bootstrap_seed": seed,
        "calibration_stars": len(values),
    }


def legacy_calibration(csv_path, exptime, aperture_radius):
    """Audit the algebra of an existing calibration; image identity is unknown."""
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as handle:
        rows = [{key.strip(): value.strip() for key, value in row.items()}
                for row in csv.DictReader(handle, skipinitialspace=True)]
    flux, inst, v, zp = (
        np.array([float(row[k]) for row in rows])
        for k in ("flux", "instrumental_mag", "V_gaia", "zero_point")
    )
    if not np.allclose(instrumental_magnitude(flux, exptime), inst, rtol=0, atol=1e-6):
        raise ValueError("Legacy calibration instrumental magnitudes do not match the FITS exposure")
    if not np.allclose(v - inst, zp, rtol=0, atol=1e-6):
        raise ValueError("Legacy calibration V - instrumental_mag does not match zero_point")
    g = np.array([float(row["gaia_G"]) for row in rows])
    color = np.array([float(row["BP_RP"]) for row in rows])
    if (not np.isfinite(color).all()
            or np.any((color < COLOR_MIN) | (color > COLOR_MAX))
            or not np.allclose(gaia_to_johnson_v(g, color), v, rtol=0, atol=1e-6)):
        raise ValueError("Legacy calibration does not match the shared Gaia V/color convention")
    return dict(summarize_zero_point(zp), flux_basis=FLUX_BASIS,
                aperture_radius_pixels=positive(aperture_radius, "calibration aperture radius"),
                exposure_seconds=positive(exptime, "exposure seconds"),
                calibration_model="median_no_color_term",
                color_min=COLOR_MIN, color_max=COLOR_MAX,
                calibration_csv=str(csv_path), calibration_csv_sha256=image_sha256(csv_path),
                image_identity_verified=False)


def limiting_magnitude(zero_point, exptime, background_sigma, noise_area, snr,
                       zero_point_error=0.0, sigma_error=None, area_error=None,
                       systematic_mag=None):
    """Background-only, independent-pixel aperture noise approximation.

    Optional uncertainties are independent 1-sigma inputs. Missing components
    are not estimated here; the returned error is conditional on supplied inputs.
    """
    exptime = positive(exptime, "exposure seconds")
    sigma = positive(background_sigma, "background sigma")
    area = positive(noise_area, "noise area")
    snr = positive(snr, "SNR")
    if not np.isfinite(zero_point):
        raise ValueError("zero point must be finite")
    noise = sigma * np.sqrt(area)
    flux = snr * noise
    mag = float(zero_point + instrumental_magnitude(flux, exptime))
    factor = 2.5 / np.log(10.0)
    components = {"zero_point_random_mag": nonnegative(zero_point_error, "zero point error")}
    if sigma_error is not None:
        components["background_sigma_mag"] = factor * nonnegative(sigma_error, "sigma error") / sigma
    if area_error is not None:
        components["noise_area_mag"] = factor * 0.5 * nonnegative(area_error, "area error") / area
    if systematic_mag is not None:
        components["additional_systematic_mag"] = nonnegative(systematic_mag, "systematic magnitude error")
    return dict(snr=snr, limiting_flux_counts=float(flux),
                limiting_flux_counts_per_second=float(flux / exptime),
                limiting_magnitude=mag,
                conditional_uncertainty_mag=float(np.sqrt(sum(v*v for v in components.values()))),
                uncertainty_components_mag=components)


def catalog_count(v, magnitude, uncertainty):
    """Count a fixed eligible catalog at central and shifted magnitude limits."""
    v = np.asarray(v, dtype=float)
    if not np.isfinite(magnitude):
        raise ValueError("magnitude limit must be finite")
    uncertainty = nonnegative(uncertainty, "magnitude uncertainty")
    v = v[np.isfinite(v)]
    return dict(brighter_limit=float(magnitude - uncertainty),
                central_limit=float(magnitude),
                fainter_limit=float(magnitude + uncertainty),
                count_brighter=int(np.count_nonzero(v <= magnitude - uncertainty)),
                count_central=int(np.count_nonzero(v <= magnitude)),
                count_fainter=int(np.count_nonzero(v <= magnitude + uncertainty)))
