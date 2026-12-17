"""
Gaia DR3 star-field reconstruction using the reference FITS image geometry.

The reference FITS image determines:
    - Image width and height
    - Celestial WCS and rotation
    - Pixel scale
    - Sky footprint, including the rotated corners

Gaia DR3 sources are queried over the sky bounding box enclosing the
reference image. Their coordinates are then projected into the reference
image's pixel frame and clipped to the image footprint.

The synthetic image uses smooth, pixel-integrated Gaussian PSFs.

Install:
    pip install astroquery astropy numpy pandas matplotlib scipy
"""

import numpy as np
import matplotlib.pyplot as plt

from scipy.special import erf
from astroquery.gaia import Gaia
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy import units as u
from astropy.visualization import ImageNormalize, SqrtStretch


# ========================= USER SETTINGS =========================

REFERENCE_FITS = r"ref/ref.fits"

# Use None to select the first HDU containing a 2D image and celestial WCS.
# Otherwise, specify the numeric FITS HDU index, e.g. 0 or 1.
REFERENCE_HDU = 0

# Optional explicit field center. Leave as None to use the reference WCS
# reference coordinate (CRVAL). If specified, this is informational only:
# the reference image WCS still determines the actual image footprint.
CENTER_RA_DEG = 359.61026059
CENTER_DEC_DEG = 61.21153356

# Estimated Johnson V magnitude limits.
V_MAG_MIN = None
V_MAG_MAX = 16.2925

# Assumed circular Gaussian PSF FWHM.
MODEL_FWHM_MAS = 2905.6

# How many Gaussian sigma to include around each star.
PSF_RADIUS_SIGMA = 5.0

# Extra pixel margin for sources whose PSF wings overlap the image edge.
# Set to 0 to restrict the output catalog to image pixel centers.
EDGE_MARGIN_PIXELS = 0

# Gaia query safety limit. If the query returns exactly this many sources,
# consider increasing it to check whether the result was truncated.
MAX_SOURCES = 50_000

# Output files.
OUTPUT_CSV = "recon/gaia_reconstructed_stars.csv"
OUTPUT_PLOT = "recon/gaia_reconstructed_field.png"
OUTPUT_PSF = "recon/psf_gaia_reconstructed_field.png"
OUTPUT_FITS = "recon/gaia_reconstructed_field.fits"

# ================================================================


def estimate_vmag(g, bp, rp):
    """Approximate Johnson V magnitude from Gaia G, BP, and RP."""
    color = bp - rp

    return (
        g
        + 0.01760
        + 0.006860 * color
        + 0.1732 * color**2
        - 0.0205 * color**3
    )


def load_reference_geometry():
    """
    Load the reference FITS image dimensions and celestial WCS.

    Returns:
        width_px, height_px, reference_wcs, header, pixel_scale
    """
    with fits.open(REFERENCE_FITS) as hdul:
        if REFERENCE_HDU is not None:
            hdu = hdul[REFERENCE_HDU]

            if hdu.data is None or hdu.data.ndim < 2:
                raise ValueError(
                    f"HDU {REFERENCE_HDU} does not contain a 2D image."
                )

            reference_wcs = WCS(hdu.header).celestial
            header = hdu.header.copy()

        else:
            hdu = None
            reference_wcs = None
            header = None

            for candidate in hdul:
                if candidate.data is None or candidate.data.ndim < 2:
                    continue

                candidate_wcs = WCS(candidate.header).celestial

                if candidate_wcs.has_celestial:
                    hdu = candidate
                    reference_wcs = candidate_wcs
                    header = candidate.header.copy()
                    break

            if hdu is None:
                raise ValueError(
                    "No image HDU with a celestial WCS was found."
                )

        if not reference_wcs.has_celestial:
            raise ValueError(
                "The selected FITS HDU does not have a celestial WCS."
            )

        # NumPy image shape is (height, width).
        height_px, width_px = hdu.data.shape[-2:]

    # Calculate local pixel scales from the celestial WCS.
    scales = np.asarray(
        [
            scale.to_value(u.deg)
            for scale in reference_wcs.proj_plane_pixel_scales()
        ],
        dtype=float,
    )

    scale_x = abs(scales[0]) * 3600.0
    scale_y = abs(scales[1]) * 3600.0

    # Use the geometric mean for the circular Gaussian PSF conversion.
    pixel_scale = np.sqrt(scale_x * scale_y)

    if not np.isfinite(pixel_scale) or pixel_scale <= 0:
        raise ValueError("Could not determine a valid pixel scale from WCS.")

    center = reference_wcs.pixel_to_world(
        (width_px - 1) / 2.0,
        (height_px - 1) / 2.0,
    )

    print("Reference image geometry")
    print("------------------------")
    print(f"Dimensions: {width_px} x {height_px} pixels")
    print(f"Pixel scale X: {scale_x:.6f} arcsec/pixel")
    print(f"Pixel scale Y: {scale_y:.6f} arcsec/pixel")
    print(f"Effective pixel scale: {pixel_scale:.6f} arcsec/pixel")
    print(f"Image center RA: {center.ra.deg:.8f} deg")
    print(f"Image center Dec: {center.dec.deg:.8f} deg")

    return width_px, height_px, reference_wcs, header, pixel_scale


def get_image_sky_footprint(reference_wcs, width_px, height_px):
    """
    Sample the image perimeter and find its enclosing RA/Dec bounding box.

    RA is unwrapped around the image center so fields crossing RA=0 degrees
    are handled correctly. Sampling the edges, rather than using only four
    corners, better handles projections whose boundaries are curved on sky.
    """
    # Sample each edge densely to capture projected edge curvature.
    samples_per_edge = 200

    x_top = np.linspace(0, width_px - 1, samples_per_edge)
    y_top = np.full_like(x_top, height_px - 1, dtype=float)

    x_bottom = np.linspace(0, width_px - 1, samples_per_edge)
    y_bottom = np.zeros_like(x_bottom)

    y_left = np.linspace(0, height_px - 1, samples_per_edge)
    x_left = np.zeros_like(y_left)

    y_right = np.linspace(0, height_px - 1, samples_per_edge)
    x_right = np.full_like(y_right, width_px - 1, dtype=float)

    x_edge = np.concatenate([x_top, x_bottom, x_left, x_right])
    y_edge = np.concatenate([y_top, y_bottom, y_left, y_right])

    sky = reference_wcs.pixel_to_world(x_edge, y_edge)

    center = reference_wcs.pixel_to_world(
        (width_px - 1) / 2.0,
        (height_px - 1) / 2.0,
    )

    # Unwrap RA around the image center to avoid a false 0-360 degree range.
    ra_center = center.ra.deg
    ra_unwrapped = (
        (sky.ra.deg - ra_center + 180.0) % 360.0
    ) - 180.0 + ra_center

    ra_min_unwrapped = np.min(ra_unwrapped)
    ra_max_unwrapped = np.max(ra_unwrapped)

    ra_min = ra_min_unwrapped % 360.0
    ra_max = ra_max_unwrapped % 360.0

    dec_min = float(np.min(sky.dec.deg))
    dec_max = float(np.max(sky.dec.deg))

    print("\nSky footprint bounding box")
    print("--------------------------")
    print(f"RA range:  {ra_min:.8f} to {ra_max:.8f} deg")
    print(f"Dec range: {dec_min:.8f} to {dec_max:.8f} deg")

    return ra_min, ra_max, dec_min, dec_max


def query_gaia_field(ra_min, ra_max, dec_min, dec_max):
    """
    Query Gaia DR3 using the bounding box derived from the reference image.

    The bounding box may contain sky outside the actual rotated image
    footprint. Those extra sources are removed after WCS projection.
    """
    if ra_min <= ra_max:
        ra_condition = (
            f"ra BETWEEN {ra_min:.10f} AND {ra_max:.10f}"
        )
    else:
        # Handle a query region crossing RA=0 degrees.
        ra_condition = (
            f"(ra >= {ra_min:.10f} OR ra <= {ra_max:.10f})"
        )

    query = f"""
        SELECT TOP {MAX_SOURCES}
            source_id,
            ra,
            dec,
            phot_g_mean_mag,
            phot_bp_mean_mag,
            phot_rp_mean_mag,
            phot_g_mean_flux_over_error,
            astrometric_excess_noise
        FROM gaiadr3.gaia_source
        WHERE {ra_condition}
          AND dec BETWEEN {dec_min:.10f} AND {dec_max:.10f}
          AND phot_g_mean_mag IS NOT NULL
          AND phot_bp_mean_mag IS NOT NULL
          AND phot_rp_mean_mag IS NOT NULL
    """

    print("\nQuerying Gaia DR3 for the image footprint...")

    job = Gaia.launch_job_async(query, dump_to_file=False)
    stars = job.get_results().to_pandas()

    if stars.empty:
        raise RuntimeError(
            "No Gaia sources found in the reference image's sky footprint."
        )

    print(f"Gaia returned {len(stars)} sources before filtering.")

    stars["V_mag"] = estimate_vmag(
        stars["phot_g_mean_mag"].to_numpy(),
        stars["phot_bp_mean_mag"].to_numpy(),
        stars["phot_rp_mean_mag"].to_numpy(),
    )

    valid = (
        np.isfinite(stars["ra"])
        & np.isfinite(stars["dec"])
        & np.isfinite(stars["V_mag"])
    )
    stars = stars.loc[valid].copy()

    if V_MAG_MIN is not None:
        stars = stars.loc[stars["V_mag"] >= V_MAG_MIN].copy()

    if V_MAG_MAX is not None:
        stars = stars.loc[stars["V_mag"] <= V_MAG_MAX].copy()

    if stars.empty:
        raise RuntimeError(
            "No Gaia sources remain after magnitude filtering."
        )

    print(f"Sources after magnitude filtering: {len(stars)}")

    if len(stars) >= MAX_SOURCES:
        print(
            "WARNING: The Gaia result count reached MAX_SOURCES. "
            "The query may have been truncated. Increase MAX_SOURCES "
            "or split the sky query into smaller regions."
        )

    return stars


def project_stars_to_image(
    stars,
    reference_wcs,
    width_px,
    height_px,
    pixel_scale,
):
    """
    Project Gaia sources into the reference image's pixel coordinate frame.

    This uses the reference WCS directly, so the rotation and projection
    match the original image. Sources outside the actual pixel footprint
    are removed after projection.
    """
    coords = SkyCoord(
        stars["ra"].to_numpy() * u.deg,
        stars["dec"].to_numpy() * u.deg,
        frame="icrs",
    )

    x_pix, y_pix = reference_wcs.world_to_pixel(coords)

    x_pix = np.asarray(x_pix, dtype=float)
    y_pix = np.asarray(y_pix, dtype=float)

    # Keep the actual image footprint, not merely the RA/Dec bounding box.
    margin = float(EDGE_MARGIN_PIXELS)

    inside = (
        np.isfinite(x_pix)
        & np.isfinite(y_pix)
        & (x_pix >= -margin)
        & (x_pix < width_px + margin)
        & (y_pix >= -margin)
        & (y_pix < height_px + margin)
    )

    stars = stars.loc[inside].copy()
    stars["x_pix"] = x_pix[inside]
    stars["y_pix"] = y_pix[inside]

    if stars.empty:
        raise RuntimeError(
            "No Gaia sources project inside the reference image footprint."
        )

    stars["model_FWHM_mas"] = MODEL_FWHM_MAS
    stars["model_FWHM_arcsec"] = MODEL_FWHM_MAS / 1000.0
    stars["model_FWHM_pix"] = (
        stars["model_FWHM_arcsec"] / pixel_scale
    )

    print(f"Sources inside image footprint: {len(stars)}")

    return stars


def gaussian_pixel_integrals(pixel_edges, center, sigma):
    """Integrate a normalized 1D Gaussian over detector pixel intervals."""
    scale = np.sqrt(2.0) * sigma

    return 0.5 * (
        erf((pixel_edges[1:] - center) / scale)
        - erf((pixel_edges[:-1] - center) / scale)
    )


def create_psf_image(stars, width_px, height_px, pixel_scale):
    """Create the synthetic image from pixel-integrated Gaussian PSFs."""
    image = np.zeros((height_px, width_px), dtype=np.float64)

    fwhm_pixels = MODEL_FWHM_MAS / 1000.0 / pixel_scale
    sigma_pixels = fwhm_pixels / 2.354820045

    if sigma_pixels <= 0:
        raise ValueError("PSF sigma must be positive.")

    magnitudes = stars["V_mag"].to_numpy()

    # Relative flux: a 5-magnitude difference corresponds to a factor of 100.
    fluxes = 10.0 ** (-0.4 * (magnitudes - np.min(magnitudes)))

    x_positions = stars["x_pix"].to_numpy()
    y_positions = stars["y_pix"].to_numpy()

    radius = PSF_RADIUS_SIGMA * sigma_pixels

    print("\nConstructing synthetic PSF image...")

    for index, (x, y, flux) in enumerate(
        zip(x_positions, y_positions, fluxes),
        start=1,
    ):
        x_min = max(0, int(np.floor(x - radius)))
        x_max = min(width_px, int(np.ceil(x + radius)))
        y_min = max(0, int(np.floor(y - radius)))
        y_max = min(height_px, int(np.ceil(y + radius)))

        if x_min >= x_max or y_min >= y_max:
            continue

        x_edges = np.arange(x_min, x_max + 1, dtype=float)
        y_edges = np.arange(y_min, y_max + 1, dtype=float)

        x_profile = gaussian_pixel_integrals(
            x_edges, x, sigma_pixels
        )
        y_profile = gaussian_pixel_integrals(
            y_edges, y, sigma_pixels
        )

        patch = np.outer(y_profile, x_profile)

        # Do not renormalize edge-truncated PSFs: flux outside the image
        # should remain outside the image rather than being redistributed.
        image[y_min:y_max, x_min:x_max] += flux * patch

        if index % 1000 == 0:
            print(f"  Processed {index}/{len(stars)} stars")

    return image, fwhm_pixels, sigma_pixels


def plot_catalog(stars, width_px, height_px, fwhm_pixels):
    """Plot projected Gaia source positions."""
    fig, ax = plt.subplots(figsize=(11, 9))

    scatter = ax.scatter(
        stars["x_pix"],
        stars["y_pix"],
        c=stars["V_mag"],
        s=8,
        cmap="viridis_r",
        alpha=0.85,
        linewidths=0,
    )

    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("Estimated Johnson V magnitude")

    ax.set_xlim(0, width_px)
    ax.set_ylim(0, height_px)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Reference detector X (pixel)")
    ax.set_ylabel("Reference detector Y (pixel)")
    ax.set_title(
        "Gaia DR3 Catalog Positions\n"
        f"{len(stars)} sources; PSF FWHM = {fwhm_pixels:.2f} pixels"
    )

    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT, dpi=200)
    plt.show()


def plot_psf_image(image, fwhm_pixels, sigma_pixels, number_of_stars):
    """Display the synthetic image using a square-root intensity stretch."""
    if not np.any(image > 0):
        raise RuntimeError("The synthetic PSF image is empty.")

    fig, ax = plt.subplots(figsize=(12, 10))

    norm = ImageNormalize(
        image,
        stretch=SqrtStretch(),
        vmin=0,
        vmax=image.max() * 0.001,
        clip=True,
    )

    im = ax.imshow(
        image,
        origin="lower",
        cmap="inferno",
        norm=norm,
        interpolation="bilinear",
        aspect="equal",
        resample=True,
    )

    colorbar = fig.colorbar(im, ax=ax)
    colorbar.set_label("Relative PSF intensity")

    ax.set_xlabel("Reference detector X (pixel)")
    ax.set_ylabel("Reference detector Y (pixel)")
    ax.set_title(
        "Gaia DR3 Synthetic PSF Reconstruction\n"
        f"FWHM = {MODEL_FWHM_MAS:.1f} mas "
        f"({fwhm_pixels:.3f} pixels); "
        f"sigma = {sigma_pixels:.3f} pixels; "
        f"{number_of_stars} sources"
    )

    fig.tight_layout()
    fig.savefig(OUTPUT_PSF, dpi=200)
    plt.show()


def main():
    if MODEL_FWHM_MAS <= 0:
        raise ValueError("MODEL_FWHM_MAS must be positive.")

    # 1. Read the actual image geometry and WCS.
    width_px, height_px, reference_wcs, reference_header, pixel_scale = (
        load_reference_geometry()
    )

    # 2. Derive the sky bounding box from the image perimeter.
    ra_min, ra_max, dec_min, dec_max = get_image_sky_footprint(
        reference_wcs,
        width_px,
        height_px,
    )

    # 3. Query Gaia over that bounding box.
    stars = query_gaia_field(
        ra_min,
        ra_max,
        dec_min,
        dec_max,
    )

    # 4. Project stars into the image and keep those inside its footprint.
    stars = project_stars_to_image(
        stars,
        reference_wcs,
        width_px,
        height_px,
        pixel_scale,
    )

    # 5. Save the projected catalog.
    stars.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved catalog: {OUTPUT_CSV}")

    # 6. Construct the synthetic image at the reference image dimensions.
    image, fwhm_pixels, sigma_pixels = create_psf_image(
        stars,
        width_px,
        height_px,
        pixel_scale,
    )

    # 7. Save the synthetic FITS with the reference celestial WCS.
    header = reference_header.copy()
    header["BUNIT"] = "relative_flux"
    header["COMMENT"] = "Gaia DR3 synthetic PSF reconstruction"
    header["COMMENT"] = "Pixel-integrated Gaussian PSFs"
    header["COMMENT"] = "Celestial WCS inherited from reference FITS"

    header["PIXSCALE"] = (
        pixel_scale,
        "Effective pixel scale (arcsec/pixel)",
    )
    header["FWHMMAS"] = (MODEL_FWHM_MAS, "Assumed PSF FWHM (mas)")
    header["FWHMPIX"] = (fwhm_pixels, "Assumed PSF FWHM (pixels)")
    header["SIGMPIX"] = (sigma_pixels, "Gaussian sigma (pixels)")
    header["NSTARS"] = (len(stars), "Number of reconstructed sources")

    # If an explicit center was provided, record it for reference.
    if CENTER_RA_DEG is not None:
        header["RA_CTR"] = (
            CENTER_RA_DEG,
            "User-specified center RA (deg)",
        )
    if CENTER_DEC_DEG is not None:
        header["DEC_CTR"] = (
            CENTER_DEC_DEG,
            "User-specified center Dec (deg)",
        )

    fits.writeto(
        OUTPUT_FITS,
        image.astype(np.float32),
        header=header,
        overwrite=True,
    )

    print(f"Saved synthetic FITS: {OUTPUT_FITS}")

    # 8. Plot results.
    plot_catalog(
        stars,
        width_px,
        height_px,
        fwhm_pixels,
    )

    plot_psf_image(
        image,
        fwhm_pixels,
        sigma_pixels,
        len(stars),
    )

    print("\n" + "=" * 60)
    print("GAIA FIELD RECONSTRUCTION COMPLETE")
    print("=" * 60)
    print(f"Image dimensions: {width_px} x {height_px} pixels")
    print(f"Pixel scale: {pixel_scale:.6f} arcsec/pixel")
    print(f"Selected sources: {len(stars)}")
    print(f"PSF FWHM: {fwhm_pixels:.4f} pixels")
    print(f"Gaussian sigma: {sigma_pixels:.4f} pixels")
    print(f"Catalog: {OUTPUT_CSV}")
    print(f"Catalog plot: {OUTPUT_PLOT}")
    print(f"PSF plot: {OUTPUT_PSF}")
    print(f"FITS image: {OUTPUT_FITS}")

    print("\nFirst 10 reconstructed sources:")
    print(
        stars[
            [
                "source_id",
                "ra",
                "dec",
                "V_mag",
                "x_pix",
                "y_pix",
                "model_FWHM_mas",
                "model_FWHM_pix",
            ]
        ].head(10).to_string(index=False)
    )


if __name__ == "__main__":
    main()