"""
JC-V PHOTOMETRIC ZERO POINT CALIBRATION
=======================================

Calibrates a CCD/FITS image to Johnson-Cousins V using Gaia DR3.

Model:

    V = m_inst + ZP

and optionally:

    V = m_inst + ZP + C * (BP-RP)

where

    m_inst = -2.5 log10(flux / EXPTIME)

The Gaia DR3 transformation used here is:

    G - V =
        -0.02704
        + 0.01424 * (BP-RP)
        - 0.21560 * (BP-RP)^2
        + 0.01426 * (BP-RP)^3

This is the Gaia DR3 Johnson-Cousins transformation
for G-V as a function of Gaia BP-RP.

IMPORTANT:
-----------
Do NOT median-filter the science image before aperture
photometry. Filtering changes stellar fluxes.

The code therefore uses the original image for photometry.

Requirements:
    pip install numpy scipy pandas matplotlib astropy astroquery photutils
"""

import argparse
import json
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.stats import sigma_clipped_stats

from astroquery.gaia import Gaia

from photutils.detection import DAOStarFinder
from photutils.aperture import (
    CircularAperture,
    CircularAnnulus,
    aperture_photometry,
)

from scipy.spatial import cKDTree
from scipy.optimize import curve_fit

from photometry import (APERTURE_RADIUS as CALIBRATION_APERTURE_RADIUS,
                        COLOR_MIN, COLOR_MAX, FLUX_BASIS, exposure_seconds,
                        gaia_to_johnson_v, image_sha256, instrumental_magnitude,
                        require_integrated_counts, summarize_zero_point)


# ============================================================
# USER SETTINGS
# ============================================================

parser = argparse.ArgumentParser(description="Calibrate aperture counts/s to estimated Johnson V")
parser.add_argument("--input", default="ref/ref.fits")
parser.add_argument("--output", default="diagnostics/calibration")
parser.add_argument("--exposure-seconds", type=float)
args = parser.parse_args()
FITS_FILE = args.input
OUTPUT_DIR = Path(args.output)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# IMAGE STAR DETECTION
# ============================================================

DETECTION_SIGMA = 4.0

# Approximate stellar FWHM in pixels.
#
# Change this to your actual seeing.
#
# If stars are ~3 pixels wide:
#     FWHM_PIXELS = 3.0
#
FWHM_PIXELS = 3.0


# ============================================================
# APERTURE PHOTOMETRY
# ============================================================

# For FWHM = 3 pixels, a 4 pixel aperture is usually
# more appropriate than 3 pixels.
#
# You can change these.
#
APERTURE_RADIUS = CALIBRATION_APERTURE_RADIUS

ANNULUS_R_IN = 6.0
ANNULUS_R_OUT = 10.0


# ============================================================
# MATCHING
# ============================================================

MATCH_RADIUS_ARCSEC = 1.5


# ============================================================
# GAIA MAGNITUDE RANGE
# ============================================================

# Avoid very bright Gaia stars that are likely to saturate
# the CCD, and avoid very faint stars with noisy aperture flux.
#
# Adjust these depending on your image.
#
GAIA_V_MIN = 10.0
GAIA_V_MAX = 17.0


# ============================================================
# COLOR RANGE
# ============================================================

# COLOR_MIN and COLOR_MAX are shared with the catalog count.


# ============================================================
# GAIA QUALITY
# ============================================================

GAIA_G_SNR_MIN = 50
GAIA_BP_SNR_MIN = 20
GAIA_RP_SNR_MIN = 20

# Gaia astrometric quality.
#
# 1.4 is a common conservative cut.
#
MAX_RUWE = 1.4


# ============================================================
# IMAGE QUALITY
# ============================================================

# Reject stars whose aperture is too close to the image edge.
EDGE_MARGIN_PIXELS = ANNULUS_R_OUT + 2.0

# Reject sources with excessively high local background.
#
# This is mainly useful in crowded fields.
#
MAX_BACKGROUND_SIGMA = 5.0

# Saturation threshold.
#
# If your FITS header contains a useful saturation value,
# the code attempts to use it.
#
# Otherwise this fraction of the image maximum is used.
#
SATURATION_FRACTION = 0.95
# Image-measurement quality cuts.
MIN_IMAGE_SNR = 25.0
MAX_BACKGROUND_SIGMA_MULTIPLE = 5.0
MAX_PEAK_FRACTION_OF_SATURATION = 0.85
# Preliminary Gaussian PSF quality cuts. These are deliberately broad;
# tune them after inspecting the fitted-FWHM distribution for your image.
PSF_STAMP_RADIUS = 5             # fit a (2*radius+1) pixel stamp
PSF_FWHM_MIN = 1.2                # pixels
PSF_FWHM_MAX = 6.0                # pixels
PSF_MAX_ELLIPTICITY = 0.50        # 0 = circular, larger = more elongated
PSF_MAX_RESIDUAL_RMS_MULTIPLE = 4.0


# ============================================================
# BLENDING / ISOLATION
# ============================================================

# Minimum distance to another detected image star.
#
# A calibration star closer than this to another detection
# may have contaminated aperture photometry.
#
MIN_ISOLATION_PIXELS = 8.0


# ============================================================
# ZERO POINT REJECTION
# ============================================================

SIGMA_CLIP = 2.5

MIN_CALIBRATION_STARS = 10


# ============================================================
# OUTPUT FILES
# ============================================================

CSV_FILE = OUTPUT_DIR / "jc_v_calibration_stars.csv"

PLOT_ZP = OUTPUT_DIR / "jc_v_zero_point.png"
PLOT_RESIDUAL = OUTPUT_DIR / "jc_v_residuals.png"
PLOT_IMAGE = OUTPUT_DIR / "jc_v_calibration_stars.png"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def robust_sigma_clip(values, sigma=2.5, iterations=5):

    """
    Robust sigma clipping using the median and MAD.
    """

    values = np.asarray(values, dtype=float)

    good = np.isfinite(values)

    for _ in range(iterations):

        x = values[good]

        if len(x) < 5:
            break

        med = np.median(x)

        mad = np.median(
            np.abs(x - med)
        )

        robust_std = 1.4826 * mad

        if not np.isfinite(robust_std):
            break

        if robust_std <= 1e-10:
            break

        new_good = (
            np.abs(values - med)
            <= sigma * robust_std
        )

        if np.all(new_good == good):
            break

        good &= new_good

    return good


def get_saturation_level(header, image):

    """
    Try to obtain a useful detector saturation level.
    """

    keys = [
        "SATURATE",
        "SATLEVEL",
        "SATURATION",
        "FULLWELL",
    ]

    for key in keys:

        if key in header:

            try:

                value = float(header[key])

                if np.isfinite(value) and value > 0:

                    print(
                        f"Using saturation level from "
                        f"header {key} = {value:.1f}"
                    )

                    return value

            except Exception:
                pass

    finite = image[
        np.isfinite(image)
    ]

    if len(finite) == 0:
        raise RuntimeError(
            "Image contains no finite pixels."
        )

    maximum = np.max(finite)

    saturation = (
        SATURATION_FRACTION
        *
        maximum
    )

    print(
        "No detector saturation keyword found."
    )

    print(
        f"Using conservative saturation threshold "
        f"= {saturation:.1f}"
    )

    return saturation


def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# 1. READ FITS
# ============================================================

print_section("READING FITS")

with fits.open(FITS_FILE) as hdul:

    image = None
    header = None

    for hdu in hdul:

        if (
            hdu.data is not None
            and hdu.data.ndim == 2
        ):

            image = np.asarray(
                hdu.data,
                dtype=np.float64
            )

            header = hdu.header.copy()

            break


if image is None:

    raise RuntimeError(
        "Could not find a 2D image in the FITS file."
    )


print(
    f"Image shape: {image.shape}"
)


ny, nx = image.shape


# ------------------------------------------------------------
# IMPORTANT:
#
# Do NOT median-filter the image.
#
# The original code did:
#
#     image = median_filter(image, size=3)
#
# That modifies stellar fluxes and therefore changes
# the photometry.
#
# ------------------------------------------------------------


finite = np.isfinite(image)

if not np.any(finite):

    raise RuntimeError(
        "Image contains no finite pixels."
    )


image_median = np.nanmedian(
    image
)

image[~finite] = image_median


# ============================================================
# 2. WCS
# ============================================================

print_section("WCS")

wcs = WCS(
    header
)

if not wcs.has_celestial:

    raise RuntimeError(
        "FITS does not contain a valid celestial WCS."
    )


print(wcs)


# ============================================================
# 3. EXPOSURE
# ============================================================

print_section("EXPOSURE")

require_integrated_counts(header)
exptime, exposure_source = exposure_seconds(header, args.exposure_seconds)

print(
    f"Exposure time: {exptime:.3f} seconds"
)


# ============================================================
# 4. SATURATION
# ============================================================

print_section("SATURATION")

saturation_level = get_saturation_level(
    header,
    image
)


# ============================================================
# 5. IMAGE CENTER
# ============================================================

print_section("IMAGE GEOMETRY")

center_x = (
    nx - 1
) / 2.0

center_y = (
    ny - 1
) / 2.0


center = wcs.pixel_to_world(
    center_x,
    center_y
)


print(
    f"Center RA  = {center.ra.deg:.8f} deg"
)

print(
    f"Center Dec = {center.dec.deg:.8f} deg"
)


# ============================================================
# 6. IMAGE CORNERS
# ============================================================

corners_pix = np.array([
    [0, 0],
    [nx - 1, 0],
    [0, ny - 1],
    [nx - 1, ny - 1],
])


corners_sky = wcs.pixel_to_world(
    corners_pix[:, 0],
    corners_pix[:, 1]
)


corner_separations = center.separation(
    corners_sky
)

image_radius = np.max(
    corner_separations
)


width = (
    corners_sky[0]
    .separation(
        corners_sky[1]
    )
)


height = (
    corners_sky[0]
    .separation(
        corners_sky[2]
    )
)


print(
    f"Image width:  {width.to(u.arcmin):.3f}"
)

print(
    f"Image height: {height.to(u.arcmin):.3f}"
)

print(
    f"Corner radius: {image_radius.to(u.arcmin):.3f}"
)


# ============================================================
# 7. PIXEL SCALE
# ============================================================

print_section("PIXEL SCALE")

try:

    cd = wcs.pixel_scale_matrix

    pixel_scale_x = (
        np.sqrt(
            cd[0, 0]**2
            +
            cd[1, 0]**2
        )
        * 3600.0
    )

    pixel_scale_y = (
        np.sqrt(
            cd[0, 1]**2
            +
            cd[1, 1]**2
        )
        * 3600.0
    )

    pixel_scale = np.mean([
        pixel_scale_x,
        pixel_scale_y
    ])

except Exception as e:

    raise RuntimeError(
        f"Could not determine pixel scale: {e}"
    )


print(
    f"Pixel scale X: {pixel_scale_x:.4f} arcsec/pixel"
)

print(
    f"Pixel scale Y: {pixel_scale_y:.4f} arcsec/pixel"
)

print(
    f"Mean scale:    {pixel_scale:.4f} arcsec/pixel"
)


if not np.isfinite(pixel_scale):

    raise RuntimeError(
        "Invalid WCS pixel scale."
    )


# ============================================================
# 8. GAIA DR3 QUERY
# ============================================================

print_section("QUERYING GAIA DR3")

GAIA_SEARCH_RADIUS = (
    image_radius
    +
    2.0 * u.arcmin
)


print(
    f"Search radius: "
    f"{GAIA_SEARCH_RADIUS.to(u.arcmin):.2f}"
)


query = f"""
SELECT
    source_id,
    ra,
    dec,

    phot_g_mean_mag,
    phot_bp_mean_mag,
    phot_rp_mean_mag,

    bp_rp,

    phot_g_mean_flux_over_error,
    phot_bp_mean_flux_over_error,
    phot_rp_mean_flux_over_error,

    phot_bp_rp_excess_factor,

    ruwe

FROM gaiadr3.gaia_source

WHERE 1 = CONTAINS(

    POINT(
        'ICRS',
        ra,
        dec
    ),

    CIRCLE(
        'ICRS',
        {center.ra.deg},
        {center.dec.deg},
        {GAIA_SEARCH_RADIUS.to(u.deg).value}
    )
)

AND phot_g_mean_mag IS NOT NULL
AND phot_bp_mean_mag IS NOT NULL
AND phot_rp_mean_mag IS NOT NULL
AND bp_rp IS NOT NULL

AND phot_g_mean_mag < 18
"""


print(
    "Submitting Gaia query..."
)


job = Gaia.launch_job_async(
    query,
    dump_to_file=False
)


print(
    f"Gaia job ID: {job.jobid}"
)


print(
    "Waiting for Gaia..."
)


gaia = job.get_results()


print(
    f"Gaia returned {len(gaia)} sources."
)


if len(gaia) == 0:

    raise RuntimeError(
        "Gaia returned zero sources."
    )


# ============================================================
# 9. GAIA PHOTOMETRY
# ============================================================

print_section("GAIA PHOTOMETRY")


G = np.asarray(
    gaia["phot_g_mean_mag"],
    dtype=float
)


BP_RP = np.asarray(
    gaia["bp_rp"],
    dtype=float
)

# Keep a consistently named color column for the quality cuts and later plots.
gaia["BP_RP"] = BP_RP


V_gaia = gaia_to_johnson_v(
    G,
    BP_RP
)


gaia["V"] = V_gaia


# ============================================================
# 10. GAIA QUALITY CUTS
# ============================================================

print_section("GAIA QUALITY CUTS")


g_snr = np.asarray(
    gaia[
        "phot_g_mean_flux_over_error"
    ],
    dtype=float
)


bp_snr = np.asarray(
    gaia[
        "phot_bp_mean_flux_over_error"
    ],
    dtype=float
)


rp_snr = np.asarray(
    gaia[
        "phot_rp_mean_flux_over_error"
    ],
    dtype=float
)


ruwe = np.asarray(
    gaia["ruwe"],
    dtype=float
)


good = (

    np.isfinite(
        gaia["V"]
    )

    &

    np.isfinite(
        gaia["BP_RP"]
    )

    &

    (gaia["V"] >= GAIA_V_MIN)

    &

    (gaia["V"] <= GAIA_V_MAX)

    &

    (gaia["BP_RP"] >= COLOR_MIN)

    &

    (gaia["BP_RP"] <= COLOR_MAX)

    &

    (g_snr >= GAIA_G_SNR_MIN)

    &

    (bp_snr >= GAIA_BP_SNR_MIN)

    &

    (rp_snr >= GAIA_RP_SNR_MIN)

    &

    (
        ~np.isfinite(ruwe)
        |
        (ruwe <= MAX_RUWE)
    )
)


gaia = gaia[good]


print(
    f"Gaia stars after quality cuts: "
    f"{len(gaia)}"
)


if len(gaia) < MIN_CALIBRATION_STARS:

    raise RuntimeError(
        "Too few Gaia stars after quality cuts."
    )


# ============================================================
# 11. GAIA -> PIXELS
# ============================================================

print_section("GAIA -> IMAGE PIXELS")


gaia_coords = SkyCoord(
    ra=np.asarray(
        gaia["ra"],
        dtype=float
    ) * u.deg,

    dec=np.asarray(
        gaia["dec"],
        dtype=float
    ) * u.deg,

    frame="icrs"
)


gx, gy = wcs.world_to_pixel(
    gaia_coords
)


inside = (

    np.isfinite(gx)

    &

    np.isfinite(gy)

    &

    (gx >= EDGE_MARGIN_PIXELS)

    &

    (gx < nx - EDGE_MARGIN_PIXELS)

    &

    (gy >= EDGE_MARGIN_PIXELS)

    &

    (gy < ny - EDGE_MARGIN_PIXELS)
)


gaia = gaia[inside]

gx = gx[inside]
gy = gy[inside]


print(
    f"Gaia stars inside image: "
    f"{len(gaia)}"
)


# ============================================================
# 12. DETECT IMAGE STARS
# ============================================================

print_section("DETECTING IMAGE STARS")


mean, median, std = sigma_clipped_stats(
    image,
    sigma=3.0,
    maxiters=5
)


print(
    f"Image median: {median:.3f}"
)

print(
    f"Image sigma:  {std:.3f}"
)


finder = DAOStarFinder(

    threshold=
        DETECTION_SIGMA * std,

    fwhm=
        FWHM_PIXELS,

    exclude_border=True
)


sources = finder(
    image - median
)


if sources is None:

    raise RuntimeError(
        "DAOStarFinder found no stars."
    )


print(
    f"Image detections: {len(sources)}"
)


sx = np.asarray(
    sources["xcentroid"],
    dtype=float
)


sy = np.asarray(
    sources["ycentroid"],
    dtype=float
)


# ============================================================
# 13. IMAGE DETECTION QUALITY
# ============================================================

print_section("IMAGE DETECTION QUALITY")


# DAOStarFinder provides sharpness and roundness.
#
# Use broad cuts rather than aggressive cuts.

sharpness = np.asarray(
    sources["sharpness"],
    dtype=float
)


roundness1 = np.asarray(
    sources["roundness1"],
    dtype=float
)


image_good = (

    np.isfinite(sx)

    &

    np.isfinite(sy)

    &

    np.isfinite(sharpness)

    &

    np.isfinite(roundness1)

)


# Very broad morphology cuts.
#
# These remove obvious cosmic rays / weird detections
# without throwing away normal stars.

image_good &= (
    sharpness > 0.35
)

image_good &= (
    sharpness < 1.0
)

image_good &= (
    np.abs(roundness1) < 0.5
)


sx = sx[image_good]
sy = sy[image_good]


print(
    f"Usable image detections: "
    f"{len(sx)}"
)


# ============================================================
# 14. MATCH GAIA TO IMAGE
# ============================================================

print_section("MATCHING GAIA TO IMAGE")


image_positions = np.column_stack(
    (sx, sy)
)


tree = cKDTree(
    image_positions
)


gaia_positions = np.column_stack(
    (gx, gy)
)


dist_pix, nearest_idx = tree.query(
    gaia_positions,
    distance_upper_bound=(
        MATCH_RADIUS_ARCSEC
        /
        pixel_scale
    )
)


valid = (
    np.isfinite(dist_pix)
    &
    (nearest_idx < len(sx))
)


dist_arcsec = (
    dist_pix
    *
    pixel_scale
)


valid &= (
    dist_arcsec
    <= MATCH_RADIUS_ARCSEC
)


# ------------------------------------------------------------
# Enforce UNIQUE image matches.
#
# Multiple Gaia stars must not be allowed to use the same
# image detection.
# ------------------------------------------------------------

candidate_indices = np.where(
    valid
)[0]


# Sort candidates by distance.
order = candidate_indices[
    np.argsort(
        dist_arcsec[
            candidate_indices
        ]
    )
]


used_image_indices = set()

unique_gaia_indices = []


for i in order:

    image_index = int(
        nearest_idx[i]
    )

    if image_index in used_image_indices:
        continue

    used_image_indices.add(
        image_index
    )

    unique_gaia_indices.append(
        i
    )


unique_gaia_indices = np.asarray(
    unique_gaia_indices,
    dtype=int
)


gaia_match = gaia[
    unique_gaia_indices
]


gx_match = gx[
    unique_gaia_indices
]


gy_match = gy[
    unique_gaia_indices
]


nearest_idx = nearest_idx[
    unique_gaia_indices
]


dist_arcsec = dist_arcsec[
    unique_gaia_indices
]


sx_match = sx[
    nearest_idx
]


sy_match = sy[
    nearest_idx
]


print(
    f"Unique matches: "
    f"{len(gaia_match)}"
)


if len(gaia_match) == 0:

    raise RuntimeError(
        "No Gaia/image matches."
    )


print(
    f"Median match distance: "
    f"{np.median(dist_arcsec):.3f} arcsec"
)


print(
    f"Maximum match distance: "
    f"{np.max(dist_arcsec):.3f} arcsec"
)


# ============================================================
# 15. ISOLATED IMAGE STARS
# ============================================================

print_section("CHECKING STAR ISOLATION")


# Build tree of all image detections.
#
# We reject calibration stars that have another detected
# source too close to them.

all_tree = cKDTree(
    np.column_stack(
        (sx, sy)
    )
)


match_positions = np.column_stack(
    (sx_match, sy_match)
)


neighbors = all_tree.query_ball_point(
    match_positions,
    r=MIN_ISOLATION_PIXELS
)


isolated = np.array([

    len(n) <= 1

    for n in neighbors

])


print(
    f"Isolated matches: "
    f"{np.sum(isolated)}"
)


gaia_match = gaia_match[isolated]

sx_match = sx_match[isolated]
sy_match = sy_match[isolated]

dist_arcsec = dist_arcsec[isolated]


if len(gaia_match) < MIN_CALIBRATION_STARS:

    raise RuntimeError(
        "Too few isolated Gaia/image matches."
    )


# ============================================================
# 16. APERTURE PHOTOMETRY
# ============================================================

print_section("APERTURE PHOTOMETRY")


positions = np.column_stack(
    (sx_match, sy_match)
)


apertures = CircularAperture(
    positions,
    r=APERTURE_RADIUS
)


annulus = CircularAnnulus(
    positions,
    r_in=ANNULUS_R_IN,
    r_out=ANNULUS_R_OUT
)


phot = aperture_photometry(
    image,
    apertures
)


# ============================================================
# 17. LOCAL BACKGROUND
# ============================================================

annulus_masks = annulus.to_mask(
    method="center"
)


background = []
background_std = []


for mask in annulus_masks:

    data = mask.multiply(
        image
    )

    values = data[
        mask.data > 0
    ]

    values = values[
        np.isfinite(values)
    ]


    if len(values) < 10:

        background.append(
            np.nan
        )

        background_std.append(
            np.nan
        )

        continue


    # Sigma clipping in the annulus.
    #
    # This helps reject neighboring stars.

    _, ann_median, ann_std = (
        sigma_clipped_stats(
            values,
            sigma=3.0,
            maxiters=5
        )
    )


    background.append(
        ann_median
    )


    background_std.append(
        ann_std
    )


background = np.asarray(
    background
)


background_std = np.asarray(
    background_std
)


# ============================================================
# 18. BACKGROUND-SUBTRACTED FLUX
# ============================================================

aperture_area = (
    apertures.area
)


raw_flux = np.asarray(
    phot["aperture_sum"],
    dtype=float
)


flux = (
    raw_flux
    -
    background * aperture_area
)


# ============================================================
# 19. SATURATION TEST
# ============================================================

# Estimate peak pixel in each aperture.
#
# This is deliberately done directly from the image.

peak_values = []


for x, y in zip(
    sx_match,
    sy_match
):

    x0 = int(
        round(x)
    )

    y0 = int(
        round(y)
    )


    x1 = max(
        0,
        x0 - int(APERTURE_RADIUS)
    )

    x2 = min(
        nx,
        x0 + int(APERTURE_RADIUS) + 1
    )


    y1 = max(
        0,
        y0 - int(APERTURE_RADIUS)
    )

    y2 = min(
        ny,
        y0 + int(APERTURE_RADIUS) + 1
    )


    stamp = image[
        y1:y2,
        x1:x2
    ]


    if stamp.size == 0:

        peak_values.append(
            np.nan
        )

    else:

        peak_values.append(
            np.nanmax(stamp)
        )


peak_values = np.asarray(
    peak_values
)


not_saturated = (
    np.isfinite(peak_values)
    &
    (peak_values < MAX_PEAK_FRACTION_OF_SATURATION * saturation_level)
)


print(
    f"Unsaturated stars: "
    f"{np.sum(not_saturated)}"
)


# ============================================================
# PRELIMINARY GAUSSIAN PSF FITS
# ============================================================
print_section("GAUSSIAN PSF QUALITY")

def gaussian_2d(coords, amplitude, x0, y0, sigma_x, sigma_y, background_level):
    """Axis-aligned elliptical 2D Gaussian plus constant background."""
    x, y = coords
    model = background_level + amplitude * np.exp(
        -0.5 * (((x - x0) / sigma_x) ** 2 + ((y - y0) / sigma_y) ** 2)
    )
    return np.asarray(model).ravel()

psf_fwhm = np.full(len(sx_match), np.nan, dtype=float)
psf_ellipticity = np.full(len(sx_match), np.nan, dtype=float)
psf_residual_rms = np.full(len(sx_match), np.nan, dtype=float)
psf_fit_ok = np.zeros(len(sx_match), dtype=bool)
radius = int(PSF_STAMP_RADIUS)
axis = np.arange(-radius, radius + 1, dtype=float)
grid_x, grid_y = np.meshgrid(axis, axis)
for i, (x, y) in enumerate(zip(sx_match, sy_match)):
    cx, cy = int(round(x)), int(round(y))
    x1, x2 = cx - radius, cx + radius + 1
    y1, y2 = cy - radius, cy + radius + 1
    # Reject edge stamps instead of fitting incomplete profiles.
    if x1 < 0 or y1 < 0 or x2 > nx or y2 > ny:
        continue
    stamp = np.asarray(image[y1:y2, x1:x2], dtype=float)
    if stamp.shape != grid_x.shape or not np.all(np.isfinite(stamp)):
        continue
    # Estimate local background from stamp border and initialize the fit.
    border = np.concatenate((stamp[0, :], stamp[-1, :], stamp[:, 0], stamp[:, -1]))
    bg0 = float(np.median(border))
    amp0 = float(np.nanmax(stamp) - bg0)
    if not np.isfinite(amp0) or amp0 <= 0:
        continue
    # Coordinates are relative to the rounded centroid, improving numerical stability.
    try:
        popt, _ = curve_fit(
            gaussian_2d,
            (grid_x, grid_y),
            stamp.ravel(),
            p0=(amp0, x - cx, y - cy, FWHM_PIXELS / 2.355,
                FWHM_PIXELS / 2.355, bg0),
            bounds=(
                (0.0, -2.0, -2.0, 0.4, 0.4, -np.inf),
                (np.inf, 2.0, 2.0, 5.0, 5.0, np.inf),
            ),
            maxfev=3000,
        )
        amplitude, xoff, yoff, sig_x, sig_y, bg_fit = popt
        if sig_x <= 0 or sig_y <= 0:
            continue
        fwhm_x = 2.354820045 * sig_x
        fwhm_y = 2.354820045 * sig_y
        psf_fwhm[i] = 0.5 * (fwhm_x + fwhm_y)
        psf_ellipticity[i] = 1.0 - min(sig_x, sig_y) / max(sig_x, sig_y)
        model_stamp = gaussian_2d((grid_x, grid_y), *popt).reshape(stamp.shape)
        psf_residual_rms[i] = float(np.sqrt(np.mean((stamp - model_stamp) ** 2)))
        psf_fit_ok[i] = np.all(np.isfinite(popt)) and np.isfinite(psf_residual_rms[i])
    except (RuntimeError, ValueError, FloatingPointError):
        continue
# Use the measured local background noise to avoid accepting badly fit profiles.
psf_good = (
    psf_fit_ok
    & (psf_fwhm >= PSF_FWHM_MIN)
    & (psf_fwhm <= PSF_FWHM_MAX)
    & (psf_ellipticity <= PSF_MAX_ELLIPTICITY)
    & np.isfinite(background_std)
    & (psf_residual_rms <= PSF_MAX_RESIDUAL_RMS_MULTIPLE * np.maximum(background_std, 1e-12))
)
print(f"Successful Gaussian PSF fits: {np.sum(psf_fit_ok)} / {len(sx_match)}")
print(f"Sources passing PSF quality cuts: {np.sum(psf_good)} / {len(sx_match)}")
if np.any(np.isfinite(psf_fwhm)):
    print(f"Median fitted FWHM: {np.nanmedian(psf_fwhm):.2f} pixels")

# ============================================================
# 20. VALID PHOTOMETRY
# ============================================================

valid_phot = (

    np.isfinite(flux)

    &

    (flux > 0)

    &

    np.isfinite(background)

    &

    np.isfinite(background_std)

    &

    not_saturated
    &
    psf_good
    &
    (peak_values < MAX_PEAK_FRACTION_OF_SATURATION * saturation_level)
    &
    (background_std <= MAX_BACKGROUND_SIGMA_MULTIPLE * std)
    &
    (
        flux / np.sqrt(
            np.maximum(flux, 1.0)
            + apertures.area * np.maximum(background_std, 0.0)**2
        ) >= MIN_IMAGE_SNR
    )
)


gaia_match = gaia_match[
    valid_phot
]


sx_match = sx_match[
    valid_phot
]


sy_match = sy_match[
    valid_phot
]


dist_arcsec = dist_arcsec[
    valid_phot
]


flux = flux[
    valid_phot
]


background = background[
    valid_phot
]


background_std = background_std[
    valid_phot
]


peak_values = peak_values[
    valid_phot
]


print(
    f"Stars passing flux, saturation, background, SNR, and PSF cuts: "
    f"{len(flux)}"
)


if len(flux) < MIN_CALIBRATION_STARS:

    raise RuntimeError(
        "Too few usable photometric stars."
    )


# ============================================================
# 21. INSTRUMENTAL MAGNITUDE
# ============================================================

m_inst = instrumental_magnitude(flux, exptime)


V = np.asarray(
    gaia_match["V"],
    dtype=float
)


color = np.asarray(
    gaia_match["BP_RP"],
    dtype=float
)


zp_individual = (
    V - m_inst
)


# ============================================================
# 22. INITIAL MAGNITUDE-BASED CLEANING
# ============================================================

print_section("INITIAL ZERO POINT CLEANING")


# Very faint image stars tend to have much noisier
# aperture photometry.
#
# Instead of trusting all Gaia stars equally, calculate
# the preliminary ZP and reject extreme values.

good = robust_sigma_clip(
    zp_individual,
    sigma=3.0,
    iterations=5
)


print(
    f"After initial ZP clipping: "
    f"{np.sum(good)}"
)


V = V[good]

color = color[good]

m_inst = m_inst[good]

zp_individual = zp_individual[good]

sx_match = sx_match[good]

sy_match = sy_match[good]

dist_arcsec = dist_arcsec[good]

flux = flux[good]

background = background[good]

background_std = background_std[good]

peak_values = peak_values[good]

gaia_match = gaia_match[good]


if len(zp_individual) < MIN_CALIBRATION_STARS:

    raise RuntimeError(
        "Too few stars after initial zero-point clipping."
    )


# ============================================================
# 23. FIT COLOR TERM
# ============================================================

print_section("JC-V COLOR TERM")


y = (
    V
    -
    m_inst
)


A = np.column_stack(
    (
        np.ones(len(color)),
        color
    )
)


coeff, residuals, rank, singular = (
    np.linalg.lstsq(
        A,
        y,
        rcond=None
    )
)


zp_color = coeff[0]

color_term = coeff[1]


model = (
    zp_color
    +
    color_term * color
)


residual = (
    y
    -
    model
)


# ============================================================
# 24. ITERATIVE COLOR-MODEL CLIPPING
# ============================================================

print(
    "Performing iterative color-model clipping..."
)


for iteration in range(5):

    good = robust_sigma_clip(
        residual,
        sigma=SIGMA_CLIP,
        iterations=3
    )


    if np.sum(good) == len(residual):
        break


    V = V[good]

    color = color[good]

    m_inst = m_inst[good]

    zp_individual = zp_individual[good]

    sx_match = sx_match[good]

    sy_match = sy_match[good]

    dist_arcsec = dist_arcsec[good]

    flux = flux[good]

    background = background[good]

    background_std = background_std[good]

    peak_values = peak_values[good]

    gaia_match = gaia_match[good]


    y = (
        V
        -
        m_inst
    )


    A = np.column_stack(
        (
            np.ones(len(color)),
            color
        )
    )


    coeff, _, _, _ = np.linalg.lstsq(
        A,
        y,
        rcond=None
    )


    zp_color = coeff[0]

    color_term = coeff[1]


    model = (
        zp_color
        +
        color_term * color
    )


    residual = (
        y
        -
        model
    )


    print(
        f"Iteration {iteration + 1}: "
        f"{len(residual)} stars"
    )


if len(residual) < MIN_CALIBRATION_STARS:

    raise RuntimeError(
        "Too few stars after color-model clipping."
    )


# ============================================================
# 25. SIMPLE ZERO POINT
# ============================================================

print_section("FINAL ZERO POINT")


zp = np.median(
    zp_individual
)


zp_mean = np.mean(
    zp_individual
)


zp_std = np.std(
    zp_individual,
    ddof=1
)


zp_sem = (
    zp_std
    /
    np.sqrt(
        len(zp_individual)
    )
)


# ============================================================
# 26. COLOR MODEL SCATTER
# ============================================================

color_scatter = np.std(
    residual,
    ddof=1
)


color_rms = np.sqrt(
    np.mean(
        residual**2
    )
)


# ============================================================
# 27. PRINT RESULTS
# ============================================================

print(
    f"Calibration stars: {len(zp_individual)}"
)


print()

print(
    f"Median ZP:       {zp:.5f} mag"
)


print(
    f"Mean ZP:         {zp_mean:.5f} mag"
)


print(
    f"ZP scatter:      {zp_std:.5f} mag"
)


print(
    f"ZP SEM:          {zp_sem:.5f} mag"
)


print()

print(
    f"Color ZP:        {zp_color:.5f} mag"
)


print(
    f"Color coefficient: {color_term:.5f}"
)


print(
    f"Color scatter:    {color_scatter:.5f} mag"
)


print(
    f"Color RMS:        {color_rms:.5f} mag"
)


# ============================================================
# 28. SAVE CALIBRATION STARS
# ============================================================

print_section("SAVING CALIBRATION STARS")


calibration = pd.DataFrame({

    "x_pixel":
        sx_match,

    "y_pixel":
        sy_match,

    "ra_deg":
        np.asarray(
            gaia_match["ra"],
            dtype=float
        ),

    "dec_deg":
        np.asarray(
            gaia_match["dec"],
            dtype=float
        ),

    "source_id":
        np.asarray(
            gaia_match["source_id"]
        ),

    "gaia_G":
        np.asarray(
            gaia_match[
                "phot_g_mean_mag"
            ],
            dtype=float
        ),

    "gaia_BP":
        np.asarray(
            gaia_match[
                "phot_bp_mean_mag"
            ],
            dtype=float
        ),

    "gaia_RP":
        np.asarray(
            gaia_match[
                "phot_rp_mean_mag"
            ],
            dtype=float
        ),

    "V_gaia":
        V,

    "BP_RP":
        color,

    "flux":
        flux,

    "instrumental_mag":
        m_inst,

    "zero_point":
        zp_individual,

    "match_distance_arcsec":
        dist_arcsec,

    "background":
        background,

    "background_sigma":
        background_std,

    "peak_pixel":
        peak_values,

    "residual":
        residual,
})


calibration.to_csv(
    CSV_FILE,
    index=False
)


summary = dict(summarize_zero_point(zp_individual),
               flux_basis=FLUX_BASIS, calibration_model="median_no_color_term",
               aperture_radius_pixels=APERTURE_RADIUS,
               exposure_seconds=exptime, exposure_source=exposure_source,
               image_path=str(FITS_FILE), image_sha256=image_sha256(FITS_FILE),
               image_shape=[ny, nx], bunit=str(header.get("BUNIT", "")),
               calibration_csv=str(CSV_FILE), calibration_csv_sha256=image_sha256(CSV_FILE),
               color_min=COLOR_MIN, color_max=COLOR_MAX)
summary_path = OUTPUT_DIR / "calibration.json"
summary_path.write_text(json.dumps(summary, indent=2))
print(f"Saved {summary_path}")
print(f"Bootstrap median ZP random error: {summary['zero_point_random_error_mag']:.5f} mag")


print(
    f"Saved {CSV_FILE}"
)


# ============================================================
# 29. ZERO POINT VS COLOR
# ============================================================

plt.figure(
    figsize=(9, 6)
)


plt.scatter(
    color,
    zp_individual,
    s=30,
    alpha=0.65,
    label="Calibration stars"
)


x_plot = np.linspace(
    np.min(color),
    np.max(color),
    300
)


plt.plot(
    x_plot,

    zp_color
    +
    color_term * x_plot,

    color="red",
    linewidth=2,

    label=(
        f"Color fit\n"
        f"ZP={zp_color:.4f}, "
        f"C={color_term:.4f}"
    )
)


plt.axhline(
    zp,
    color="black",
    linestyle="--",

    label=(
        f"Median ZP={zp:.4f}"
    )
)


plt.xlabel(
    "Gaia BP − RP"
)


plt.ylabel(
    "V − instrumental magnitude"
)


plt.title(
    "JC-V Photometric Zero Point"
)


plt.grid(
    alpha=0.3
)


plt.legend()


plt.tight_layout()


plt.savefig(
    PLOT_ZP,
    dpi=200
)


plt.close()


# ============================================================
# 30. RESIDUAL PLOT
# ============================================================

plt.figure(
    figsize=(9, 6)
)


plt.scatter(
    color,
    residual,
    s=30,
    alpha=0.65
)


plt.axhline(
    0,
    color="black",
    linestyle="--",
    linewidth=1.5
)


plt.xlabel(
    "Gaia BP − RP"
)


plt.ylabel(
    "Residual [mag]"
)


plt.title(
    "JC-V Calibration Residuals"
)


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.savefig(
    PLOT_RESIDUAL,
    dpi=200
)


plt.close()


# ============================================================
# 31. IMAGE WITH CALIBRATION STARS
# ============================================================

vmin, vmax = np.percentile(
    image,
    [1, 99.5]
)


plt.figure(
    figsize=(10, 10)
)


plt.imshow(
    image,
    origin="lower",
    cmap="gray",
    vmin=vmin,
    vmax=vmax
)


plt.scatter(
    sx_match,
    sy_match,

    facecolors="none",

    edgecolors="red",

    s=80,

    linewidths=1.2
)


# ------------------------------------------------------------
# Do NOT label every star.
#
# Your previous plot became unreadable because thousands
# of labels were drawn.
#
# Label only the brightest ~30 calibration stars.
# ------------------------------------------------------------

brightest = np.argsort(
    V
)[:30]


for i in brightest:

    plt.text(

        sx_match[i] + 5,

        sy_match[i] + 5,

        f"{V[i]:.2f}",

        color="yellow",

        fontsize=8
    )


plt.xlabel(
    "X [pixel]"
)


plt.ylabel(
    "Y [pixel]"
)


plt.title(
    f"JC-V Gaia Calibration Stars\n"
    f"ZP = {zp:.4f} mag, "
    f"N = {len(zp_individual)}"
)


plt.tight_layout()


plt.savefig(
    PLOT_IMAGE,
    dpi=200
)


plt.close()


# ============================================================
# 32. FINAL REPORT
# ============================================================

print_section(
    "FINAL JC-V PHOTOMETRIC CALIBRATION"
)


print()

print(
    "Simple zero point:"
)


print(
    f"    V = m_inst + {zp:.5f}"
)


print()

print(
    "Color-dependent calibration:"
)


print(
    f"    V = m_inst "
    f"+ {zp_color:.5f}"
    f" + ({color_term:.5f})*(BP-RP)"
)


print()

print(
    f"Median zero point:     {zp:.5f} mag"
)


print(
    f"Star-to-star scatter:   {zp_std:.5f} mag"
)


print(
    f"Standard error:         {zp_sem:.5f} mag"
)


print(
    f"Color coefficient:      {color_term:.5f}"
)


print(
    f"Color-model scatter:    {color_scatter:.5f} mag"
)


print(
    f"Number of standards:    {len(zp_individual)}"
)


print()

print(
    "Output files:"
)


print(
    f"    {CSV_FILE}"
)


print(
    f"    {PLOT_ZP}"
)


print(
    f"    {PLOT_RESIDUAL}"
)


print(
    f"    {PLOT_IMAGE}"
)


print()

print(
    "=" * 70
)