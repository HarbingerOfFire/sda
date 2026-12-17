import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve
import matplotlib.pyplot as plt

import util, kernel, psf_fit, gradient_median as gm

# Keep the source image consistent across detection and the diagnostic overlay.
FITS_FILE = "ref/ref.fits"

image, header = gm.gradient_median(FITS_FILE)

#image, header = util.get_first_img(FITS_FILE)

thetas = np.linspace(0, 2*np.pi, 18)
responses = [ndimage.convolve(image, kernel.twoD_gabor(theta=t), mode='reflect')
             for t in thetas]
energy = np.sqrt(np.sum([r**2 for r in responses], axis=0))

bkg_sigma = np.std(energy)

neighborhood = ndimage.generate_binary_structure(2, 2)

local_max = (
    energy ==
    ndimage.maximum_filter(
        energy,
        footprint=neighborhood
    )
)

threshold_mask = energy > 0.5 * bkg_sigma

detected = local_max & threshold_mask

labels, nstars = ndimage.label(detected)
rough_centroids = ndimage.center_of_mass(energy, labels, range(1, nstars + 1))

print(f"# of Gabor centroids: {len(rough_centroids)}")

# ============================================================
# FFT / PSF MATCHED-FILTER DETECTOR
# ============================================================

# Approximate stellar PSF parameters.
# These should roughly describe the stars in your image.
psf_fwhm = 3.0
psf_beta = 3.0

# Convert FWHM -> Moffat alpha
psf_alpha = psf_fwhm / (2.0 * np.sqrt(2.0**(1.0 / psf_beta) - 1.0))

# Size of PSF template
psf_size = 15
half = psf_size // 2

yy, xx = np.mgrid[-half:half+1, -half:half+1]
rr2 = xx**2 + yy**2

# Moffat PSF
psf_template = (
    1.0 + rr2 / psf_alpha**2
) ** (-psf_beta)

# Remove any DC/background component
psf_template -= np.mean(psf_template)

# Normalize
psf_norm = np.sqrt(np.sum(psf_template**2))
if psf_norm > 0:
    psf_template /= psf_norm

# FFT correlation / matched filter
#
# fftconvolve performs the convolution in Fourier space.
# Since the PSF is symmetric, flipping it is unnecessary here.
fft_response = fftconvolve(
    image,
    psf_template,
    mode="same"
)

# Robust estimate of the background/noise in the matched-filter image
fft_median = np.median(fft_response)
fft_mad = np.median(np.abs(fft_response - fft_median))
fft_sigma = 1.4826 * fft_mad

# Detect local maxima
fft_neighborhood = ndimage.generate_binary_structure(2, 2)

fft_local_max = (
    fft_response ==
    ndimage.maximum_filter(
        fft_response,
        footprint=fft_neighborhood
    )
)

# Detection threshold
fft_threshold = fft_median + 3.0 * fft_sigma

fft_threshold_mask = fft_response > fft_threshold

fft_detected = fft_local_max & fft_threshold_mask

# Label FFT detections
fft_labels, fft_nstars = ndimage.label(fft_detected)

fft_centroids = ndimage.center_of_mass(
    fft_response,
    fft_labels,
    range(1, fft_nstars + 1)
)

print(f"# of FFT candidates: {len(fft_centroids)}")

# ============================================================
# MATCH GABOR AND FFT CANDIDATES
# ============================================================

# Maximum distance between a Gabor candidate and FFT candidate
match_radius = 2.0

matched_centroids = []

for gy, gx in rough_centroids:

    for fy, fx in fft_centroids:

        distance = np.hypot(
            gx - fx,
            gy - fy
        )

        if distance <= match_radius:
            matched_centroids.append((gy, gx))
            break

print(f"# of Gabor/FFT matched candidates: {len(matched_centroids)}")

fit_results = []
for (y,x) in matched_centroids:
    res = psf_fit.moffat_psf(image, x, y)
    if res is not None:
        fit_results.append(res)

merged = []
sort_results = sorted(fit_results, key=lambda r: r[2], reverse=True)
for r in sort_results:
    x, y, _, sigx, sigy, *_ = r
    std = np.mean([sigx, sigy])
    if all(np.hypot(x-mx, y-my) > std for mx,my, *_ in merged):
        merged.append(r)


print(f"# of stars detected: {len(merged)}")

from matplotlib.patches import Circle

# Plot image
fig, ax = plt.subplots(figsize=(10, 10))

display_image, _ = util.get_first_img(FITS_FILE)
vmin, vmax = np.percentile(display_image, [95, 99.7])

ax.imshow(
    display_image,
    cmap="gray",
    origin="lower",
    vmin=vmin,
    vmax=vmax
)
ax.set_aspect('equal')

# Plot every detected star
for r in merged:
    x, y, amp, sigx, sigy, beta, theta, offset = r

    radius=np.mean([sigx, sigy])

    # Center point
    ax.plot(x, y, "r.", markersize=5)

    # FWHM/2 ring
    ring = Circle(
        (x, y),
        radius,
        fill=False,
        color="red",
        linewidth=1
    )
    ax.add_patch(ring)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title(f"Detected stars: {len(merged)}")

plt.show()