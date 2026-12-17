"""Independent detection stages; coordinates are (y, x) until PSF fitting."""
import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve
import kernel
import psf_fit

def detect_gabor(image, orientations=18, threshold=0.5):
    thetas = np.linspace(0, 2*np.pi, orientations)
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
    
    threshold_mask = energy > threshold * bkg_sigma
    
    detected = local_max & threshold_mask
    
    labels, nstars = ndimage.label(detected)
    rough_centroids = ndimage.center_of_mass(energy, labels, range(1, nstars + 1))
    return rough_centroids

def detect_fft(image, psf_fwhm=3.0, psf_beta=3.0, psf_size=15, threshold=3.0):
    # Convert FWHM -> Moffat alpha
    psf_alpha = psf_fwhm / (2.0 * np.sqrt(2.0**(1.0 / psf_beta) - 1.0))
    
    # Size of PSF template
    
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
    fft_threshold = fft_median + threshold * fft_sigma
    
    fft_threshold_mask = fft_response > fft_threshold
    
    fft_detected = fft_local_max & fft_threshold_mask
    
    # Label FFT detections
    fft_labels, fft_nstars = ndimage.label(fft_detected)
    
    fft_centroids = ndimage.center_of_mass(
        fft_response,
        fft_labels,
        range(1, fft_nstars + 1)
    )
    return fft_centroids

def match_candidates(rough_centroids, fft_centroids, match_radius=2.0):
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
    return matched_centroids

def fit_candidates(image, matched_centroids):
    fit_results = []
    for (y,x) in matched_centroids:
        res = psf_fit.moffat_psf(image, x, y)
        if res is not None:
            fit_results.append(res)
    return fit_results

def deduplicate(fit_results):
    merged = []
    sort_results = sorted(fit_results, key=lambda r: r[2], reverse=True)
    for r in sort_results:
        x, y, _, sigx, sigy, *_ = r
        std = np.mean([sigx, sigy])
        if all(np.hypot(x-mx, y-my) > std for mx,my, *_ in merged):
            merged.append(r)
    return merged

def exclude_boundary(points, shape, margin=0):
    if margin == 0:
        return points
    h, w = shape
    return [(y, x) for y, x in points
            if margin <= y < h-margin and margin <= x < w-margin]
