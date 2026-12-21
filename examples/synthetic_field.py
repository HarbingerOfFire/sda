"""Reproducible, offline smoke example using simulated integrated counts.

This is an installation/functionality check, not a scientific benchmark.
Run from any directory after installing the library.
"""
import numpy as np
from scipy.spatial.distance import cdist

from sda import DetectionConfig, detect_stars


def main():
    rng = np.random.default_rng(1221)
    y, x = np.mgrid[:192, :192]
    image = rng.normal(500.0, 10.0, x.shape)
    centers = np.array([(cx + 0.23, cy + 0.15)
                        for cy in (35, 80, 125, 160)
                        for cx in (35, 80, 125, 160)])
    # Independent sampled Moffat profiles; deliberately not calling an internal
    # SDA fitter/rendering function to construct the input.
    beta, fwhm = 3.0, 3.0
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    for cx, cy in centers:
        image += 600.0 * (1.0 + ((x - cx)**2 + (y - cy)**2) / alpha**2)**(-beta)
    result = detect_stars(image, config=DetectionConfig(background_sigma=10.0))
    model = result.reconstruct()
    if not len(result.stars):
        raise AssertionError("No stars detected in the bright synthetic field")
    nearest = cdist(centers, result.positions).min(axis=1)
    recovered = int(np.sum(nearest <= 2.0))
    if recovered < 12:
        raise AssertionError(f"Expected at least 12 of 16 isolated bright sources, got {recovered}")
    if model.shape != image.shape or not np.isfinite(model).all():
        raise AssertionError("Reconstruction is not a finite image of the input shape")
    print(f"Selected models: {len(result.stars)}; synthetic positions within 2 px: {recovered}/16")
    print(f"Reconstructed shape: {model.shape}")


if __name__ == "__main__":
    main()
