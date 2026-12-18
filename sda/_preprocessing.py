"""Canonical validated gradient-median preprocessing."""
import numpy as np
from scipy.ndimage import median_filter, sobel

def preprocessing(image):
    # Exact gradient_median operations on the raw float array; verify the
    # unmodified-image outputs against the saved detector before injections.
    a = np.asarray(image, dtype=np.float64)
    return median_filter(np.hypot(sobel(a, axis=0, mode="mirror"),
                                 sobel(a, axis=1, mode="mirror")),
                         size=7, mode="mirror")


