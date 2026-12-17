import numpy as np
from astropy.io import fits

import matplotlib.pyplot as plt

def find_image_hdu(hdul: fits.HDUList):
    """
    Find the first HDU in an HDUList that contains a 2D image array.
    Returns (index, hdu). Raises ValueError if none found.
    """
    for i, hdu in enumerate(hdul):
        if hasattr(hdu, "data") and hdu.data is not None and hdu.data.ndim == 2:
            return i, hdu
    raise ValueError("No 2D image HDU found in FITS file.")

def get_first_img(image: str):
    """Open a FITS file and return the data and header of the first image HDU."""
    with fits.open(image) as hdul:
        _, hdu = find_image_hdu(hdul)
        img = hdu.data
        header = hdu.header.copy()
    return img, header

def mad_std(arr:np.ndarray):
    """Robust sigma estimator from median absolute deviation (MAD)."""
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    return 1.4826 * mad  # convert MAD → std for normal distribution

def visualize(arr:np.ndarray, color:str = "gray"):
    plt.imshow(arr, cmap=color)
    plt.colorbar(label="Intensity")
    plt.show()
    return plt