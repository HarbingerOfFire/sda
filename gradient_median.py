# Local Imports
from util import mad_std, get_first_img

# Package Imports
import numpy as np
from scipy.ndimage import sobel, median_filter

def gradient_median(image: str):
    k_sigma=5.0
    radius=3

    #open fits file and find the image HDU
    img, header = get_first_img(image)

    img_float64 = img.astype(np.float64)

    #apply sobel-hypot gradient
    gx = sobel(img_float64, axis=0, mode="mirror")
    gy = sobel(img_float64, axis=1, mode="mirror")
    grad = np.hypot(gx, gy)

    sigma = mad_std(img_float64)
    threshold_value = k_sigma*sigma

    med_img = median_filter(grad, size=2*radius+1, mode="mirror")
    #mask = grad > threshold_value

    #out = img_float64.copy()
    #out[mask]=med_img[mask]

    return med_img,header

if __name__=="__main__":
    from astropy.io import fits
    data, hdr = gradient_median("your_image.fits")
    fits.writeto('output_file.fits', data, header=hdr, overwrite=True)