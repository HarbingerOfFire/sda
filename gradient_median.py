"""Historical FITS entry point; the array processing now lives in SDA."""
from util import get_first_img
from sda._preprocessing import preprocessing

def gradient_median(image: str):
    img, header = get_first_img(image)
    return preprocessing(img), header

if __name__=="__main__":
    from astropy.io import fits
    data, hdr = gradient_median("your_image.fits")
    fits.writeto("output_file.fits", data, header=hdr, overwrite=True)
