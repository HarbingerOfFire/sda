"""Shared optional FITS image reader; no Astropy import at package import."""
from pathlib import Path

import numpy as np


def read_image(path, *, hdu=None):
    """Return copied pixels and header from a selected or first 2D image HDU."""
    try:
        from astropy.io import fits
    except ImportError as exc:
        raise ImportError("FITS input requires Astropy; install the fits extra from the repository: pip install '.[fits]'") from exc
    with fits.open(Path(path),memmap=False) as hdul:
        if hdu is None:
            selected=next((x for x in hdul if getattr(x,"data",None) is not None and x.data.ndim==2),None)
            if selected is None:
                raise ValueError("FITS contains no two-dimensional image HDU")
        else:
            selected=hdul[hdu]
            if getattr(selected,"data",None) is None or selected.data.ndim!=2:
                raise ValueError("selected HDU is not a two-dimensional image")
        image=np.array(selected.data,copy=True)
        header=selected.header.copy()
    return image,header
