import numpy as np
from scipy import optimize
from . import kernel

DEFAULT_FIT_MAX_NFEV = 10000

def guassian_psf(img: np.ndarray, x0, y0):
    halfwidth=7

    x0i, y0i = int(round(x0)), int(round(y0))
    x1, x2 = x0i-halfwidth, x0i+halfwidth+1
    y1, y2 = y0i-halfwidth, y0i+halfwidth+1

    x1, y1 = max(x1, 0), max(y1,0)
    x2, y2 = min(x2, img.shape[1]), min(y2, img.shape[0])

    cutout = img[y1:y2, x1:x2]
    if cutout.size==0: 
        return None
    
    y,x = np.mgrid[0:cutout.shape[0], 0:cutout.shape[1]]

    amp_guess = cutout.max() - np.median(cutout)
    xo_guess, yo_guess = np.unravel_index(np.argmax(cutout), cutout.shape)[::-1]
    p0 = (amp_guess, xo_guess, yo_guess, 2.0, 2.0, 0.0, np.median(cutout))

    try:
        popt, _ = optimize.curve_fit(kernel.twoD_Gaussian,
                                     (x,y),
                                     cutout.ravel(),
                                     p0=p0,
                                     maxfev=10000)
    except RuntimeError:
        return None
    
    amp, xo, yo, sigx, sigy, theta, offset = popt
    return x1+xo, y1+yo, amp, sigx, sigy, theta, offset

def moffat_psf(img: np.ndarray, x0, y0, *, diagnostics=None,
               max_nfev=DEFAULT_FIT_MAX_NFEV):
    """Return the original fit tuple or None; optionally populate diagnostics.

    SciPy status reports numerical termination, not physical fit quality.
    Failure evaluations are unavailable when curve_fit raises an exception.
    max_nfev caps solver-reported function evaluations, not wall-clock time.
    """
    if (not isinstance(max_nfev, (int, np.integer))
            or isinstance(max_nfev, (bool, np.bool_)) or max_nfev < 1):
        raise ValueError("max_nfev must be a positive integer")
    halfwidth = 7

    x0i, y0i = int(round(x0)), int(round(y0))
    x1, x2 = x0i - halfwidth, x0i + halfwidth + 1
    y1, y2 = y0i - halfwidth, y0i + halfwidth + 1

    # Clip to image boundaries
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, img.shape[1]), min(y2, img.shape[0])

    cutout = img[y1:y2, x1:x2]

    if cutout.size == 0:
        if diagnostics is not None:
            diagnostics.update(status="empty_cutout", message="Empty fit cutout")
        return None

    # Coordinate grid
    y, x = np.mgrid[0:cutout.shape[0], 0:cutout.shape[1]]

    # Initial guesses
    background = np.median(cutout)
    amp_guess = cutout.max() - background

    yo_guess, xo_guess = np.unravel_index(
        np.argmax(cutout),
        cutout.shape
    )

    alpha_x_guess = 2.0
    alpha_y_guess = 2.0
    beta_guess = 2.5
    theta_guess = 0.0

    p0 = (
        amp_guess,
        xo_guess,
        yo_guess,
        alpha_x_guess,
        alpha_y_guess,
        beta_guess,
        theta_guess,
        background
    )

    # Bounds help prevent pathological Moffat solutions
    lower = (
        0,                  # amp
        0,                  # xo
        0,                  # yo
        0.1,                # alpha_x
        0.1,                # alpha_y
        1.01,               # beta
        -np.pi / 2,         # theta
        -np.inf             # offset
    )

    upper = (
        np.inf,             # amp
        cutout.shape[1],    # xo
        cutout.shape[0],    # yo
        halfwidth * 2,      # alpha_x
        halfwidth * 2,      # alpha_y
        20.0,               # beta
        np.pi / 2,          # theta
        np.inf              # offset
    )

    try:
        result = optimize.curve_fit(
            kernel.twoD_Moffat,
            (x, y),
            cutout.ravel(),
            p0=p0,
            bounds=(lower, upper),
            maxfev=max_nfev,
            full_output=diagnostics is not None
        )
    except (RuntimeError, ValueError) as exc:
        if diagnostics is not None:
            diagnostics.update(status=type(exc).__name__, message=str(exc))
        return None

    popt, covariance = result[:2]
    if diagnostics is not None:
        _, _, info, message, ier = result
        diagnostics.update(status="converged", nfev=int(info["nfev"]),
                           ier=int(ier), message=str(message),
                           covariance_finite=bool(np.isfinite(covariance).all()))

    amp, xo, yo, alpha_x, alpha_y, beta, theta, offset = popt

    return (
        x1 + xo,
        y1 + yo,
        amp,
        alpha_x,
        alpha_y,
        beta,
        theta,
        offset
    )
