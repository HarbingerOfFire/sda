import numpy as np

def twoD_gabor(sigma:float=0.6, theta: float = 0):
    n_std=2
    
    x_max = y_max = int(np.ceil(max(1, n_std*sigma)))
    x,y = np.meshgrid(np.arange(-x_max, x_max+1),
                      np.arange(-y_max, y_max+1))
    
    x_theta =  x*np.cos(theta)+y*np.sin(theta)
    y_theta = -x*np.sin(theta)+y*np.cos(theta)

    gb = np.exp(-0.5 * (x_theta**2 / sigma**2 + y_theta**2 / sigma**2)) * \
    np.cos((2.0 * np.pi / 6.0) * x_theta)
    gb -= gb.mean()
    gb /= np.sqrt((gb**2).sum()) + 1e-12

    return gb

def twoD_Gaussian(coord, amp, xo, yo, sigma_x, sigma_y, theta, offset):
    x, y = coord
    xo = float(xo)
    yo = float(yo)
    a = (np.cos(theta)**2)/(2*sigma_x**2) + (np.sin(theta)**2)/(2*sigma_y**2)
    b = -(np.sin(2*theta))/(4*sigma_x**2) + (np.sin(2*theta))/(4*sigma_y**2)
    c = (np.sin(theta)**2)/(2*sigma_x**2) + (np.cos(theta)**2)/(2*sigma_y**2)
    g = offset + amp*np.exp(-(a*((x-xo)**2) + 2*b*(x-xo)*(y-yo) + c*((y-yo)**2)))
    return g.ravel()

def twoD_Moffat(coord, amp, xo, yo, alpha_x, alpha_y, beta, theta, offset):
    x, y = coord

    xo = float(xo)
    yo = float(yo)

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    a = (cos_t**2) / alpha_x**2 + (sin_t**2) / alpha_y**2
    b = -(np.sin(2 * theta)) / (2 * alpha_x**2) + (np.sin(2 * theta)) / (2 * alpha_y**2)
    c = (sin_t**2) / alpha_x**2 + (cos_t**2) / alpha_y**2

    dx = x - xo
    dy = y - yo

    rr = (a * dx**2 + 2 * b * dx * dy + c * dy**2)

    return (offset + amp * (1 + rr)**(-beta)).ravel()

def twoD_Moffat_flue(amp, alpha_x, alpha_y, beta):
    if beta <=1:
        return np.inf
    return amp * np.pi * alpha_x * alpha_y / (beta - 1)