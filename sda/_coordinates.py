"""Common pixel coordinate and validation helpers."""
import numpy as np

def require(condition, message):
    if not condition:
        raise ValueError(message)


def points(rows, x="x", y="y"):
    return np.asarray([[float(row[x]), float(row[y])] for row in rows],
                      dtype=float).reshape(-1, 2)


def inside(points_xy, width, height, margin):
    x, y = points_xy.T
    return (np.isfinite(x) & np.isfinite(y) &
            (x >= margin) & (x < width - margin) &
            (y >= margin) & (y < height - margin))


