"""Shared image I/O for repository-only research commands."""
from sda._fits import read_image
from sda._preprocessing import preprocessing


def gradient_median(path):
    image,header=read_image(path)
    return preprocessing(image),header
